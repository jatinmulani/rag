"""MCP client + Groq LLM: the LLM calls tools from several MCP servers.
Our servers: rag_indexes, rag_advanced, rag_logs.  External (--external): filesystem (needs Node/npx), fetch.
pip install mcp openai pypdf faiss-cpu scikit-learn pandas tabulate numpy ; pip install mcp-server-fetch (optional)
Usage: python mcp_agent.py --pdf rm.pdf [--external] [--list-tools]    (env GROQ_API_KEY)
"""
import os; ORIG = os.getcwd(); os.chdir(os.path.dirname(os.path.abspath(__file__)))   # logs/ next to scripts
import env_loader  # loads .env (GROQ_API_KEY etc.)
import subprocess
import argparse, asyncio, importlib.util, json, logging, os, shutil, sys, time
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path
import pandas as pd
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from logger import get_logger, LOGS_DIR

HERE = Path(__file__).resolve().parent
WRITE_TOOLS = {"write_file", "edit_file", "create_directory", "move_file"}   # LLM stays read-only
MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
def system_prompt(pdf_name):
    pdf = (f'The PDF "{pdf_name}" is ALREADY loaded in the search tools. Never ask the user for a file name or '
           "path; call a search tool directly." if pdf_name else
           "No default PDF is set: if the user gives a path, call load_pdf with it first.")
    return ("You answer questions about a PDF using tools. " + pdf + " For any question about the document, "
            "ALWAYS call at least one search tool before answering: search_hybrid (default best choice), "
            "search_hyde, search_graph (questions about entities and how they relate), or search_index "
            "(plain vector indexes). Use compare_methods to compare methods, list_entities for graph entities, "
            "read_log/get_leaderboard for logs. Call a tool only by its exact name from the tool list; never "
            "invent or shorten names. Base answers only on tool results and mention page numbers. "
            "If a tool errors, say so briefly.")

def server_commands(external):
    py, cfg = sys.executable, {}
    for name, script in (("rag_indexes", "server_indexes.py"), ("rag_advanced", "server_advanced.py"),
                         ("rag_logs", "server_logs.py")):
        cfg[name] = (py, [str(HERE / script)])
    if external:
        npx = shutil.which("npx")
        if npx:
            fs = ["-y", "@modelcontextprotocol/server-filesystem", str(HERE)]
            cfg["filesystem"] = ("cmd", ["/c", "npx", *fs]) if sys.platform == "win32" else (npx, fs)
        else:
            print("filesystem server skipped: Node.js (npx) not found")
        if importlib.util.find_spec("mcp_server_fetch"): cfg["fetch"] = (py, ["-m", "mcp_server_fetch"])
        else: print("fetch server skipped: pip install mcp-server-fetch")
    return cfg

def diagnose(cmd, args, env):
    """Run a failed server alone (stdin closed) to show why it died; MCP needs stdout to stay clean."""
    try:
        p = subprocess.run([cmd, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=60, env=env)
        err, out = (p.stderr or "").strip(), (p.stdout or "").strip()
        return (f"exit code {p.returncode}\n--- stderr (last lines) ---\n" + "\n".join(err.splitlines()[-15:]) +
                ("\n--- STDOUT (must be empty, this breaks MCP) ---\n" + out[-500:] if out else ""))
    except Exception as e:
        return f"could not run server alone: {e}"

def text_of(res):
    return "\n".join(getattr(c, "text", "") for c in res.content).strip()

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf"); ap.add_argument("--external", action="store_true")
    ap.add_argument("--list-tools", action="store_true")
    a = ap.parse_args()
    key = os.getenv("GROQ_API_KEY")
    if not key and not a.list_tools: sys.exit("GROQ_API_KEY set karo (ya --list-tools use karo)")
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = get_logger("mcp_agent")
    fh = logging.FileHandler(Path(LOGS_DIR) / f"mcp_agent_{run}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s -%(name)s -%(message)s")); log.addHandler(fh)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    if a.pdf: env["RAG_PDF"] = str((Path(ORIG) / a.pdf.strip("\"'")).resolve())

    async with AsyncExitStack() as stack:
        route, tools, listing = {}, [], []
        for name, (cmd, args) in server_commands(a.external).items():
            try:
                r, w = await stack.enter_async_context(
                    stdio_client(StdioServerParameters(command=cmd, args=args, env=env)))
                s = await stack.enter_async_context(ClientSession(r, w))
                await s.initialize()
                for t in (await s.list_tools()).tools:
                    if name == "filesystem" and t.name in WRITE_TOOLS: continue
                    schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {"type": "object", "properties": {}}
                    full = t.name if t.name not in route else f"{name}__{t.name}"
                    route[full] = (s, t.name, name)
                    tools.append({"type": "function", "function": {"name": full,
                                  "description": (t.description or "")[:500], "parameters": schema}})
                    listing.append({"server": name, "tool": t.name, "description": (t.description or "")[:70]})
            except Exception as e:
                log.warning("server %s skipped: %s", name, e)
                if cmd == sys.executable:
                    log.warning("Why %s died:\n%s", name, await asyncio.to_thread(diagnose, cmd, args, env))
        log.info("Connected servers/tools\n%s", pd.DataFrame(listing).to_markdown(index=False))
        if a.list_tools or not tools: return
        print("Tools:", ", ".join(route))

        from openai import OpenAI
        client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=90)
        while True:
            q = input("\nSawaal poochiye (band karne ke liye 'exit'): ").strip()
            if q.lower() in ("exit", "quit"): break
            if not q: continue
            retries = 0
            msgs, calls, final = [{"role": "system", "content": system_prompt(Path(env["RAG_PDF"]).name if a.pdf else None)}, {"role": "user", "content": q}], [], None
            for step in range(1, 9):
                try:
                    r = await asyncio.to_thread(client.chat.completions.create, model=MODEL, messages=msgs,
                        tools=tools, tool_choice="auto", max_completion_tokens=1500,
                        extra_body={"reasoning_effort": "low"})
                except Exception as e:
                    bad_name = "tool call validation failed" in str(e).lower() or "not in request.tools" in str(e)
                    log.warning("LLM error at step %d: %s", step, str(e)[:300])
                    if bad_name and retries < 2:
                        retries += 1
                        msgs.append({"role": "user", "content": "That tool name does not exist. Use exactly one of: "
                                     + ", ".join(route) + ". Try again."})
                        continue
                    final = f"LLM error: {str(e)[:200]}"; break
                m = r.choices[0].message
                if not m.tool_calls: final = m.content; break
                msgs.append({"role": "assistant", "content": m.content or "", "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in m.tool_calls]})
                for c in m.tool_calls:
                    t0, ok = time.perf_counter(), True
                    try:
                        s, tname, srv = route[c.function.name]
                        args = json.loads(c.function.arguments or "{}")
                        res = await s.call_tool(tname, args)
                        out = text_of(res)
                        ok = not (getattr(res, "is_error", None) or getattr(res, "isError", False))
                    except Exception as e:
                        out, ok, srv, tname, args = f"Tool failed: {e}", False, "?", c.function.name, {}
                    calls.append({"step": step, "server": srv, "tool": tname,
                                  "args": json.dumps(args, ensure_ascii=False)[:60], "ok": ok,
                                  "ms": round((time.perf_counter() - t0) * 1000), "result_chars": len(out)})
                    msgs.append({"role": "tool", "tool_call_id": c.id, "content": out[:6000]})
            final = final or "(no answer within 8 steps)"
            tbl = pd.DataFrame(calls).to_markdown(index=False) if calls else "(no tools used)"
            log.info("Q: %s\nTOOL CALLS\n%s\nANSWER\n%s", q, tbl, final)
            if calls: pd.DataFrame(calls).assign(query=q).to_csv(
                Path(LOGS_DIR) / f"mcp_agent_{run}.csv", mode="a", index=False,
                header=not (Path(LOGS_DIR) / f"mcp_agent_{run}.csv").exists())

if __name__ == "__main__":
    asyncio.run(main())