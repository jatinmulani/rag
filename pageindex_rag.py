"""Vectorless RAG, PageIndex-style: NO embeddings, NO vector index.
1) Build a document tree (sections -> page ranges -> short summaries) from the PDF bookmarks,
   or from page groups when the PDF has no bookmarks.
2) An LLM reads the tree and reasons which sections can answer the question.
3) Only those pages are read and the LLM answers with page citations.
pip install pypdf pandas tabulate openai ; GROQ_API_KEY in .env (Groq free tier)
Files needed: pageindex_rag.py, logger.py, env_loader.py, qa_log.py (nothing else)
Usage: python pageindex_rag.py file.pdf
Logs : logs/pageindex_<time>.log (tree, chosen nodes + reasoning, answer), CSVs, and logs/qa_log.csv
Without a key it falls back to keyword matching on the tree (clearly marked; not the real method).
"""
import env_loader  # noqa: F401
import json, logging, os, re, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import pandas as pd
from pypdf import PdfReader
from logger import get_logger, LOGS_DIR
from qa_log import log_qa

STOP = set("a an the is are was were be of to in on for and or with what which who how why does do did this that it as at by from "
           "can could should would about into than then there their its".split())
def tok(t): return [w for w in re.findall(r"\w+", t.lower()) if w not in STOP and len(w) > 1]

STATE = {"down": False}      # set when the LLM keeps failing, so the run never hangs

def llm(prompt, max_tokens=700):
    """Groq call with retries (free tier gives 429 when you go too fast). Returns None on failure."""
    key = os.getenv("GROQ_API_KEY")
    if not key or STATE["down"]: return None
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=30)
    for wait in (0, 3, 8):
        time.sleep(wait)
        try:
            r = client.chat.completions.create(model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
                messages=[{"role": "user", "content": prompt}], max_completion_tokens=max_tokens,
                temperature=0.2, extra_body={"reasoning_effort": "low"})
            return (r.choices[0].message.content or "").strip() or None
        except Exception as e:
            rate = "429" in str(e) or "rate" in str(e).lower()
            get_logger("llm").warning("Groq call failed (%s)%s", str(e)[:120], ", retrying" if rate and wait < 8 else "")
            if not rate: return None
    return None

GROUP = int(os.getenv("PAGEINDEX_GROUP", "3"))          # pages per node when no bookmarks
MAX_LLM_NODES = int(os.getenv("PAGEINDEX_MAX_NODES", "60"))
NODE_CHARS, TOTAL_CHARS, PICK = 6000, 14000, 3

def json_from(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try: return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError: return None

def outline_nodes(reader, n_pages):
    nodes = []
    def walk(items, lvl):
        for it in items:
            if isinstance(it, list): walk(it, lvl + 1); continue
            try: pg = reader.get_destination_page_number(it)
            except Exception: continue
            if pg is not None and 0 <= pg < n_pages: nodes.append({"title": str(it.title).strip(), "level": lvl, "start": pg})
    try: walk(reader.outline, 0)
    except Exception: return []
    for i, n in enumerate(nodes):
        n["end"] = n_pages - 1
        for nx_ in nodes[i + 1:]:
            if nx_["level"] <= n["level"]:
                n["end"] = max(n["start"], nx_["start"] - 1 if nx_["start"] > n["start"] else n["start"]); break
    return nodes

def build_tree(reader, texts):
    log = get_logger("pageindex")
    n = len(texts)
    nodes = outline_nodes(reader, n)
    source = "PDF bookmarks"
    if len(nodes) < 2:
        source = f"page groups of {GROUP}"
        nodes = [{"title": "", "level": 0, "start": s, "end": min(s + GROUP - 1, n - 1)} for s in range(0, n, GROUP)]
    fails = 0
    log.info("Tree ban raha hai: %d nodes (%s). LLM se summary likhne mein thoda time lagta hai...", len(nodes), source)
    for i, nd in enumerate(nodes):
        t_node = time.perf_counter()
        nd["id"] = str(i + 1)
        body = " ".join(" ".join(texts[nd["start"]:nd["end"] + 1]).split())
        nd["summary"] = None
        if os.getenv("GROQ_API_KEY") and i < MAX_LLM_NODES:
            out = llm("Return ONLY JSON {\"title\": \"short section title\", \"summary\": \"one sentence on what "
                      "this text explains\"} for this text:\n" + body[:2500], 300)
            fails = fails + 1 if out is None else 0
            if fails >= 2 and not STATE["down"]:
                STATE["down"] = True
                log.warning("LLM 2 baar lagataar fail hua (key, internet ya rate limit?). Baaki kaam bina LLM ke chalega.")
            d = json_from(out)
            if d: nd["summary"] = str(d.get("summary", ""))[:220]; nd["title"] = nd["title"] or str(d.get("title", ""))[:80]
        if not nd["summary"]: nd["summary"] = body[:160]
        nd["title"] = nd["title"] or body[:50]
        nd["text_pages"] = list(range(nd["start"], nd["end"] + 1))
        log.info("  node %d/%d done (%.1fs)", i + 1, len(nodes), time.perf_counter() - t_node)
    return nodes, source

def tree_text(nodes):
    return "\n".join(f"{'  ' * nd['level']}[{nd['id']}] {nd['title']} (pages {nd['start'] + 1}-{nd['end'] + 1}): {nd['summary']}"
                     for nd in nodes)

def select_nodes(question, nodes):
    out = llm("You are given the table-of-contents tree of a document, each node with an id, title, page range and "
              "summary. Decide which nodes most likely contain the answer to the question. Pick at most "
              f"{PICK}, prefer the most specific nodes. Return ONLY JSON "
              '{"thinking": "short reasoning", "node_ids": ["id", ...]}.\n\nTREE:\n' + tree_text(nodes) +
              f"\n\nQUESTION: {question}", 700)
    d = json_from(out)
    if not d: return None, ""
    ids = [str(i) for i in d.get("node_ids", [])][:PICK]
    return [nd for nd in nodes if nd["id"] in ids], str(d.get("thinking", ""))[:400]

def keyword_nodes(question, nodes, texts):
    q = Counter(tok(question)); sc = []
    for nd in nodes:
        bag = Counter(tok(nd["title"] + " " + nd["summary"] + " " + " ".join(texts[p] for p in nd["text_pages"])))
        sc.append((sum(min(bag[w], 3) for w in q), nd))
    return [nd for s, nd in sorted(sc, key=lambda t: -t[0])[:PICK] if s > 0]

def md(df): return df.to_markdown(index=False) if len(df) else "(empty)"

def check():
    t = time.perf_counter()
    print("GROQ_API_KEY mili:", bool(os.getenv("GROQ_API_KEY")))
    out = llm("Reply with the single word OK.", 50)
    print(f"Groq jawab: {out!r} ({time.perf_counter() - t:.1f}s)" if out else "Groq se jawab nahi aaya, upar ki warning padhiye.")

def main():
    if "--check" in sys.argv: return check()
    path = (next((a for a in sys.argv[1:] if not a.startswith("--")), None) or input("PDF ka path: ")).strip().strip("\"'")
    if not Path(path).is_file(): sys.exit(f"File nahi mili: {path}")
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = get_logger("pageindex")
    fh = logging.FileHandler(Path(LOGS_DIR) / f"pageindex_{run}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s -%(name)s -%(message)s")); log.addHandler(fh)
    reader = PdfReader(path)
    texts = [(p.extract_text() or "") for p in reader.pages]
    if not any(t.strip() for t in texts): sys.exit("PDF mein text nahi mila (scanned PDF? OCR chahiye)")
    use_llm = bool(os.getenv("GROQ_API_KEY"))
    t0 = time.perf_counter(); nodes, source = build_tree(reader, texts)
    tdf = pd.DataFrame([{"id": n["id"], "level": n["level"], "title": n["title"][:50],
                         "pages": f"{n['start'] + 1}-{n['end'] + 1}", "summary": n["summary"][:80]} for n in nodes])
    tdf.to_csv(Path(LOGS_DIR) / f"pageindex_tree_{run}.csv", index=False)
    log.info("%s | %d pages | tree from %s: %d nodes in %.1fs | mode: %s\nDOCUMENT TREE\n%s", path, len(texts), source,
             len(nodes), time.perf_counter() - t0,
             "LLM reasoning (vectorless)" if use_llm and not STATE["down"] else "keyword fallback (no key, or LLM failed)", md(tdf))
    while True:
        q = input("\nSawaal poochiye (band karne ke liye 'exit'): ").strip()
        if q.lower() in ("exit", "quit"): break
        if not q: continue
        t = time.perf_counter(); chosen, why, mode = None, "", "LLM tree reasoning"
        use_llm = bool(os.getenv("GROQ_API_KEY")) and not STATE["down"]
        if use_llm: chosen, why = select_nodes(q, nodes)
        if not chosen:
            if use_llm: log.warning("LLM could not pick nodes; using keyword fallback")
            chosen, mode = keyword_nodes(q, nodes, texts), "keyword fallback (no LLM)"
        if not chosen:
            log.info("Q: %s\nKoi relevant section nahi mila.", q); continue
        pages, ctx, used = [], [], 0
        for nd in chosen:
            for p in nd["text_pages"]:
                piece = texts[p][:NODE_CHARS]
                if used + len(piece) > TOTAL_CHARS: break
                ctx.append(f"[page {p + 1}] {piece}"); pages.append(p + 1); used += len(piece)
        sel = pd.DataFrame([{"id": n["id"], "title": n["title"][:50], "pages": f"{n['start'] + 1}-{n['end'] + 1}"} for n in chosen])
        ans = llm("Answer the question using ONLY the pages below. If the answer is not there, say so. "
                  "Cite page numbers.\n\n" + "\n\n".join(ctx) + f"\n\nQuestion: {q}", 700) if use_llm else None
        ms = (time.perf_counter() - t) * 1000
        log.info("Q: %s | %s | %.0f ms\nREASONING: %s\nSELECTED NODES\n%s\nPAGES READ: %s\n\n%s", q, mode, ms,
                 why or "(none)", md(sel), pages, ("ANSWER\n" + ans) if ans else
                 "Sabse relevant hissa (LLM jawab nahi, key chahiye):\n" + ctx[0][:700])
        sel.assign(query=q, mode=mode, reasoning=why).to_csv(Path(LOGS_DIR) / f"pageindex_selected_{run}.csv",
            mode="a", index=False, header=not (Path(LOGS_DIR) / f"pageindex_selected_{run}.csv").exists())
        log_qa("pageindex_rag", run, path, q, "PageIndex (vectorless)", ans or ctx[0], pages,
               "LLM" if ans else "top section text (no LLM)", round(ms, 1))

if __name__ == "__main__":
    main()