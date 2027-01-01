"""MCP server 2: HyDE, Hybrid (BM25+dense+reranker), GraphRAG and a comparison tool.
Run:  python server_advanced.py     (env RAG_PDF, GROQ_API_KEY)"""
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import time
import pandas as pd
try:
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:
    from mcp.server.fastmcp import FastMCP as Server
from rag_core import ENGINE, COMPARE_CSV, server_logger, for_llm, for_log, leaderboard

log = server_logger("advanced")
mcp = Server("rag-advanced")

@mcp.tool()
def load_pdf(path: str) -> str:
    """Load a PDF (builds the dense index, BM25 and reranker)."""
    msg = ENGINE.load(path); log.info(msg); return msg

@mcp.tool()
def search_hyde(query: str) -> str:
    """HyDE search: an LLM writes a hypothetical answer, which is embedded to find real chunks."""
    text, mode, res = ENGINE.hyde(query)
    log.info("HyDE [%s] | %s\npassage: %s\n%s", mode, query, text[:300], for_log(res))
    return f"HyDE ({mode})\npassage: {text[:300]}\n\n{for_llm(res)}"

@mcp.tool()
def search_hybrid(query: str) -> str:
    """Hybrid search: BM25 + dense fused with RRF, then reranked."""
    res = ENGINE.hybrid(query)
    log.info("Hybrid [%s] | %s\n%s", ENGINE.rr_name, query, for_log(res))
    return f"Hybrid (BM25 + dense, reranker={ENGINE.rr_name})\n\n{for_llm(res)}"

@mcp.tool()
def search_graph(query: str) -> str:
    """GraphRAG search: links entities in the question to a knowledge graph built from the PDF, expands to
    neighbouring entities and returns the best chunks plus every entity that was used."""
    res, info = ENGINE.graphrag(query)
    ent = pd.DataFrame(info["entity_rows"])
    log.info("GraphRAG | %s | seeds=%s\nENTITY RESULTS\n%s\n%s", query, info["seeds"] or "none",
             ent.to_markdown(index=False) if len(ent) else "(none)", for_log(res))
    brief = "; ".join(f"{r['entity']} ({r['role']}, {r['entity_score']})" for r in info["entity_rows"][:15]) or "none"
    return f"GraphRAG (graph hit: {info['graph_hit']})\nEntities used: {brief}\n\n{for_llm(res)}"

@mcp.tool()
def list_entities(top: int = 30) -> str:
    """Show the most frequent entities of the PDF's knowledge graph."""
    return ENGINE.graph().entities_df().head(max(1, min(top, 100))).to_markdown(index=False)

@mcp.tool()
def compare_methods(query: str, correct_page: int = 0) -> str:
    """Run Baseline, HyDE and Hybrid on one query and compare. Pass correct_page (the page that really
    holds the answer) to get hit@3 / MRR and an updated leaderboard; 0 means unknown."""
    ENGINE.ensure()
    runs = {"Baseline": lambda q: ENGINE.baseline(q), "HyDE": lambda q: ENGINE.hyde(q)[2],
            "Hybrid": lambda q: ENGINE.hybrid(q), "GraphRAG": lambda q: ENGINE.graphrag(q)[0]}
    rows, tops = [], {}
    for m, fn in runs.items():
        t = time.perf_counter(); res = fn(query); ms = (time.perf_counter() - t) * 1000
        pages = [r["page"] for r in res]
        rank = pages.index(correct_page) + 1 if correct_page in pages else 0
        tops[m] = {r["text"] for r in res}
        rows.append({"method": m, "top3_pages": str(pages), "latency_ms": round(ms, 2),
                     "correct_page_rank": rank if correct_page else "-"})
        pd.DataFrame([{"query": query, "method": m, "top3_pages": str(pages), "correct_page": correct_page,
                       "rank": rank}]).to_csv(COMPARE_CSV, mode="a", header=not COMPARE_CSV.exists(), index=False)
    out = pd.DataFrame(rows).to_markdown(index=False)
    out += f"\n\nHyDE vs Hybrid overlap: {len(tops['HyDE'] & tops['Hybrid'])}/3 chunks"
    lb = leaderboard()
    if lb is not None: out += "\n\nLEADERBOARD\n" + lb.to_markdown(index=False)
    log.info("compare | %s (sahi page: %s)\n%s", query, correct_page or "unknown", out)
    return out

if __name__ == "__main__":
    mcp.run()