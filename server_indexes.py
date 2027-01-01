"""MCP server 1: vector-index search (HNSW, IVF, DiskANN, ScaNN) over a PDF.
Run:  python server_indexes.py      (env RAG_PDF = default PDF)"""
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))   # logs/ next to the scripts
try:
    from mcp.server.mcpserver import MCPServer as Server           # mcp 2.x
except ImportError:
    from mcp.server.fastmcp import FastMCP as Server               # mcp 1.x
from rag_core import ENGINE, server_logger, for_llm, for_log

log = server_logger("indexes")
mcp = Server("rag-indexes")

@mcp.tool()
def load_pdf(path: str) -> str:
    """Load a PDF and build HNSW/IVF/DiskANN/ScaNN indexes over it."""
    msg = ENGINE.load(path); log.info(msg); return msg

@mcp.tool()
def list_indexes() -> str:
    """Show which vector indexes are available for the loaded PDF."""
    ENGINE.ensure()
    return f"available: {list(ENGINE.indexes)}; skipped: {ENGINE.skipped or 'none'}"

@mcp.tool()
def search_index(query: str, index: str = "hnsw") -> str:
    """Top-3 chunks from the PDF using one index: hnsw, ivf, diskann or scann."""
    label, res = ENGINE.search_index(query, index.lower())
    log.info("%s | %s\n%s", label, query, for_log(res))
    return f"{label}\n\n{for_llm(res)}"

if __name__ == "__main__":
    mcp.run()