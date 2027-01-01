"""MCP server 3: read-only access to the logs/ folder and the comparison leaderboard.
Run:  python server_logs.py"""
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
from datetime import datetime
from pathlib import Path
try:
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:
    from mcp.server.fastmcp import FastMCP as Server
from logger import LOGS_DIR
from rag_core import server_logger, leaderboard

log = server_logger("logs")
mcp = Server("rag-logs")
ROOT = Path(LOGS_DIR).resolve()

@mcp.tool()
def list_logs() -> str:
    """List the files in logs/ (newest first)."""
    files = sorted((p for p in ROOT.iterdir() if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True)
    return "\n".join(f"{p.name}  ({p.stat().st_size} bytes, {datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M})"
                     for p in files[:40]) or "logs/ is empty"

@mcp.tool()
def read_log(name: str, tail_lines: int = 60) -> str:
    """Read the last lines of one file from logs/ (give just the file name)."""
    p = (ROOT / name).resolve()
    if p.parent != ROOT or not p.is_file(): return f"Not found in logs/: {name}"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    log.info("read %s", name)
    return "\n".join(lines[-max(1, min(tail_lines, 300)):])

@mcp.tool()
def get_leaderboard() -> str:
    """Baseline vs HyDE vs Hybrid leaderboard built from the labeled compare_methods runs."""
    lb = leaderboard()
    return lb.to_markdown(index=False) if lb is not None else "No labeled comparisons yet."

if __name__ == "__main__":
    mcp.run()