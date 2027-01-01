"""One table with every question and its answer, from all scripts: logs/qa_log.csv
Columns: timestamp, run_id, script, pdf, question, method, answer_type, answer, pages, latency_ms
Opens fine in Excel (UTF-8 with BOM, Hinglish ok)."""
from datetime import datetime
from pathlib import Path
import pandas as pd
from logger import LOGS_DIR

QA_CSV = Path(LOGS_DIR) / "qa_log.csv"
COLS = ["timestamp", "run_id", "script", "pdf", "question", "method", "answer_type", "answer", "pages", "latency_ms"]

def log_qa(script, run_id, pdf, question, method, answer, pages, answer_type="LLM", latency_ms=None):
    seen, uniq = set(), []
    for p in pages:                                   # keep order, drop repeats
        if p not in seen: seen.add(p); uniq.append(p)
    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "run_id": run_id, "script": script,
           "pdf": Path(str(pdf)).name, "question": question, "method": method, "answer_type": answer_type,
           "answer": (answer or "").strip(), "pages": ", ".join(map(str, uniq)), "latency_ms": latency_ms}
    new = not QA_CSV.exists()
    pd.DataFrame([row], columns=COLS).to_csv(QA_CSV, mode="a", header=new, index=False,
                                             encoding="utf-8-sig" if new else "utf-8")