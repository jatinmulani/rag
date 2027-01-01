"""Compare ALL your runs in one report: table + LinkedIn-size chart + post draft with your real numbers.
Reads logs/qa_log.csv (+ leaderboard CSVs / mcp_compare.csv when you labeled correct pages).
pip install pandas tabulate matplotlib      Usage: python compare_report.py
Writes logs/report_<time>.md, report_<time>.png (1200x627), linkedin_post_<time>.txt
"""
import glob, itertools, re, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from logger import LOGS_DIR

L = Path(LOGS_DIR)
NOT_FOUND = re.compile(r"(not contain|not found|cannot answer|can't answer|not in the (context|document|provided)|no information|"
                       r"does not (say|mention|explain)|not (explicitly )?(mentioned|provided))", re.I)

def canon(m):
    low = str(m).lower()
    if low.startswith("mcp agent"): return None                       # an agent, not a retriever
    for key, name in (("baseline", "Baseline (dense)"), ("hyde", "HyDE"), ("hybrid", "Hybrid (BM25+dense+rerank)"),
                      ("graphrag", "GraphRAG"), ("pageindex", "Vectorless (PageIndex-style)"),
                      ("hnsw", "HNSW"), ("ivf", "IVF"), ("diskann", "DiskANN"), ("scann", "ScaNN")):
        if low.startswith(key): return name
    return str(m)

FAMILY = {"Baseline (dense)": "Vector RAG", "HNSW": "Vector RAG", "IVF": "Vector RAG", "DiskANN": "Vector RAG",
          "ScaNN": "Vector RAG", "HyDE": "HyDE / Hybrid", "Hybrid (BM25+dense+rerank)": "HyDE / Hybrid",
          "GraphRAG": "GraphRAG", "Vectorless (PageIndex-style)": "Vectorless"}

def accuracy():
    rows = []
    for f in glob.glob(str(L / "leaderboard_*.csv")) + glob.glob(str(L / "graphrag_leaderboard_*.csv")):
        for _, r in pd.read_csv(f).iterrows():
            rows.append({"method": canon(r["method"]), "n": r["labeled_queries"], "hit": r["hit@3"], "mrr": r["MRR"]})
    mc = L / "mcp_compare.csv"
    if mc.exists():
        d = pd.read_csv(mc); d = d[d["correct_page"] > 0]
        for m, g in d.groupby("method"):
            rk = g["rank"].astype(float)
            rows.append({"method": canon(m), "n": len(g), "hit": float((rk > 0).mean()),
                         "mrr": float(np.where(rk > 0, 1 / np.maximum(rk, 1), 0).mean())})
    if not rows: return None
    d = pd.DataFrame(rows)
    out = d.groupby("method").apply(lambda g: pd.Series({"labeled_q": int(g["n"].sum()),
          "hit@3": round(float((g["hit"] * g["n"]).sum() / g["n"].sum()), 3),
          "MRR": round(float((g["mrr"] * g["n"]).sum() / g["n"].sum()), 3)}), include_groups=False)
    return out.sort_values("MRR", ascending=False)

def main():
    qa_path = L / "qa_log.csv"
    if not qa_path.exists(): sys.exit("logs/qa_log.csv nahi mila. Pehle kisi script se kuch sawaal poochiye.")
    qa = pd.read_csv(qa_path)
    qa["method"] = qa["method"].map(canon); qa = qa.dropna(subset=["method"])
    qa["q"] = qa["question"].str.lower().str.strip()
    qa["n_pages"] = qa["pages"].fillna("").map(lambda s: len([p for p in str(s).split(",") if p.strip()]))
    qa["not_found"] = [bool(NOT_FOUND.search(str(a))) if t == "LLM" else np.nan for a, t in zip(qa["answer"], qa["answer_type"])]
    stats = qa.groupby("method").agg(questions=("q", "nunique"), avg_latency_ms=("latency_ms", "mean"),
                                     llm_answers=("answer_type", lambda s: round(float((s == "LLM").mean()), 2)),
                                     not_found_rate=("not_found", "mean"), avg_pages_cited=("n_pages", "mean")).round(2)
    stats.insert(0, "family", [FAMILY.get(m, "other") for m in stats.index])
    stats = stats.sort_values(["family", "method"] if "method" in stats else ["family"])
    acc = accuracy()
    # page agreement between methods on the same questions
    last = qa.sort_values("timestamp").groupby(["q", "method"]).tail(1)
    sets = {(r.q, r.method): {p.strip() for p in str(r.pages).split(",") if p.strip() and p.strip() != "nan"} for r in last.itertuples()}
    methods = sorted(stats.index); agree = pd.DataFrame(index=methods, columns=methods, dtype=float)
    for a, b in itertools.product(methods, methods):
        js = [len(sets[(q, a)] & sets[(q, b)]) / max(1, len(sets[(q, a)] | sets[(q, b)]))
              for q in qa["q"].unique() if (q, a) in sets and (q, b) in sets]
        agree.loc[a, b] = round(float(np.mean(js)), 2) if js else np.nan
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ---- markdown report ----
    md = [f"# RAG comparison report ({datetime.now():%Y-%m-%d %H:%M})",
          f"{qa['q'].nunique()} distinct questions, {len(qa)} answers, {qa['run_id'].nunique()} runs, PDFs: {', '.join(sorted(qa['pdf'].astype(str).unique()))}",
          "\n## Per method (as logged)\n" + stats.fillna("-").reset_index().to_markdown(index=False),
          "\nLatency is what each script logged: HyDE and Vectorless include LLM calls, index rows are search only, "
          "so latencies are not strictly comparable.",
          "\n## Accuracy (needs questions where you gave the correct page)\n" +
          (acc.reset_index().to_markdown(index=False) if acc is not None else
           "No labeled questions yet. Run advanced_rag.py / graph_rag.py --label and type the correct page number."),
          "\n## Page agreement between methods (1.0 = same pages on the same questions)\n" + agree.fillna("-").reset_index().to_markdown(index=False)]
    (L / f"report_{stamp}.md").write_text("\n".join(md), encoding="utf-8")

    # ---- chart ----
    png = L / f"report_{stamp}.png"
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        colors = {"Vector RAG": "#4c78a8", "HyDE / Hybrid": "#f58518", "GraphRAG": "#54a24b", "Vectorless": "#b279a2"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.27), dpi=100)
        lat = stats["avg_latency_ms"].dropna().sort_values()
        axes[0].barh(lat.index, lat.values, color=[colors.get(FAMILY.get(m), "#999") for m in lat.index])
        axes[0].set_xscale("log"); axes[0].set_title("Avg time per question (ms, log scale)")
        if acc is not None:
            a2 = acc.sort_values("MRR")
            axes[1].barh(a2.index, a2["MRR"], color=[colors.get(FAMILY.get(m), "#999") for m in a2.index])
            axes[1].set_xlim(0, 1); axes[1].set_title(f"MRR (correct page ranking, {int(acc['labeled_q'].max())} labeled questions)")
        else:
            nf = stats["not_found_rate"].dropna().sort_values()
            if len(nf): axes[1].barh(nf.index, nf.values, color=[colors.get(FAMILY.get(m), "#999") for m in nf.index])
            axes[1].set_xlim(0, 1); axes[1].set_title("Share of LLM answers saying 'not in the document'")
        for ax in axes: ax.tick_params(labelsize=9); ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Same PDF, different RAG approaches", fontsize=16, fontweight="bold")
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], loc="lower center", ncol=4, frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, 0.04, 1, 0.94)); fig.savefig(png); plt.close(fig)
    except Exception as e:
        print("Chart skipped:", e); png = None

    # ---- post draft with REAL numbers only ----
    lines = ["I built four kinds of RAG on the same PDF and compared them using my own logs:", "",
             "1) Vector RAG (HNSW, IVF, DiskANN-style, ScaNN)", "2) HyDE and Hybrid (BM25 + dense + reranker)",
             "3) GraphRAG (entities and relations)", "4) Vectorless RAG (PageIndex-style section tree)", "",
             f"What the logs show ({qa['q'].nunique()} questions, {len(qa)} answers):"]
    lat = stats["avg_latency_ms"].dropna()
    if len(lat): lines.append(f"- Fastest search step as logged: {lat.idxmin()} ({lat.min():.1f} ms). Slowest: {lat.idxmax()} ({lat.max():.0f} ms).")
    nf = stats["not_found_rate"].dropna()
    if len(nf) and nf.max() > 0: lines.append(f"- Most 'not in the document' answers: {nf.idxmax()} ({nf.max():.0%} of its LLM answers).")
    if acc is not None:
        best = acc[acc["MRR"] == acc["MRR"].max()]
        who = " and ".join(best.index) + (" (tied)" if len(best) > 1 else "")
        lines.append(f"- Best MRR: {who} ({acc['MRR'].max()}) on up to {int(acc['labeled_q'].max())} labeled questions. Small sample, so not a verdict.")
    else:
        lines.append("- Accuracy: [add hit@3 / MRR once you have labeled questions]")
    lines += ["", "Every question, answer, page and method goes into one table, which is what made this comparison possible.",
              "", "Stack: Python, FAISS, Groq (gpt-oss-20b), MCP.", "Code: [add your GitHub link]", "",
              "Which retrieval style do you trust in production?", "", "#RAG #GenAI #LLM #GraphRAG #VectorSearch #AIEngineering"]
    (L / f"linkedin_post_{stamp}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(stats.fillna("-").to_string()); print("\nAccuracy:\n", acc if acc is not None else "no labeled questions yet")
    print(f"\nSaved in logs/: report_{stamp}.md, {png.name if png else '(no chart)'}, linkedin_post_{stamp}.txt")

if __name__ == "__main__":
    main()