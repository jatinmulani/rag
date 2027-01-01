"""HyDE vs Hybrid (BM25 + dense + reranker) on your PDF, with a comparison.
pip install pypdf faiss-cpu scikit-learn pandas tabulate numpy
Optional: sentence-transformers (embeddings + cross-encoder reranker)
          pip install openai ; set GROQ_API_KEY -> Groq LLM writes HyDE passages and final answers
          (model: LLM_MODEL, default openai/gpt-oss-20b)
Needs logger.py in the same folder.
Usage: python advanced_rag.py file.pdf              (interactive)
       python advanced_rag.py file.pdf --eval q.csv (csv columns: query,page)
"""
import env_loader  # loads .env (GROQ_API_KEY etc.)
import argparse, logging, math, os, re, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, faiss
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from logger import get_logger, LOGS_DIR
from qa_log import log_qa

TOPK, CAND, RRF_K = 3, 20, 60
DOTS = set(".\u2024\u2027\u00b7\u2022\u2026\u22c5\u200b\u00a0 ")

def is_dot(t): return bool(t) and set(t) <= DOTS

def read_pdf(path, size=120, overlap=30):
    chunks, pages = [], []
    for n, page in enumerate(PdfReader(path).pages, 1):
        tokens = (page.extract_text() or "").split()
        if tokens and sum(map(is_dot, tokens)) / len(tokens) > 0.15:
            continue                                   # contents page
        words = [t for t in tokens if not is_dot(t)]
        for i in range(0, len(words), size - overlap):
            chunks.append(" ".join(words[i:i + size])); pages.append(n)
            if i + size >= len(words): break
    return chunks, pages

def make_embedder(chunks):
    try:
        from sentence_transformers import SentenceTransformer
        fn, name = SentenceTransformer("all-MiniLM-L6-v2").encode, "MiniLM"
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(chunks)
        fn, name = (lambda t: v.transform(t).toarray()), "TF-IDF"
    def embed(texts):
        x = np.ascontiguousarray(fn(texts), "float32"); faiss.normalize_L2(x); return x
    return embed, name

# ---------- BM25 ----------
def tok(t): return [w for w in re.findall(r"\w+", t.lower()) if w not in ENGLISH_STOP_WORDS]

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(tok(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], float)
        self.avg, self.k1, self.b = (self.len.mean() or 1), k1, b
        df, n = Counter(w for c in self.tf for w in c), len(docs)
        self.idf = {w: math.log(1 + (n - d + .5) / (d + .5)) for w, d in df.items()}
    def scores(self, q):
        s = np.zeros(len(self.tf))
        for w in set(tok(q)):
            if w not in self.idf: continue
            for i, c in enumerate(self.tf):
                f = c.get(w, 0)
                if f: s[i] += self.idf[w] * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s

def load_reranker():
    try:
        from sentence_transformers import CrossEncoder
        m = CrossEncoder(os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
        return (lambda q, texts: m.predict([(q, t) for t in texts])), "cross-encoder"
    except Exception:
        return None, "no reranker (RRF only)"

# ---------- LLM (Groq, OpenAI-compatible) ----------
_llm_failed = [False]

def llm(prompt, max_tokens=700):
    key = os.getenv("GROQ_API_KEY")
    if not key or _llm_failed[0]: return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=60)
        r = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=max_tokens, temperature=0.2,
            extra_body={"reasoning_effort": "low"})
        return (r.choices[0].message.content or "").strip() or None
    except Exception as e:
        _llm_failed[0] = True
        get_logger("llm").warning("LLM call failed, LLM is switched off for this run: %s", e)
        return None

# ---------- logging: one file per method ----------
def method_logger(name, run):
    lg = get_logger(name)
    fh = logging.FileHandler(Path(LOGS_DIR) / f"{name}_{run}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s -%(name)s -%(message)s"))
    lg.addHandler(fh)
    return lg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="?"); ap.add_argument("--eval")
    a = ap.parse_args()
    path = (a.pdf or input("PDF ka path: ")).strip().strip("\"'")
    if not Path(path).is_file(): raise SystemExit(f"File nahi mili: {path}")
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    hlog, blog, clog = (method_logger(n, run) for n in ("hyde", "hybrid", "compare"))

    chunks, pages = read_pdf(path)
    if not chunks: raise SystemExit("PDF mein text nahi mila (scanned PDF? OCR chahiye)")
    embed, emb = make_embedder(chunks)
    x = embed(chunks)
    index = faiss.IndexHNSWFlat(x.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction, index.hnsw.efSearch = 200, 64
    index.add(x)
    bm25 = BM25(chunks)
    rerank, rr_name = load_reranker()
    use_llm = bool(os.getenv("GROQ_API_KEY"))
    hyde_mode = "LLM-written passage" if use_llm else "fallback: top chunk as pseudo-passage (no GROQ_API_KEY)"
    for lg in (hlog, blog, clog):
        lg.info("%s | %d chunks | embeddings=%s | reranker=%s | HyDE=%s",
                path, len(chunks), emb, rr_name, hyde_mode)

    def dense(qv, n):
        _, ids = index.search(qv[None], min(n, len(chunks)))
        return [int(i) for i in ids[0] if i >= 0]

    def baseline(query):
        qv = embed([query])[0]
        return [(i, float(x[i] @ qv)) for i in dense(qv, TOPK)]

    def hyde(query):
        qv = embed([query])[0]
        text = llm(f"Write a short passage (3-4 sentences) that directly answers this question, "
                   f"as if it came from a textbook. Use the same language style as the question.\n{query}", 400)
        if text is None:
            text = chunks[dense(qv, 1)[0]]
        hlog.info("Pseudo-passage for %r:\n%s", query, text[:400])
        v = (qv + embed([text])[0])[None]; faiss.normalize_L2(v); v = v[0]
        return [(i, float(x[i] @ v)) for i in dense(v, TOPK)]

    def hybrid(query):
        qv = embed([query])[0]
        d_ids = dense(qv, CAND)
        bm = bm25.scores(query)
        b_ids = [int(i) for i in np.argsort(-bm)[:CAND] if bm[i] > 0]
        fused = Counter()
        for ids in (d_ids, b_ids):
            for r, i in enumerate(ids, 1): fused[i] += 1 / (RRF_K + r)
        cand = [i for i, _ in fused.most_common(10)]
        if rerank and cand:
            sc = np.asarray(rerank(query, [chunks[i] for i in cand]), float)
            order = np.argsort(-sc)
            return [(cand[j], float(sc[j])) for j in order[:TOPK]]
        return [(i, fused[i]) for i in cand[:TOPK]]

    def answer(query, ids):
        ctx = "\n\n".join(f"[Page {pages[i]}] {chunks[i]}" for i in ids)
        return llm("Answer the question using ONLY the context below. If the answer is not in the "
                   "context, say so. Reply in the question's language and mention page numbers.\n\n"
                   f"Context:\n{ctx}\n\nQuestion: {query}\nAnswer:", 700)

    methods = [("Baseline (dense HNSW)", baseline, None),
               ("HyDE", hyde, hlog), ("Hybrid (BM25+dense+rerank)", hybrid, blog)]
    stats = {m: [] for m, _, _ in methods}      # correct-page rank per labeled query
    csv_paths = {m: Path(LOGS_DIR) / f"{m.split()[0].lower()}_{run}.csv" for m, _, _ in methods}

    def ask(query, label=None):
        if not embed([query])[0].any():
            print("Is sawaal ka koi word PDF mein nahi mila."); return None
        cmp_rows, tops, got, answers = [], {}, {}, {}
        for m, fn, lg in methods:
            t = time.perf_counter(); res = fn(query); ms = (time.perf_counter() - t) * 1000
            df = pd.DataFrame([{"query": query, "rank": r, "page": pages[i], "score": round(s, 4),
                                "chunk": chunks[i][:70]} for r, (i, s) in enumerate(res, 1)])
            if lg: lg.info("%s\n%s", m, df.to_markdown(index=False))
            df.assign(method=m).to_csv(csv_paths[m], mode="a", header=not csv_paths[m].exists(), index=False)
            ids, pg = [i for i, _ in res], [pages[i] for i, _ in res]
            tops[m], got[m] = set(ids), pg
            if use_llm:
                answers[m] = answer(query, ids)
                if answers[m]: (lg or clog).info("Answer [%s]:\n%s", m, answers[m])
            best = answers.get(m) or (chunks[ids[0]] if ids else "")
            log_qa("advanced_rag", run, path, query, m, best, pg,
                   "LLM" if answers.get(m) else "top chunk (no LLM)", round(ms, 1))
            rank = (pg.index(label) + 1) if label in pg else None
            if label is not None: stats[m].append(rank)
            cmp_rows.append({"method": m, "top3_pages": str(pg), "latency_ms": round(ms, 2),
                             "correct_page_rank": rank if label is not None else "-"})
        cdf = pd.DataFrame(cmp_rows)
        cdf.assign(query=query, answer=[answers.get(m, "") for m, _, _ in methods]).to_csv(Path(LOGS_DIR) / f"compare_{run}.csv", mode="a",
                                       header=not (Path(LOGS_DIR) / f"compare_{run}.csv").exists(), index=False)
        h, b = tops["HyDE"], tops["Hybrid (BM25+dense+rerank)"]
        clog.info("Q: %s (sahi page: %s)\n%s\nHyDE vs Hybrid overlap: %d/%d chunks",
                  query, label if label is not None else "unknown", cdf.to_markdown(index=False),
                  len(h & b), TOPK)
        return got

    if a.eval:
        for _, r in pd.read_csv(a.eval).iterrows(): ask(str(r["query"]), int(r["page"]))
    else:
        while True:
            q = input("\nSawaal poochiye (band karne ke liye 'exit'): ").strip()
            if q.lower() in ("exit", "quit"): break
            if not q: continue
            got = ask(q)
            if not got: continue
            ans = input("Sahi jawab kis page par hai? (number, Enter = skip): ").strip()
            if ans.isdigit():
                for m, pg in got.items():
                    stats[m].append((pg.index(int(ans)) + 1) if int(ans) in pg else None)
                clog.info("Label saved for %r: page %s", q, ans)

    # ---------- leaderboard ----------
    board = []
    for m, ranks in stats.items():
        n = len(ranks)
        if n: board.append({"method": m, "labeled_queries": n,
                            f"hit@{TOPK}": round(sum(r is not None for r in ranks) / n, 3),
                            "MRR": round(sum(1 / r for r in ranks if r) / n, 3)})
    if not board:
        clog.info("Koi sahi-page label nahi diya, isliye winner tay nahi ho sakta.")
        return
    board.sort(key=lambda r: (r["MRR"], r[f"hit@{TOPK}"]), reverse=True)
    verdict = ("Tie" if len(board) > 1 and board[0]["MRR"] == board[1]["MRR"]
               and board[0][f"hit@{TOPK}"] == board[1][f"hit@{TOPK}"] else board[0]["method"])
    clog.info("LEADERBOARD\n%s\nWinner: %s (sirf %d labeled queries par, chhota sample hai)",
              pd.DataFrame(board).to_markdown(index=False), verdict, board[0]["labeled_queries"])
    pd.DataFrame(board).to_csv(Path(LOGS_DIR) / f"leaderboard_{run}.csv", index=False)

if __name__ == "__main__":
    main()