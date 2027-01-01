"""Shared RAG engine used by the MCP servers (PDF -> indexes, HyDE, Hybrid, compare)."""
import logging, os, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, faiss
from advanced_rag import read_pdf, make_embedder, BM25, load_reranker, llm
from rag_indexes import hnsw, ivf, diskann, scann_index
from logger import get_logger, LOGS_DIR

TOPK, CAND, RRF_K = 3, 20, 60
COMPARE_CSV = Path(LOGS_DIR) / "mcp_compare.csv"

def server_logger(name):
    """Own log file per MCP server: logs/mcp_<name>_<time>.log (goes to stderr, never stdout)."""
    lg = get_logger(name)
    fh = logging.FileHandler(Path(LOGS_DIR) / f"mcp_{name}_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s -%(name)s -%(message)s"))
    lg.addHandler(fh)
    return lg

def for_llm(results):
    return "\n\n".join(f"[{r['rank']}] page {r['page']} | score {r['score']}\n{r['text']}" for r in results)

def for_log(results):
    return pd.DataFrame([{**r, "text": r["text"][:70]} for r in results]).to_markdown(index=False)

def leaderboard(csv_path=COMPARE_CSV):
    if not Path(csv_path).exists(): return None
    df = pd.read_csv(csv_path)
    df = df[df["correct_page"] > 0]
    if df.empty: return None
    rows = []
    for m, g in df.groupby("method"):
        r = g["rank"].astype(float)
        rows.append({"method": m, "labeled_queries": len(g), "hit@3": round((r > 0).mean(), 3),
                     "MRR": round(float(np.where(r > 0, 1 / np.maximum(r, 1), 0).mean()), 3)})
    return pd.DataFrame(rows).sort_values(["MRR", "hit@3"], ascending=False)

class Engine:
    path = None

    def load(self, path):
        path = str(Path(path.strip().strip("\"'")).expanduser())
        if not Path(path).is_file(): raise FileNotFoundError(f"File nahi mili: {path}")
        chunks, pages = read_pdf(path)
        if not chunks: raise ValueError("PDF mein text nahi mila (scanned PDF? OCR chahiye)")
        self.chunks, self.pages = chunks, pages
        self.embed, self.emb = make_embedder(chunks)
        self.x = self.embed(chunks)
        self.dense_index = faiss.IndexHNSWFlat(self.x.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        self.dense_index.hnsw.efConstruction, self.dense_index.hnsw.efSearch = 200, 64
        self.dense_index.add(self.x)
        self.bm25 = BM25(chunks)
        self.rerank, self.rr_name = load_reranker()
        self.indexes, self.skipped = {}, {}
        for key, build in (("hnsw", hnsw), ("ivf", ivf), ("diskann", diskann), ("scann", scann_index)):
            try: self.indexes[key] = build(self.x)
            except Exception as e: self.skipped[key] = str(e)[:120]
        self.path = path
        return (f"Loaded {Path(path).name}: {len(chunks)} chunks, embeddings={self.emb}, "
                f"reranker={self.rr_name}, indexes={list(self.indexes)}, skipped={self.skipped or 'none'}")

    def ensure(self):
        if self.path is None:
            p = os.getenv("RAG_PDF")
            if not p: raise RuntimeError("Koi PDF load nahi hai. Pehle load_pdf(path) call karo ya RAG_PDF set karo.")
            self.load(p)

    def _qv(self, q):
        self.ensure()
        qv = self.embed([q])[0]
        if not qv.any(): raise ValueError("Is sawaal ka koi word PDF mein nahi mila")
        return qv

    def _dense(self, qv, n):
        _, ids = self.dense_index.search(qv[None], min(n, len(self.chunks)))
        return [int(i) for i in ids[0] if i >= 0]

    def _fmt(self, pairs):
        return [{"rank": r, "page": self.pages[i], "score": round(float(s), 4), "text": self.chunks[i]}
                for r, (i, s) in enumerate(pairs, 1)]

    def search_index(self, query, index):
        qv = self._qv(query)
        if index not in self.indexes:
            raise ValueError(f"Index '{index}' available nahi. Available: {list(self.indexes)}, skipped: {self.skipped}")
        label, fn = self.indexes[index]
        ids = [int(i) for i in fn(qv) if i >= 0]
        return label, self._fmt([(i, self.x[i] @ qv) for i in ids])

    def baseline(self, query):
        qv = self._qv(query)
        return self._fmt([(i, self.x[i] @ qv) for i in self._dense(qv, TOPK)])

    def hyde(self, query):
        qv = self._qv(query)
        text = llm("Write a short passage (3-4 sentences) that directly answers this question, as if it "
                   f"came from a textbook. Use the same language style as the question.\n{query}", 400)
        mode = "LLM (Groq)"
        if text is None:
            text, mode = self.chunks[self._dense(qv, 1)[0]], "fallback: top chunk (no LLM)"
        v = (qv + self.embed([text])[0])[None]; faiss.normalize_L2(v); v = v[0]
        return text, mode, self._fmt([(i, self.x[i] @ v) for i in self._dense(v, TOPK)])

    def hybrid(self, query):
        qv = self._qv(query)
        d_ids, bm = self._dense(qv, CAND), self.bm25.scores(query)
        b_ids = [int(i) for i in np.argsort(-bm)[:CAND] if bm[i] > 0]
        fused = Counter()
        for ids in (d_ids, b_ids):
            for r, i in enumerate(ids, 1): fused[i] += 1 / (RRF_K + r)
        cand = [i for i, _ in fused.most_common(10)]
        if self.rerank and cand:
            sc = np.asarray(self.rerank(query, [self.chunks[i] for i in cand]), float)
            return self._fmt([(cand[j], sc[j]) for j in np.argsort(-sc)[:TOPK]])
        return self._fmt([(i, fused[i]) for i in cand[:TOPK]])

    def graph(self):
        self.ensure()
        if getattr(self, "_graph_for", None) != self.path:
            from graph_rag import GraphIndex
            self._graph, self._graph_for = GraphIndex(self.chunks, self.pages).build(), self.path
        return self._graph

    def graphrag(self, query):
        g = self.graph()
        qv = self.embed([query])[0]
        info = g.search(query, self.x @ qv if qv.any() else None)
        return self._fmt([(c, s) for c, s, _ in info["chunks"]]), info

ENGINE = Engine()