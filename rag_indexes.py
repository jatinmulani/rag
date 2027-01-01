"""RAG retrieval with HNSW, IVF, DiskANN and ScaNN; one log table per index.
pip install faiss-cpu scann scikit-learn pandas tabulate
Optional: sentence-transformers (better embeddings), diskannpy (real DiskANN)
Usage: python rag_indexes.py [folder_with_txt_files]
"""
import sys, time, tempfile
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, faiss
from logger import get_logger, LOGS_DIR

log = get_logger("rag")

K = 3
LOG_DIR = Path(LOGS_DIR)

SAMPLE = [
 "RAG retrieves relevant documents and gives them to a language model as context.",
 "A vector index finds the nearest embeddings quickly without scanning every vector.",
 "HNSW is a multi-layer graph index with high recall and higher memory use.",
 "IVF clusters vectors into lists and searches only the closest lists.",
 "DiskANN keeps a Vamana graph on SSD to search very large datasets with little RAM.",
 "ScaNN uses partitioning and anisotropic quantization for fast search.",
 "Chunking splits long documents into small overlapping pieces before embedding.",
 "Recall measures how many true nearest neighbours an approximate search returns.",
]
QUERIES = ["What is RAG?", "Which index works from SSD?",
           "How does IVF search?", "What does recall measure?"]

def load_chunks(folder, size=80, overlap=20):
    if not folder:
        return SAMPLE
    chunks = []
    for f in sorted(Path(folder).glob("*.txt")):
        words = f.read_text(encoding="utf-8").split()
        chunks += [" ".join(words[i:i+size]) for i in range(0, len(words), size-overlap)]
    if not chunks:
        sys.exit("No text found in .txt files")
    return chunks

def embed(chunks, queries):
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("all-MiniLM-L6-v2")
        x, q, name = m.encode(chunks), m.encode(queries), "MiniLM"
    except Exception as e:
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer()
        x, q, name = v.fit_transform(chunks).toarray(), v.transform(queries).toarray(), "TF-IDF"
    x, q = np.ascontiguousarray(x, "float32"), np.ascontiguousarray(q, "float32")
    faiss.normalize_L2(x); faiss.normalize_L2(q)
    return x, q, name

# Each builder returns (label, search(query_vector) -> ids)
def hnsw(x):
    idx = faiss.IndexHNSWFlat(x.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction, idx.hnsw.efSearch = 200, 64
    idx.add(x)
    return "HNSW (faiss)", lambda q: idx.search(q[None], K)[1][0]

def ivf(x):
    nlist = max(1, min(int(np.sqrt(len(x))), len(x)//39))  # faiss wants ~39 points/list
    quant = faiss.IndexFlatIP(x.shape[1])
    idx = faiss.IndexIVFFlat(quant, x.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
    idx.train(x); idx.add(x); idx.nprobe = max(1, nlist//4)
    return f"IVF (nlist={nlist}, nprobe={idx.nprobe})", lambda q: idx.search(q[None], K)[1][0]

def vamana(x, R=32, L=64, alpha=1.2):
    n = len(x); rng = np.random.default_rng(0)
    g = [set(rng.choice(n, min(R, n), replace=False).tolist()) - {i} for i in range(n)]
    start = int(np.argmax(x @ x.mean(0)))
    dist = lambda a, ids: 2 - 2 * (x[ids] @ a)
    def greedy(q, size):
        best, seen = {start: float(dist(q, [start])[0])}, set()
        while True:
            todo = [i for i in best if i not in seen]
            if not todo: return best, seen
            p = min(todo, key=best.get); seen.add(p)
            new = list(g[p])
            if new: best.update(zip(new, dist(q, new).tolist()))
            best = dict(sorted(best.items(), key=lambda t: t[1])[:size])
    def prune(p, cand, a):
        cand = list(set(cand) - {p}); out = []
        cand.sort(key=dict(zip(cand, dist(x[p], cand).tolist())).get)
        while cand and len(out) < R:
            c = cand.pop(0); out.append(c)
            if cand:
                dc, dp = dist(x[c], cand), dist(x[p], cand)
                cand = [v for v, u, w in zip(cand, dc, dp) if a * u > w]
        return set(out)
    for a in (1.0, alpha):
        for p in rng.permutation(n).tolist():
            _, seen = greedy(x[p], L)
            g[p] = prune(p, seen | g[p], a)
            for j in g[p]:
                g[j].add(p)
                if len(g[j]) > R: g[j] = prune(j, g[j], a)
    return lambda q: list(greedy(q, max(L, K))[0])[:K]

def diskann(x):
    try:
        import diskannpy as dap
    except ImportError:
        return "DiskANN (Vamana fallback, in RAM)", vamana(x)
    d = tempfile.mkdtemp()
    dap.build_disk_index(data=x, distance_metric="l2", index_directory=d,
        complexity=64, graph_degree=32, search_memory_maximum=1.0,
        build_memory_maximum=2.0, num_threads=1, vector_dtype=np.float32)
    idx = dap.StaticDiskIndex(index_directory=d, num_threads=1, num_nodes_to_cache=10)
    return "DiskANN (diskannpy, SSD)", lambda q: idx.search(q, k_identifier=K,
        complexity=64, beam_width=2).identifiers

def scann_index(x):
    import scann
    b = scann.scann_ops_pybind.builder(x, K, "dot_product")
    if len(x) >= 1000:
        leaves = int(np.sqrt(len(x)))
        b = b.tree(leaves, max(1, leaves//4), training_sample_size=len(x)) \
             .score_ah(2, anisotropic_quantization_threshold=0.2).reorder(50)
    else:
        b = b.score_brute_force()  # too little data to partition
    s = b.build()
    return "ScaNN" + ("" if len(x) >= 1000 else " (brute force)"), lambda q: s.search(q)[0]

def main():
    chunks = load_chunks(sys.argv[1] if len(sys.argv) > 1 else None)
    x, qv, emb = embed(chunks, QUERIES)
    K_ = min(K, len(x))
    for query, q in zip(QUERIES, qv):
        if not q.any():
            log.warning("No word of %r is in the documents; its results and recall are meaningless", query)
    truth = [np.sort(x @ q)[-K_] - 1e-6 for q in qv]  # k-th best score; ties count
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = []
    for key, builder in [("hnsw", hnsw), ("ivf", ivf), ("diskann", diskann), ("scann", scann_index)]:
        try:
            t = time.perf_counter(); label, search = builder(x)
            build_ms = (time.perf_counter() - t) * 1000
        except Exception as e:
            log.exception("%s skipped", key); continue
        rows, lat, rec = [], [], []
        for query, q, gt in zip(QUERIES, qv, truth):
            t = time.perf_counter(); ids = search(q)
            ms = (time.perf_counter() - t) * 1000
            ids = [int(i) for i in ids if i >= 0]
            lat.append(ms); rec.append(sum(float(x[i] @ q) >= gt for i in ids) / K_)
            rows += [{"query": query, "rank": r, "chunk_id": i,
                      "score": round(float(x[i] @ q), 4), "latency_ms": round(ms, 3),
                      "chunk": chunks[i][:70]} for r, i in enumerate(ids, 1)]
        df = pd.DataFrame(rows)
        df.to_csv(LOG_DIR / f"{key}_{run}.csv", index=False)
        table = df.to_markdown(index=False)
        log.info("%s | %s\n%s", label, emb, table)
        summary.append({"index": label, "build_ms": round(build_ms, 2),
                        "avg_latency_ms": round(np.mean(lat), 3),
                        f"recall@{K_}": round(np.mean(rec), 3)})
    s = pd.DataFrame(summary)
    s.to_csv(LOG_DIR / f"summary_{run}.csv", index=False)
    log.info("SUMMARY\n%s", s.to_markdown(index=False))

if __name__ == "__main__":
    main()