"""PDF RAG: ask your own questions; one log table per index.
pip install pypdf faiss-cpu scikit-learn pandas tabulate numpy
(scann: Linux/WSL only; sentence-transformers optional, better matching)
Needs rag_indexes.py and logger.py in the same folder.
Usage: python ask_pdf.py [file.pdf]
"""
import re, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from pypdf import PdfReader
from logger import get_logger, LOGS_DIR
from rag_indexes import hnsw, ivf, diskann, scann_index, faiss, K

log = get_logger("ask_pdf")
DOTS = set(".\u2024\u2027\u00b7\u2022\u2026\u22c5\u200b\u00a0 ")   # dot-leader characters

def is_dot_token(t):
    return bool(t) and set(t) <= DOTS

def read_pdf(path, size=120, overlap=30):
    chunks, pages = [], []
    for n, page in enumerate(PdfReader(path).pages, 1):
        tokens = (page.extract_text() or "").split()
        dots = sum(is_dot_token(t) for t in tokens)
        if tokens and dots / len(tokens) > 0.15:   # contents page: skip
            log.info("Page %d skipped (contents page)", n)
            continue
        words = [t for t in tokens if not is_dot_token(t)]
        for i in range(0, len(words), size - overlap):
            chunks.append(" ".join(words[i:i + size])); pages.append(n)
            if i + size >= len(words): break
    return chunks, pages

def make_embedder(chunks):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        fn, name = model.encode, "MiniLM"
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(chunks)
        fn, name = (lambda t: v.transform(t).toarray()), "TF-IDF"
    def embed(texts):
        x = np.ascontiguousarray(fn(texts), "float32")
        faiss.normalize_L2(x)
        return x
    return embed, name

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else input("PDF ka path: ")
    path = path.strip().strip("\"'")
    if not Path(path).is_file():
        sys.exit(f"File nahi mili: {path}")
    chunks, pages = read_pdf(path)
    if not chunks:
        sys.exit("PDF mein text nahi mila (shayad scanned PDF hai, OCR chahiye)")
    embed, emb = make_embedder(chunks)
    x = embed(chunks)
    log.info("%s: %d chunks, embeddings=%s", path, len(chunks), emb)
    indexes = []
    for key, build in [("hnsw", hnsw), ("ivf", ivf), ("diskann", diskann), ("scann", scann_index)]:
        try:
            indexes.append((key, *build(x)))
        except Exception as e:
            log.warning("%s skipped: %s", key, e)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    while True:
        query = input("\nSawaal poochiye (band karne ke liye 'exit'): ").strip()
        if query.lower() in ("exit", "quit"): break
        if not query: continue
        q = embed([query])[0]
        if not q.any():
            print("Is sawaal ka koi word PDF mein nahi mila. PDF ki language aur words mein poochiye.")
            continue
        k = min(K, len(x))
        truth = set(np.argsort(-(x @ q))[:k].tolist())
        summary = []
        for key, label, search in indexes:
            t = time.perf_counter(); ids = search(q)
            ms = (time.perf_counter() - t) * 1000
            ids = [int(i) for i in ids if i >= 0][:k]
            df = pd.DataFrame([{"query": query, "rank": r, "page": pages[i],
                "score": round(float(x[i] @ q), 4), "chunk": chunks[i][:70]}
                for r, i in enumerate(ids, 1)])
            log.info("%s\n%s", label, df.to_markdown(index=False))
            csv = Path(LOGS_DIR) / f"{key}_{run}.csv"
            df.to_csv(csv, mode="a", header=not csv.exists(), index=False)
            summary.append({"index": label, "latency_ms": round(ms, 3),
                            f"recall@{k}": round(len(truth & set(ids)) / k, 3)})
        log.info("SUMMARY\n%s", pd.DataFrame(summary).to_markdown(index=False))
        best = int(np.argmax(x @ q))
        log.info("Q: %s\nSabse relevant hissa (page %d):\n%s", query, pages[best], chunks[best])

if __name__ == "__main__":
    main()