"""GraphRAG on your PDF: entities + relations -> knowledge graph -> graph retrieval, with full logs.
pip install networkx matplotlib pypdf faiss-cpu scikit-learn pandas tabulate numpy
GROQ_API_KEY in .env  -> an LLM extracts entities/relations (first GRAPH_LLM_CHUNKS chunks, default 30);
no key                -> heuristic extraction (acronyms, Capitalized Phrases, frequent terms, co-occurrence).
Usage: python graph_rag.py file.pdf            (answers your questions)
       python graph_rag.py file.pdf --label    (also asks the correct page, for the leaderboard)
Logs : logs/graphrag_<time>.log (ALL entities, relations, per-query entity results) + CSVs + graph PNG
"""
import env_loader  # noqa: F401
import itertools, json, logging, os, re, sys, time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP, TfidfVectorizer
from advanced_rag import read_pdf, make_embedder, llm, tok
from logger import get_logger, LOGS_DIR
from qa_log import log_qa

TOPK = 3
ACRO = re.compile(r"\b[A-Z][A-Z0-9]{1,7}\b")
PHRASE = re.compile(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+){1,3}\b")

class GraphIndex:
    def __init__(self, chunks, pages):
        self.chunks, self.pages = chunks, pages
        self.ent = {}                      # key -> {name,type,chunks:set,mentions:int}
        self.rel = {}                      # (a,b,label) -> {weight,chunks:set}
        self.G = nx.Graph()
        self.mode = "heuristic"

    # ---------- extraction ----------
    def _add(self, key, name, typ, ci):
        e = self.ent.setdefault(key, {"name": name, "type": typ, "chunks": set(), "mentions": 0})
        e["chunks"].add(ci); e["mentions"] += 1

    def _add_rel(self, a, b, label, ci):
        if a == b: return
        a, b = sorted((a, b))
        r = self.rel.setdefault((a, b, label), {"weight": 0, "chunks": set()})
        r["weight"] += 1; r["chunks"].add(ci)

    def _llm_extract(self, ci):
        out = llm("Extract the key entities and relations from the text. Return ONLY JSON like "
                  '{"entities":[{"name":"","type":""}],"relations":[{"source":"","relation":"","target":""}]} '
                  "with at most 8 entities and 8 relations.\n\nTEXT:\n" + self.chunks[ci][:1500], 500)
        if not out: return None
        m = re.search(r"\{.*\}", out, re.S)
        try: return json.loads(m.group(0)) if m else None
        except json.JSONDecodeError: return None

    def _heuristic(self, ci, terms):
        text, found = self.chunks[ci], {}
        for m in ACRO.findall(text):
            if m.lower() not in STOP: found[m.lower()] = (m, "ACRONYM")
        for m in PHRASE.findall(text):
            w = m.split()
            while w and w[0].lower() in STOP: w = w[1:]
            if len(w) >= 2: found[" ".join(w).lower()] = (" ".join(w), "PHRASE")
        for t, rx in terms:
            if rx.search(text): found.setdefault(t, (t, "TERM"))
        return found

    def build(self):
        n_llm = int(os.getenv("GRAPH_LLM_CHUNKS", "30")) if os.getenv("GROQ_API_KEY") else 0
        try:
            v = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, token_pattern=r"[A-Za-z]{4,}")
            X = v.fit_transform(self.chunks)
            df = np.asarray((X > 0).sum(0)).ravel()
            terms = [(t, re.compile(r"\b" + re.escape(t) + r"\b", re.I))
                     for t in np.array(v.get_feature_names_out())[np.argsort(-df)[:80]]]
        except ValueError:
            terms = []
        llm_ok = 0
        for ci in range(len(self.chunks)):
            per_chunk = {}
            data = self._llm_extract(ci) if ci < n_llm else None
            if data:
                llm_ok += 1
                for e in data.get("entities", [])[:8]:
                    name = str(e.get("name", "")).strip()
                    if len(name) > 1: per_chunk[name.lower()] = (name, str(e.get("type", "ENTITY")).upper()[:20])
                for r in data.get("relations", [])[:8]:
                    s, t = str(r.get("source", "")).strip().lower(), str(r.get("target", "")).strip().lower()
                    if s and t:
                        for k in (s, t): per_chunk.setdefault(k, (k, "ENTITY"))
                        self._add_rel(s, t, str(r.get("relation", "related to"))[:40].lower(), ci)
            else:
                per_chunk = self._heuristic(ci, terms)
                # drop an entity that is only a part of a longer one in the same chunk ("gradient" in "vanishing gradient")
                per_chunk = {k: v for k, v in per_chunk.items() if not any(
                    k2 != k and re.search(r"\b" + re.escape(k) + r"\b", k2) for k2 in per_chunk)}
                keys = sorted(per_chunk)[:15]
                for a, b in itertools.combinations(keys, 2): self._add_rel(a, b, "co-occurs", ci)
            for key, (name, typ) in per_chunk.items(): self._add(key, name, typ, ci)
        self.mode = f"LLM for {llm_ok}/{n_llm} chunks + heuristic for the rest" if llm_ok else "heuristic (no LLM)"
        for k in self.ent: self.G.add_node(k)
        for (a, b, label), r in self.rel.items():
            if a in self.ent and b in self.ent:
                if self.G.has_edge(a, b):
                    self.G[a][b]["weight"] += r["weight"]; self.G[a][b]["labels"].add(label)
                else: self.G.add_edge(a, b, weight=r["weight"], labels={label})
        return self

    # ---------- tables ----------
    def entities_df(self):
        return pd.DataFrame([{"entity": e["name"], "type": e["type"], "mentions": e["mentions"],
                              "degree": self.G.degree(k), "chunks": len(e["chunks"]),
                              "pages": sorted({self.pages[c] for c in e["chunks"]})}
                             for k, e in self.ent.items()]).sort_values(["mentions", "degree"], ascending=False)

    def relations_df(self):
        return pd.DataFrame([{"source": self.ent[a]["name"], "relation": "; ".join(sorted(d["labels"])),
                              "target": self.ent[b]["name"], "weight": d["weight"],
                              "pages": sorted({self.pages[c] for lab in d["labels"]
                                               for c in self.rel.get((min(a, b), max(a, b), lab), {"chunks": []})["chunks"]})}
                             for a, b, d in self.G.edges(data=True)]).sort_values("weight", ascending=False)

    # ---------- retrieval ----------
    def search(self, query, dense=None, k=TOPK):
        ql, qt = query.lower(), set(tok(query))
        seeds = {}
        for key in self.ent:
            if re.search(r"\b" + re.escape(key) + r"\b", ql): seeds[key] = 1.0
            else:
                t = set(tok(key))
                if t and t <= qt: seeds[key] = 0.8
        score = dict(seeds)
        for s, ss in seeds.items():
            nbs = sorted(self.G[s].items(), key=lambda kv: -kv[1]["weight"])[:10]
            wmax = nbs[0][1]["weight"] if nbs else 1
            for nb, d in nbs:
                if nb not in seeds: score[nb] = max(score.get(nb, 0), 0.25 * ss * d["weight"] / wmax)
        cs = Counter()
        for key, sc in score.items():
            for c in self.ent[key]["chunks"]: cs[c] += sc
        cand = set(cs)
        if dense is not None: cand |= set(np.argsort(-dense)[:10].tolist())
        final = {c: cs.get(c, 0) + (0.5 * float(dense[c]) if dense is not None else 0) for c in cand}
        top = sorted(final, key=final.get, reverse=True)[:k]
        rows = []
        for key, sc in sorted(score.items(), key=lambda kv: -kv[1]):
            e = self.ent[key]; best = max(e["chunks"], key=lambda c: (cs[c], -c))
            rows.append({"entity": e["name"], "type": e["type"], "role": "seed" if key in seeds else "neighbor",
                         "entity_score": round(sc, 3), "chunks": len(e["chunks"]),
                         "pages": sorted({self.pages[c] for c in e["chunks"]}),
                         "best_chunk": f"p{self.pages[best]}: {self.chunks[best][:50]}"})
        return {"seeds": list(seeds), "entity_rows": rows, "graph_hit": bool(cs),
                "chunks": [(c, final[c], cs.get(c, 0)) for c in top]}

    def save_png(self, path, top=40):
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            keep = [k for k, _ in sorted(self.G.degree, key=lambda kv: -kv[1])[:top]]
            H = self.G.subgraph(keep)
            pos = nx.spring_layout(H, seed=1, k=0.9)
            plt.figure(figsize=(14, 10))
            nx.draw_networkx(H, pos, labels={k: self.ent[k]["name"] for k in H}, node_size=[200 + 60 * H.degree(k) for k in H],
                             font_size=8, node_color="#9ecae1", edge_color="#bbbbbb", width=[0.3 + 0.3 * d["weight"] for *_, d in H.edges(data=True)])
            plt.axis("off"); plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()
            return True
        except Exception as e:
            get_logger("graphrag").warning("graph PNG skipped: %s", e); return False

def md(df, n=None):
    return (df.head(n) if n else df).to_markdown(index=False) if len(df) else "(empty)"

def file_logger(name, run):
    lg = logging.getLogger(name); lg.setLevel(logging.INFO); lg.propagate = False
    fh = logging.FileHandler(Path(LOGS_DIR) / f"graphrag_{run}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s -%(name)s -%(message)s")); lg.addHandler(fh)
    return lg

def main():
    label_mode = "--label" in sys.argv              # page-label questions only with --label
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = (args[0] if args else input("PDF ka path: ")).strip().strip("\"'")
    if not Path(path).is_file(): sys.exit(f"File nahi mili: {path}")
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = get_logger("graphrag")
    fh = logging.FileHandler(Path(LOGS_DIR) / f"graphrag_{run}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s -%(name)s -%(message)s")); log.addHandler(fh)
    chunks, pages = read_pdf(path)
    if not chunks: sys.exit("PDF mein text nahi mila (scanned PDF? OCR chahiye)")
    embed, emb = make_embedder(chunks); x = embed(chunks)
    t = time.perf_counter(); g = GraphIndex(chunks, pages).build()
    ents, rels = g.entities_df(), g.relations_df()
    log.info("%s | %d chunks | embeddings=%s\nGRAPH BUILT in %.1fs: %d entities, %d relations | extraction: %s",
             path, len(chunks), emb, time.perf_counter() - t, len(ents), len(rels), g.mode)
    log.info("TOP 15 ENTITIES (full list in the .log file / CSV)\n%s\n\nTOP 15 RELATIONS\n%s", md(ents, 15), md(rels, 15))
    # full tables: file only (console would flood)
    for h in log.handlers:
        if isinstance(h, logging.FileHandler):
            rec = logging.LogRecord("graphrag", logging.INFO, "", 0, "ALL ENTITIES\n%s\n\nALL RELATIONS\n%s" % (md(ents), md(rels)), None, None)
            h.handle(rec)
    ents.to_csv(Path(LOGS_DIR) / f"graphrag_entities_{run}.csv", index=False)
    rels.to_csv(Path(LOGS_DIR) / f"graphrag_relations_{run}.csv", index=False)
    if g.save_png(Path(LOGS_DIR) / f"graphrag_{run}.png"): log.info("Graph image saved: logs/graphrag_%s.png", run)

    stats = {"Baseline (dense)": [], "GraphRAG": []}
    while True:
        q = input("\nSawaal poochiye (band karne ke liye 'exit'): ").strip()
        if q.lower() in ("exit", "quit"): break
        if not q: continue
        qv = embed([q])[0]
        dense = x @ qv if qv.any() else None
        t0 = time.perf_counter(); res = g.search(q, dense); ms = (time.perf_counter() - t0) * 1000
        base = [int(i) for i in np.argsort(-dense)[:TOPK]] if dense is not None else []
        rows = [{"rank": r, "page": pages[c], "score": round(s, 4), "graph_score": round(gs, 3), "chunk": chunks[c][:60]}
                for r, (c, s, gs) in enumerate(res["chunks"], 1)]
        brow = [{"rank": r, "page": pages[c], "score": round(float(dense[c]), 4), "chunk": chunks[c][:60]}
                for r, c in enumerate(base, 1)]
        note = "" if res["graph_hit"] else "\nKoi entity sawaal se match nahi hui, isliye result dense order par hai."
        log.info("Q: %s | graph search %.2f ms | seed entities: %s%s\n\nENTITY RESULTS (every entity used: seeds + neighbors)\n%s"
                 "\n\nGRAPHRAG TOP-%d\n%s\n\nBASELINE (dense) TOP-%d\n%s", q, ms, res["seeds"] or "none", note,
                 md(pd.DataFrame(res["entity_rows"])), TOPK, md(pd.DataFrame(rows)), TOPK, md(pd.DataFrame(brow)))
        pd.DataFrame(res["entity_rows"]).assign(query=q).to_csv(Path(LOGS_DIR) / f"graphrag_entity_results_{run}.csv",
            mode="a", index=False, header=not (Path(LOGS_DIR) / f"graphrag_entity_results_{run}.csv").exists())
        def answer(ids):
            ctx = "\n\n".join(f"[page {pages[c]}] {chunks[c]}" for c in ids)
            return llm("Answer the question using ONLY the context below. If the answer is not there, say so. "
                       "Mention page numbers.\n\nContext:\n" + ctx + f"\n\nQuestion: {q}", 600)
        g_ids = [c for c, _, _ in res["chunks"]]
        a_base = None
        a_graph = answer(g_ids) if os.getenv("GROQ_API_KEY") and g_ids else None
        if a_graph:
            a_base = answer(base) if base else None
            log.info("ANSWER [GraphRAG]\n%s\n\nANSWER [Baseline (dense)]\n%s", a_graph, a_base or "(none)")
        elif g_ids:
            log.info("Sabse relevant hissa (page %d):\n%s", pages[g_ids[0]], chunks[g_ids[0]])
        log_qa("graph_rag", run, path, q, "GraphRAG", a_graph or (chunks[g_ids[0]] if g_ids else ""),
               [pages[c] for c in g_ids], "LLM" if a_graph else "top chunk (no LLM)", round(ms, 1))
        log_qa("graph_rag", run, path, q, "Baseline (dense)", a_base or (chunks[base[0]] if base else ""),
               [pages[c] for c in base], "LLM" if a_base else "top chunk (no LLM)")
        if label_mode:
            ans = input("Sahi jawab kis page par hai? (number, Enter = skip): ").strip()
            if ans.isdigit():
                for name, got in (("GraphRAG", [r["page"] for r in rows]), ("Baseline (dense)", [r["page"] for r in brow])):
                    stats[name].append(got.index(int(ans)) + 1 if int(ans) in got else None)
    board = [{"method": m, "labeled_queries": len(v), f"hit@{TOPK}": round(sum(r is not None for r in v) / len(v), 3),
              "MRR": round(sum(1 / r for r in v if r) / len(v), 3)} for m, v in stats.items() if v]
    if board:
        board.sort(key=lambda r: (r["MRR"], r[f"hit@{TOPK}"]), reverse=True)
        pd.DataFrame(board).to_csv(Path(LOGS_DIR) / f"graphrag_leaderboard_{run}.csv", index=False)
        tie = len(board) > 1 and board[0]["MRR"] == board[1]["MRR"] and board[0][f"hit@{TOPK}"] == board[1][f"hit@{TOPK}"]
        log.info("LEADERBOARD\n%s\nWinner: %s (sirf %d labeled queries par)", md(pd.DataFrame(board)),
                 "Tie" if tie else board[0]["method"], board[0]["labeled_queries"])

if __name__ == "__main__":
    main()