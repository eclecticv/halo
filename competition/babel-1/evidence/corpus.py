"""Corpus-level evidence (needs the whole evidence file): shared-infrastructure links, near-duplicate / clone clusters,
cross-language semantic similarity, recycled screenshots, synchronized publishing.

Only counts and cluster sizes enter the evidence, never neighbour labels. The caller must declare the reference
partition; these features alone do not establish an inductive held-out evaluation.
Keys shared by more than MAX_SHARE registrables are treated as platform noise (Shopify bundles, Cloudflare IPs) and dropped.

  python corpus.py --run pilot    -> out/corpus_<run>.jsonl (id -> corpus fields), merged by render/eval
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import tiktoken

from ev_common import OUT, cache_get, cache_put, khash, secret, spend

MAX_SHARE = 30


def load(run):
    return [json.loads(l) for l in open(OUT / f"evidence_{run}.jsonl") if '"fatal"' not in l[:400]]


def share_keys(e):
    k = set()
    own = e.get("ownership") or {}
    for t, vals in (own.get("tracking_ids") or {}).items():
        for v in vals:
            k.add(f"id:{t}:{v}")
    ip = (own.get("shared_infra_keys") or {}).get("ip")
    if ip:
        k.add("ip:" + ip)
    for s in own.get("cert_siblings") or []:
        k.add("certpair:" + "|".join(sorted([s, e.get("registrable") or ""])))
    for h in ((e.get("technical") or {}).get("scripts") or {}).get("first_party_bundle_hashes") or []:
        k.add("bundle:" + h)
    return k


def embed(texts, model="text-embedding-3-small", use_cache=True):
    import httpx
    key = secret("openai_api_key")
    out, todo = [None] * len(texts), []
    for i, t in enumerate(texts):
        c = cache_get("emb_indexed_tokens_v1", model + khash(t)) if use_cache else None
        if c is not None:
            out[i] = c
        elif t.strip():
            todo.append(i)
    encoder = tiktoken.encoding_for_model(model)
    for b in range(0, len(todo), 32):
        idx = todo[b:b + 32]
        import time as _t
        for attempt in range(6):
            try:
                r = httpx.post("https://api.openai.com/v1/embeddings", headers={"Authorization": f"Bearer {key}"},
                               json={"model": model, "input": [encoder.encode(texts[i][:6000] or "-", disallowed_special=())[:8192] for i in idx]}, timeout=120)
                j = r.json()
                if "data" in j:
                    break
            except Exception:
                pass
            _t.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("embedding failed after retries")
        spend("openai_embeddings", j.get("usage", {}).get("total_tokens", 0) * 0.02 / 1e6, n=len(idx))
        response_rows = j["data"]
        by_index = {row["index"]: row for row in response_rows}
        if len(response_rows) != len(idx) or set(by_index) != set(range(len(idx))):
            raise ValueError("Embedding response indices must cover every request item exactly once")
        for request_index, i in enumerate(idx):
            d = by_index[request_index]
            out[i] = d["embedding"]
            if use_cache:
                cache_put("emb_indexed_tokens_v1", model + khash(texts[i]), d["embedding"])
        print(json.dumps({"stage": "embeddings", "completed": b + len(idx), "requested": len(todo)}), flush=True)
    return out


def main(run):
    E = load(run)
    regs = [e.get("registrable") or e["id"] for e in E]
    res = {e["id"]: {} for e in E}
    # 1) shared infrastructure / ids / bundles / cert pairs
    inv = defaultdict(set)
    keys = [share_keys(e) for e in E]
    for r, ks in zip(regs, keys):
        for k in ks:
            inv[k].add(r)
    for e, r, ks in zip(E, regs, keys):
        agg = defaultdict(set)
        for k in ks:
            others = inv[k] - {r}
            if not others or len(inv[k]) > MAX_SHARE:
                continue
            kind = k.split(":")[0] if not k.startswith("id:") else "tracking_id"
            agg[kind] |= others
        res[e["id"]]["links"] = {f"n_sites_sharing_{k}": len(v) for k, v in agg.items()}
        res[e["id"]]["links"]["n_linked_sites_any"] = len(set().union(*agg.values())) if agg else 0
    # 2) screenshot near-duplicates (pHash hamming <= 6)
    ph = [(i, int(p, 16)) for i, e in enumerate(E) for p in [((e.get("technical") or {}).get("screenshot_phash"))] if p]
    if len(ph) > 1:
        idx = np.array([i for i, _ in ph]); H = np.array([h for _, h in ph], dtype=np.uint64)
        for a, (i, h) in enumerate(ph):
            x = np.bitwise_xor(H, np.uint64(h))
            d = np.array([bin(int(v)).count("1") for v in x]) if len(x) < 3000 else np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
            near = {regs[idx[b]] for b in np.where(d <= 6)[0]} - {regs[i]}
            res[E[i]["id"]]["screenshot_near_duplicate_sites"] = len(near)
    # 3) text: lexical near-duplicates + multilingual semantic similarity
    texts = [((e.get("content") or {}).get("_text_for_similarity") or "") for e in E]
    has = [i for i, t in enumerate(texts) if len(t.split()) >= 40]
    if len(has) > 3:
        from sklearn.feature_extraction.text import TfidfVectorizer
        X = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=1, max_features=300000, sublinear_tf=True).fit_transform([texts[i] for i in has])
        S = (X @ X.T).toarray()
        emb = embed([texts[i][:6000] for i in has])
        M = np.array(emb, dtype=np.float32)
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        Se = M @ M.T
        for a, i in enumerate(has):
            other = [b for b, j in enumerate(has) if regs[j] != regs[i]]
            if not other:
                continue
            lex = S[a, other]; sem = Se[a, other]
            res[E[i]["id"]]["similarity"] = {"max_lexical_sim_other_site": round(float(lex.max()), 3),
                                             "n_sites_lexical_ge_0_8": int((lex >= 0.8).sum()),
                                             "max_semantic_sim_other_site": round(float(sem.max()), 3),
                                             "n_sites_semantic_ge_0_9": int((sem >= 0.9).sum()),
                                             "n_sites_semantic_ge_0_9_lexical_lt_0_5": int(((sem >= 0.9) & (lex < 0.5)).sum())}  # translated / paraphrased copies
        # clone clusters (union-find on semantic >= 0.92 across different registrables)
        par = list(range(len(has)))

        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for a in range(len(has)):
            for b in np.where(Se[a] >= 0.92)[0]:
                if b > a and regs[has[a]] != regs[has[b]]:
                    par[f(a)] = f(int(b))
        size = defaultdict(set)
        for a, i in enumerate(has):
            size[f(a)].add(regs[i])
        for a, i in enumerate(has):
            res[E[i]["id"]].setdefault("similarity", {})["clone_cluster_sites"] = len(size[f(a)])
    # 4) synchronized publishing: feed timestamps in the same 2-minute bin across different sites
    bins = defaultdict(set)
    for e, r in zip(E, regs):
        for t in (((e.get("content") or {}).get("cadence") or {}).get("timestamps") or []):
            bins[t // 120].add(r)
    for e, r in zip(E, regs):
        ts = (((e.get("content") or {}).get("cadence") or {}).get("timestamps") or [])
        if not ts:
            continue
        co = defaultdict(int)
        for t in ts:
            for o in bins[t // 120] - {r}:
                co[o] += 1
        res[e["id"]]["sync"] = {"n_sites_with_3plus_same_2min_posts": sum(1 for v in co.values() if v >= 3),
                                "max_shared_2min_posts_with_one_site": max(co.values()) if co else 0}
    p = OUT / f"corpus_{run}.jsonl"
    with open(p, "w") as fo:
        for k, v in res.items():
            fo.write(json.dumps({"id": k, **v}) + "\n")
    print(p, len(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True)
    main(ap.parse_args().run)
