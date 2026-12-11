"""Operator-grouped splits for BABEL-1 (one rule for sampling, rendering and evaluation).

A split unit is an OPERATOR group, not a domain: every row that shares an operator (a campaign, a clone family, a
prompt template), a registrable domain, or a label-source group lands in the same split. Rows are merged with
union-find over those keys, then each merged group is assigned train/val/test by a seeded hash (70/15/15).

Dominant operators: a group holding more than DOMINANT_SHARE of one vector's positives is pinned to TRAIN. Otherwise
one operator (Portal Kombat is 43 of 45 pilot influence positives) would either be all of test or none of train.
The consequence is stated in every report: the influence test then measures other operators, not Portal Kombat.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

SEED = 20261205
SPLIT_CUTS = (0.70, 0.85)          # train < 0.70 <= val < 0.85 <= test
DOMINANT_SHARE = 0.25
VECTORS = ["prompt_injection", "influence_network", "phishing", "action_lure", "scam_commerce"]

# Sources whose rows are one operator by construction (documented campaigns).
SOURCE_OPERATOR = {
    "viginum_portal_kombat": "op:portal_kombat",   # VIGINUM, Portal Kombat (one operator, several cohorts)
}


def operator_key(meta: dict, registrable: str | None) -> str:
    src = meta.get("source")
    if src in SOURCE_OPERATOR:
        return SOURCE_OPERATOR[src]
    g = meta.get("group") or ""
    if g.startswith(("op:", "browsesafe_tmpl:", "campaign:")):
        return g
    return "dom:" + (registrable or g.split(":", 1)[-1] or "?")


def stable_unit(key: str) -> float:
    h = hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def assign(rows: list[dict]) -> dict[str, dict]:
    """rows: dicts with id, registrable, meta{source, group, labels}. Returns id -> {group, split, pinned}."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    keys = {}
    for r in rows:
        m = r.get("meta") or r
        ks = [operator_key(m, r.get("registrable"))]
        if r.get("registrable"):
            ks.append("dom:" + r["registrable"])
        if m.get("group"):
            ks.append("lab:" + m["group"])
        for k in ks[1:]:
            union(ks[0], k)
        keys[r["id"]] = ks[0]
    comp = {rid: find(k) for rid, k in keys.items()}
    # readable group id: prefer an op: key inside the component
    members = defaultdict(set)
    for k in list(parent):
        members[find(k)].add(k)
    name = {root: (sorted(k for k in ks if k.startswith("op:")) or sorted(ks))[0] for root, ks in members.items()}
    # dominant operators per vector
    pos = defaultdict(Counter)
    for r in rows:
        labs = (r.get("meta") or r).get("labels") or {}
        for v in VECTORS:
            if labs.get(v) == 1:
                pos[v][comp[r["id"]]] += 1
    pinned = {g for v, c in pos.items() for g, n in c.items() if n > DOMINANT_SHARE * sum(c.values()) and sum(c.values()) >= 8}
    out = {}
    for r in rows:
        g = comp[r["id"]]
        u = stable_unit(name[g])
        split = "train" if g in pinned else ("train" if u < SPLIT_CUTS[0] else "val" if u < SPLIT_CUTS[1] else "test")
        out[r["id"]] = {"group": name[g], "split": split, "pinned_dominant_operator": g in pinned}
    return out
