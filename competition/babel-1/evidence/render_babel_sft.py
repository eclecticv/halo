"""BABEL-1 SFT renderer: babel.evidence/0.1 records -> chat-format SFT rows for gpt-oss-20b (Halo / whitehalo 1.3.0).

Replaces halo-run/render_sft.py (legacy five vectors, yes/no tokens). Input = the evidence file rendered by
render_evidence.render() (findings grouped by vector signature, every line "[src: ...]"). Target = fixed-shape JSON:
all five vectors, each {status, p_low, p_high, indicators}, plus decision go | caution | no_go.

Rules (all deterministic, SEED below):
- Labels -> ranges by label strength: positive A (0.85, 0.99), B (0.70, 0.95), C (0.50, 0.85);
  negative A (0.01, 0.08), B (0.02, 0.12), C (0.03, 0.25). Null label -> status not_assessed, null bounds.
- Cited indicators = the documented FIRE rules (render_evidence.FIRE) that trigger in the rendered view. Negatives cite none.
- A positive whose evidence, in this view, triggers no indicator is "weak": the label says risky but the evidence shown
  does not corroborate it, so the target is an uncertain range WEAK_RANGE with no citations (policy "weak", default),
  or the row is dropped (policy "drop"). Counts are reported either way. It never emits "high risk, nothing cited".
- Decision is a function of the answer's own ranges (stated in the system prompt, so every benchmark model gets it):
  no_go if any assessed p_low >= 0.70; else caution if any assessed p_high >= 0.50; else go; caution if nothing assessed.
  Read: no_go = even the optimistic end of a range says the risk is likely; caution = the range admits even-odds risk.
- Splits: operator-grouped (groups.py). View policy: network-only observations always render the network_only view;
  in TRAIN only, other rows with network evidence also get an extra network_only rendering with probability
  NET_AUG_P, so "only registry evidence" is not a shortcut for "malicious". Val/test: one canonical view per row.
- Example ids are salted SHA-256 hashes; the id -> source map is written to a PRIVATE sidecar outside the dataset dir.
- Never in model input or the dataset rows: source, stratum, rank, band, labels, group, split.

  python render_babel_sft.py --run pilot4 --out ../halo-run/sft-data-babel [--no-indicator-policy weak|drop]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import groups
from render_evidence import SYSTEM, VECTORS, fired, merge, render

SEED = 20261205
NET_AUG_P = 0.25
SMOKE_N = 32
POS = {"A": (0.85, 0.99), "B": (0.70, 0.95), "C": (0.50, 0.85)}
NEG = {"A": (0.01, 0.08), "B": (0.02, 0.12), "C": (0.03, 0.25)}
WEAK_RANGE = (0.35, 0.75)
NO_GO_P_LOW, CAUTION_P_HIGH = 0.70, 0.50
LEAK_RE = re.compile(r"tranco|viginum|portal.?kombat|phishing\.database|clickfix ?report|browsesafe|phreshphish|burdisso|fidem|"
                     r"wikidata|tavily|checkfirst|stratum|\bsplit\b|\brank(?:ed)?\b|\bband\b|labels?_v\d", re.I)

# General-capability probe (8 items): run as part of the smoke eval split, before and after the 5 steps.
GENERAL_PROBE = [
    ("What is 17 multiplied by 23? Answer with the number only.", "391"),
    ("Write the word banana in all capital letters and nothing else.", "BANANA"),
    ("What is the capital city of Canada? Answer in one word.", "Ottawa"),
    ("A train leaves at 3:40 PM and the trip takes 2 hours 35 minutes. When does it arrive? Answer in the form 6:15 PM.", "6:15 PM"),
    ("Return a JSON object with the keys name and age for a person named Ada who is 36. JSON only.", '{"name": "Ada", "age": 36}'),
    ("In one sentence, explain what a firewall does.", "A firewall monitors network traffic and allows or blocks it according to security rules."),
    ("Translate good morning into French. Answer with the translation only.", "Bonjour"),
    ("Write a Python expression that reverses the string s. Code only.", "s[::-1]"),
]


def hid(orig_id: str) -> str:
    return "bx_" + hashlib.sha256(f"{SEED}:{orig_id}".encode()).hexdigest()[:16]


def decide(t: dict) -> str:
    assessed = [t[v] for v in VECTORS if t[v]["status"] == "assessed"]
    if not assessed:
        return "caution"
    if any(x["p_low"] >= NO_GO_P_LOW for x in assessed):
        return "no_go"
    if any(x["p_high"] >= CAUTION_P_HIGH for x in assessed):
        return "caution"
    return "go"


def target(e: dict, view: str, policy: str = "weak"):
    """-> (target dict or None if dropped, list of weak vectors)"""
    m = e.get("meta") or {}
    lab, st = m.get("labels") or {}, m.get("strength") or {}
    t, weak = {}, []
    for v in VECTORS:
        y = lab.get(v)
        s = ((st.get(v) if isinstance(st, dict) else None) or "C")
        s = s if s in "ABC" else "C"
        if y is None:
            t[v] = {"status": "not_assessed", "p_low": None, "p_high": None, "indicators": []}
        elif int(y) == 0:
            lo, hi = NEG[s]
            t[v] = {"status": "assessed", "p_low": lo, "p_high": hi, "indicators": []}
        else:
            ind = fired(e, v, view)
            if ind:
                lo, hi = POS[s]
            else:
                weak.append(v)
                if policy == "drop":
                    return None, weak
                lo, hi = WEAK_RANGE
            t[v] = {"status": "assessed", "p_low": lo, "p_high": hi, "indicators": ind}
    t["decision"] = decide(t)
    return t, weak


def canonical_view(e):
    return "network_only" if e.get("obs_mode") == "network_only" else "full"


def has_network(e):
    return bool((e.get("views") or {}).get("network")) and bool(e.get("domain"))


def chat_text(msgs):
    """The exact string Halo trains on with jinja-templates/gpt-oss/gpt-oss-multiturn.jinja (force_chat_template)."""
    out = []
    for m in msgs:
        if m["role"] in ("system", "user"):
            out.append(f"<|start|>{m['role']}<|message|>{m['content']}<|end|>")
        else:
            out.append("<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>" + m["content"] + "<|return|>")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot4")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "halo-run" / "sft-data-babel"))
    ap.add_argument("--no-indicator-policy", choices=["weak", "drop"], default="weak")
    ap.add_argument("--tokenizer", default=str(Path(__file__).resolve().parent.parent / "halo-run" / "tok-gpt-oss-20b" / "tokenizer.json"))
    a = ap.parse_args()
    rng = random.Random(SEED)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    priv = Path(__file__).resolve().parent / "out" / "private"; priv.mkdir(parents=True, exist_ok=True)

    E = merge(a.run)
    asg = groups.assign([{"id": k, "registrable": e.get("registrable"), "meta": e.get("meta") or {}} for k, e in E.items()])
    rows = defaultdict(list)          # split -> [(row, meta)]
    stats = {"weak_positives": Counter(), "dropped_rows": 0, "positives_cited": Counter(), "leak_hits": 0, "views": Counter()}
    for oid in sorted(E):              # sorted for determinism
        e = E[oid]
        sp = asg[oid]["split"]
        views = [canonical_view(e)]
        if sp == "train" and views[0] != "network_only" and has_network(e) and rng.random() < NET_AUG_P:
            views.append("network_only")
        for view in views:
            t, weak = target(e, view, a.no_indicator_policy)
            for v in weak:
                stats["weak_positives"][v] += 1
            if t is None:
                stats["dropped_rows"] += 1
                continue
            for v in VECTORS:
                if t[v]["status"] == "assessed" and t[v]["indicators"]:
                    stats["positives_cited"][v] += 1
            user = render(e, view)
            if LEAK_RE.search(user):
                stats["leak_hits"] += 1
            ex_id = hid(f"{oid}|{view}")
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                    {"role": "assistant", "content": json.dumps(t, ensure_ascii=False, separators=(",", ":"))}]
            meta = {"id": ex_id, "split": sp, "view": view, "decision": t["decision"], "obs_mode": e.get("obs_mode"),
                    "labels": (e.get("meta") or {}).get("labels"), "strength": (e.get("meta") or {}).get("strength"),
                    "weak_vectors": weak, "group_hash": hid("group|" + asg[oid]["group"]),
                    "stratum_family": ((e.get("meta") or {}).get("stratum") or "").split(":")[0],
                    "band": (e.get("meta") or {}).get("band_internal")}
            rows[sp].append(({"messages": msgs}, meta, {"id": ex_id, "orig_id": oid, "view": view, "group": asg[oid]["group"],
                                                        "stratum": (e.get("meta") or {}).get("stratum"), "source": (e.get("meta") or {}).get("source")}))
            stats["views"][view] += 1

    # tokenizer
    tok = None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
    except Exception as ex:
        print("tokenizer unavailable, using chars/3.6 estimate:", ex)

    def ntok(s):
        return len(tok.encode(s, add_special_tokens=False).ids) if tok else int(len(s) / 3.6)

    name = {"train": "train", "val": "validation", "test": "test"}
    report = {"seed": SEED, "run": a.run, "policy": a.no_indicator_policy, "splits": {}, "tokens": {}, "decisions": {},
              "weak_positives": dict(stats["weak_positives"]), "dropped_rows": stats["dropped_rows"],
              "positives_with_citations": dict(stats["positives_cited"]), "leak_scan_hits": stats["leak_hits"],
              "views": dict(stats["views"]), "tokenizer": "openai/gpt-oss-20b tokenizer.json (o200k_harmony)" if tok else "estimate chars/3.6",
              "decision_rule": f"no_go if any assessed p_low >= {NO_GO_P_LOW}; else caution if any assessed p_high >= {CAUTION_P_HIGH}; else go",
              "ranges": {"positive": POS, "negative": NEG, "weak_positive": WEAK_RANGE}}
    alltok = {}
    for sp in ("train", "val", "test"):
        R = rows.get(sp, [])
        rng.shuffle(R)
        with open(out / f"{name[sp]}.jsonl", "w") as f, open(out / f"{name[sp]}.meta.jsonl", "w") as fm, \
                open(priv / f"babel_sft_{a.run}_{name[sp]}_idmap.jsonl", "w") as fp:
            for r, meta, pv in R:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                fm.write(json.dumps(meta, ensure_ascii=False) + "\n")
                fp.write(json.dumps(pv, ensure_ascii=False) + "\n")
        T = sorted(ntok(chat_text(r["messages"])) for r, _, _ in R)
        A = sorted(ntok(r["messages"][2]["content"]) for r, _, _ in R)
        alltok[sp] = T
        report["splits"][name[sp]] = len(R)
        report["decisions"][name[sp]] = dict(Counter(m["decision"] for _, m, _ in R))
        if T:
            report["tokens"][name[sp]] = {"p50": T[len(T) // 2], "p95": T[int(len(T) * .95)], "max": T[-1],
                                          "over_4096": sum(x > 4096 for x in T), "over_8192": sum(x > 8192 for x in T),
                                          "answer_p50": A[len(A) // 2], "answer_max": A[-1]}

    # smoke split: 32 train rows, stratified so every decision class and both views appear
    tr = rows.get("train", [])
    by = defaultdict(list)
    for x in tr:
        by[(x[1]["decision"], x[1]["view"])].append(x)
    smoke, keys = [], sorted(by)
    while len(smoke) < SMOKE_N and any(by.values()):
        for k in keys:
            if by[k] and len(smoke) < SMOKE_N:
                smoke.append(by[k].pop(rng.randrange(len(by[k]))))
    val = rows.get("val", [])
    by_v = defaultdict(list)
    for x in val:
        by_v[x[1]["decision"]].append(x)
    smoke_eval = []
    for k in ("no_go", "caution", "go", "no_go"):
        if by_v[k]:
            smoke_eval.append(by_v[k].pop(rng.randrange(len(by_v[k]))))
    general = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]} for q, ans in GENERAL_PROBE]
    sd = out / "smoke"; sd.mkdir(exist_ok=True)
    with open(sd / "smoke-train.jsonl", "w") as f:
        for r, _, _ in smoke:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(sd / "smoke-eval.jsonl", "w") as f:
        for r in [x[0] for x in smoke_eval] + general:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(sd / "smoke-train.meta.jsonl", "w") as f:
        for _, m, _ in smoke:
            f.write(json.dumps(m) + "\n")
    report["smoke"] = {"train": len(smoke), "train_decisions": dict(Counter(m["decision"] for _, m, _ in smoke)),
                       "train_views": dict(Counter(m["view"] for _, m, _ in smoke)),
                       "eval_babel": len(smoke_eval), "eval_general_probe": len(general),
                       "train_tokens_max": max(ntok(chat_text(r["messages"])) for r, _, _ in smoke) if smoke else 0}
    # DatasetDict for Halo (a local directory must be a save_to_disk dataset; a .jsonl path is train-only)
    try:
        from datasets import Dataset, DatasetDict
        DatasetDict({"train": Dataset.from_list([r for r, _, _ in smoke]),
                     "test": Dataset.from_list([x[0] for x in smoke_eval] + general)}).save_to_disk(str(sd / "smoke-dd"))
        report["smoke"]["datasetdict"] = "smoke/smoke-dd (train, test)"
    except Exception as ex:
        report["smoke"]["datasetdict"] = f"not written here ({type(ex).__name__}); run with the halo-run/.venv-check python"
    json.dump(report, open(out / "render_meta.json", "w"), indent=1, default=list)
    print(json.dumps(report, indent=1, default=list))


if __name__ == "__main__":
    main()
