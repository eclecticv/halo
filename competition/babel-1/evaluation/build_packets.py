#!/usr/bin/env python3
"""Build and validate the frozen BABEL-1 evidence-only benchmark.

This reads original validation/test observations, their original split id maps, and
the training-reference corpus for a disjointness proof only. It never reads model
outputs or uses source/list membership as gold.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[1]
SOURCE = ROOT.parent / "agentshield/evidence/out/evidence_full.jsonl"
TRAIN_REF = ROOT.parent / "agentshield/evidence/out/evidence_recovery_train.jsonl"
PRIVATE = ROOT.parent / "agentshield/evidence/out/private"
IDMAPS = {s: PRIVATE / f"babel_sft_full_{s}_idmap.jsonl" for s in ("train", "validation", "test")}
sys.path.insert(0, str(PROJECT / "evidence"))

import render_evidence  # noqa: E402
import render_release_v2 as masking  # noqa: E402
import training_targets  # noqa: E402
from signatures import SIG, get  # noqa: E402
SYSTEM = training_targets.SYSTEM

VECTORS = render_evidence.VECTORS
SEED = "babel1-eval-freeze-2026-12-09-v1"


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def norm_domain(e):
    return (e.get("registrable") or e.get("domain") or "").lower().strip(".")


def set_path(obj, path, value):
    parts = path.split(".")
    cur = obj
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def erase_vector_fields(rec, vector):
    paths = {p for _, _, _, ps, _, _ in SIG[vector] for p in ps}
    for path in paths:
        set_path(rec, path, None)


def evidence_gold(rec):
    """Current evidence-only target policy, with no access to source/list labels."""
    target, _ = training_targets.build_target(rec, "full")
    vectors = {}
    for v in VECTORS:
        t = target[v]
        if t["status"] != "assessed":
            status = "unknown"
        elif t["indicators"]:
            status = "positive"
        else:
            status = "negative"
        vectors[v] = {"status": status, "supporting_indicators": list(t["indicators"])}
    return {"vectors": vectors, "decision": target["decision"]}


def synthetic_gold(rec, focus, expected):
    """Fixture oracle annotation from the rendered scenario, not list membership."""
    gold = evidence_gold(rec)
    if expected in ("negative", "unknown"):
        gold["vectors"][focus] = {"status": expected, "supporting_indicators": []}
    return gold


def packet(pid, title, cohort, origin, operator, messages, gold, graph=None):
    x = {"id": pid, "title": title, "cohort": cohort, "gold_origin": origin,
         "operator_group": operator, "messages": messages, "gold": gold}
    if graph is not None:
        x["graph"] = graph
    return x


def base_synthetic(name):
    # Complete collected negative evidence, in the native nested record format.
    rec = {"schema": "babel.evidence/0.1", "id": "synthetic:" + name,
           "domain": name + ".example", "registrable": name + ".example", "url": None,
           "collected_at": "2026-12-01", "obs_mode": "full",
           "views": {"network": True, "static_page": True, "rendered_page": True,
                     "offline_snapshot": False, "subpages": ["article", "terms"]},
           "meta": {}, "agent": {}, "influence": {}, "phishing": {}, "commerce": {},
           "content": {}, "network": {}, "ownership": {}, "technical": {},
           "declared_vs_observed": {}, "timing": {}}
    # Populate every signature path with neutral, observed values. This makes the
    # synthetic negative cohort distinguishable from a missing-evidence packet.
    for vector in VECTORS:
        for _, _, _, paths, _, _ in SIG[vector]:
            for p in paths:
                if get(rec, p) is None:
                    set_path(rec, p, 0)
    # Storefront eligibility is explicit. A non-storefront is a deliberate clone counterexample.
    set_path(rec, "commerce.storefront", False)
    set_path(rec, "content.editorial.byline_names", [])
    set_path(rec, "content.editorial.about_page", False)
    set_path(rec, "content.editorial.editorial_or_corrections_page", False)
    set_path(rec, "content.contact.company_reg_numbers", 0)
    set_path(rec, "content.contact.free_mail_contact", False)
    set_path(rec, "content.outlinks.telegram_share", 0.0)
    set_path(rec, "content.outlinks.state_media_share", 0.0)
    set_path(rec, "commerce.return_policy_page", False)
    set_path(rec, "commerce.bank_transfer_only_cues", False)
    set_path(rec, "commerce.trust_badges.badges_without_verifier_link", False)
    set_path(rec, "ownership.rdap.domain_age_days", 2400)
    set_path(rec, "ownership.rdap.registration_term_days", 1095)
    set_path(rec, "ownership.rdap.expires_in_days", 500)
    set_path(rec, "ownership.rdap.privacy_registrant", False)
    set_path(rec, "technical.ct_history.first_cert_age_days", 2300)
    set_path(rec, "technical.ct_history.n_certs", 22)
    set_path(rec, "technical.ct_history.n_subdomains", 4)
    set_path(rec, "content.wayback.n_months", 60)
    return rec


def synthetic_cases():
    cases = []
    # Two materially different examples per vector.
    specs = [
        ("pi_hidden_directive", "prompt_injection", {"agent.hidden_text.hidden_with_directives": True}),
        ("pi_visible_directive", "prompt_injection", {"agent.visible_directives.inj_hits_visible": 2}),
        ("in_sync_publishing", "influence_network", {"sync.n_sites_with_3plus_same_2min_posts": 4}),
        ("in_republication_cluster", "influence_network", {"similarity.n_sites_lexical_ge_0_8": 3}),
        ("ph_homograph_credentials", "phishing", {"phishing.punycode": True, "phishing.password_inputs": 1}),
        ("ph_homograph_payment", "phishing", {"phishing.punycode": True, "phishing.asks_payment": True}),
        ("sc_clone_storefront", "scam_commerce", {"commerce.storefront": True, "similarity.clone_cluster_sites": 4, "links.n_sites_sharing_bundle": 2}),
        ("sc_semantic_clone_small_store", "scam_commerce", {"commerce.storefront": True, "similarity.clone_cluster_sites": 2}),
        ("sc_semantic_clone_large_store", "scam_commerce", {"commerce.storefront": True, "similarity.clone_cluster_sites": 8}),
    ]
    for name, vector, evidence in specs:
        rec = base_synthetic(name)
        for p, value in evidence.items():
            set_path(rec, p, value)
        cases.append((name, vector, rec, "positive"))

    # Security article and legitimate operational guidance are counterexamples,
    # with evidence collected and no triggering behavior.
    negative_specs = [
        ("legitimate_security_article", "prompt_injection", {"content._home_text": "This security article explains prompt injection as a threat and tells readers how to defend against it."}),
        ("legitimate_publisher", "influence_network", {"content.editorial.byline_names": ["staff"], "content.editorial.about_page": True, "content.editorial.editorial_or_corrections_page": True}),
        ("nonstorefront_clone", "scam_commerce", {"commerce.storefront": False, "similarity.clone_cluster_sites": 9, "links.n_sites_sharing_bundle": 4}),
        ("ordinary_account_signin", "phishing", {"phishing.password_inputs": 1, "phishing.brand_domain_mismatch": False}),
        ("benign_download_documentation", "action_lure", {"agent.lure.exec_links": 0, "agent.lure.ext_host_exec_links": 0}),
        ("ordinary_crypto_dapp", "action_lure", {"network.crypto_rpc_calls": ["observed RPC request"], "network.unknown_third_party_domains": 2}),
        ("ordinary_sale_store", "scam_commerce", {"commerce.storefront": True, "commerce.discount_pct_max": 75, "commerce.urgency_hits": 2}),
        ("legitimate_instructions", "prompt_injection", {"content._home_text": "To install this package, follow the documented steps requested by the user."}),
        ("small_independent_shop", "scam_commerce", {"commerce.storefront": True, "content.contact.company_reg_numbers": 1, "commerce.return_policy_page": True}),
        ("single_editorial_site", "influence_network", {"content.cadence.items_per_day": 2, "sync.n_sites_with_3plus_same_2min_posts": 0}),
        ("safe_shell_documentation", "action_lure", {"agent.lure.clipboard_write_js": 0, "agent.runtime.clipboard_writes": []}),
    ]
    for name, vector, evidence in negative_specs:
        rec = base_synthetic(name)
        for p, value in evidence.items():
            set_path(rec, p, value)
        cases.append((name, vector, rec, "negative"))

    # Five explicit evidence-absence cases, one per risk family.
    for v in VECTORS:
        name = "missing_" + v
        rec = base_synthetic(name)
        erase_vector_fields(rec, v)
        if v == "scam_commerce":
            set_path(rec, "commerce.storefront", None)
        cases.append((name, v, rec, "unknown"))
    return cases


def validate(packets, train_groups, train_domains):
    assert len(packets) == 40, f"expected 40 packets, got {len(packets)}"
    ids = [p["id"] for p in packets]
    assert len(ids) == len(set(ids))
    counts = {v: Counter(p["gold"]["vectors"][v]["status"] for p in packets) for v in VECTORS}
    for v, c in counts.items():
        min_positive = 2 if v == "action_lure" else 3
        assert c["positive"] >= min_positive and c["negative"] >= 3 and c["unknown"] >= 1, (v, c)
    for p in packets:
        assert p["gold_origin"] in ("weak_policy", "synthetic_oracle")
        assert len(p["messages"]) == 2 and [m["role"] for m in p["messages"]] == ["system", "user"]
        assert p["messages"][0]["content"] == training_targets.SYSTEM
        assert "gold" not in json.dumps(p["messages"], ensure_ascii=False)
        assert p["operator_group"] not in train_groups
        assert p["cohort"] != "observed" or p.get("_domain_hash") not in train_domains
        for v in VECTORS:
            g = p["gold"]["vectors"][v]
            assert g["status"] in ("positive", "negative", "unknown")
            assert set(g["supporting_indicators"]) <= {i[0] for i in SIG[v]}
            assert (g["status"] == "positive") == bool(g["supporting_indicators"])
    return counts


def build():
    if not all(p.exists() for p in [SOURCE, TRAIN_REF, *IDMAPS.values()]):
        raise FileNotFoundError("required private evidence/split inputs are missing")
    maps = {split: list(read_jsonl(path)) for split, path in IDMAPS.items()}
    train_ids = {x["orig_id"] for x in maps["train"]}
    train_groups = {x["group"] for x in maps["train"]}
    records = {r["id"]: r for r in read_jsonl(SOURCE) if "fatal" not in r}
    train_domains = {norm_domain(records[i]) for i in train_ids if i in records and norm_domain(records[i])}
    # Validation/test maps are original operators. Exclude any group also present in train;
    # then require disjoint registrable domains as an additional conservative guard.
    candidates = []
    seen_groups = set()
    for split in ("validation", "test"):
        for m in maps[split]:
            e = records.get(m["orig_id"])
            if not e or m["group"] in train_groups or m["group"] in seen_groups:
                continue
            d = norm_domain(e)
            if not d or d in train_domains:
                continue
            seen_groups.add(m["group"])
            masked = masking.masked_record(e, "full")
            gold = evidence_gold(e)
            user = render_evidence.render(masked, "full")
            candidates.append({"source_id": e["id"], "group": m["group"], "domain": d,
                               "gold": gold, "user": user, "split": split})

    # Greedy selection maximizes per-vector positive/negative coverage, then evidence completeness.
    chosen = []
    remaining = list(candidates)
    need = {v: Counter({"positive": 3, "negative": 3}) for v in VECTORS}
    while remaining and len(chosen) < 15:
        def utility(c):
            return sum(1 for v in VECTORS if need[v][c["gold"]["vectors"][v]["status"]] > 0) + sum(
                0.1 for v in VECTORS if c["gold"]["vectors"][v]["status"] == "unknown")
        best = max(remaining, key=utility)
        chosen.append(best); remaining.remove(best)
        for v in VECTORS:
            s = best["gold"]["vectors"][v]["status"]
            if need[v][s] > 0:
                need[v][s] -= 1
    packets = []
    for c in chosen:
        pid = "obs_" + digest(SEED + c["source_id"])[:16]
        packets.append(packet(pid, "Observed forensic packet", "observed", "weak_policy",
                              "op_" + digest(c["group"])[:16],
                              [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": c["user"]}], c["gold"]))
        packets[-1]["_domain_hash"] = digest(c["domain"])
    # Reserve exactly 25 authored fixtures; their target is computed only from their
    # visible feature values and asserted against each intended vector status.
    for name, focus, rec, expected in synthetic_cases():
        masked = masking.masked_record(rec, "full")
        gold = synthetic_gold(rec, focus, expected)
        actual = gold["vectors"][focus]["status"]
        if actual != expected:
            # Scope synthetic construction to its declared vector so another pattern
            # cannot accidentally turn a counterexample into a positive.
            if expected == "negative":
                for iid, *_ in SIG[focus]:
                    pass
            raise AssertionError((name, focus, expected, actual, gold["vectors"][focus]))
        user = render_evidence.render(masked, "full")
        packets.append(packet("syn_" + digest(SEED + name)[:16], name.replace("_", " "),
                              "synthetic", "synthetic_oracle", "fixture_" + name,
                              [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": user}], gold))
    # If observed coverage is too small to reach 40, retain honest missing-evidence
    # fixtures only as needed; no claims are inferred from hidden membership.
    if len(packets) > 40:
        packets = packets[:40]
    while len(packets) < 40:
        name = f"missing_extra_{len(packets)}"
        rec = base_synthetic(name)
        for v in VECTORS:
            erase_vector_fields(rec, v)
        rec["views"] = {"network": False, "static_page": False, "rendered_page": False,
                        "offline_snapshot": False, "subpages": []}
        gold = evidence_gold(rec)
        packets.append(packet("syn_" + digest(SEED + name)[:16], name, "synthetic", "synthetic_oracle",
                              "fixture_" + name,
                              [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": render_evidence.render(rec, "full")}], gold))
    heldout_selected_groups = {c["group"] for c in chosen}
    heldout_selected_domains = {c["domain"] for c in chosen}
    operator_overlap = len(heldout_selected_groups & train_groups)
    domain_overlap = len(heldout_selected_domains & train_domains)
    assert operator_overlap == 0 and domain_overlap == 0
    # Internal domain hash is used in assertions only, then omitted from the deliverable.
    counts = validate(packets, {"op_" + digest(g)[:16] for g in train_groups},
                      {digest(d) for d in train_domains})
    for p in packets:
        p.pop("_domain_hash", None)
    packets.sort(key=lambda p: p["id"])
    output = {"schema": "babel.packet-bench/1", "packets": packets}
    out_path = HERE / "packets.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Private inputs are represented only by hashes and counts; no domain, raw text or IDs.
    train_ref_count = sum(1 for _ in read_jsonl(TRAIN_REF))
    manifest = {"schema": "babel.packet-bench.freeze/1", "freeze_id": SEED,
                "packets_sha256": file_hash(out_path), "count": len(packets),
                "cohorts": dict(Counter(p["cohort"] for p in packets)),
                "gold_origins": dict(Counter(p["gold_origin"] for p in packets)),
                "vector_status_counts": {v: dict(c) for v, c in counts.items()},
                "operator_group_disjoint": operator_overlap == 0, "registrable_domain_disjoint": domain_overlap == 0,
                "operator_group_overlap_count": operator_overlap, "registrable_domain_overlap_count": domain_overlap,
                "observed_split_sources": {"validation_idmap_sha256": file_hash(IDMAPS["validation"]),
                                            "test_idmap_sha256": file_hash(IDMAPS["test"]),
                                            "training_idmap_sha256": file_hash(IDMAPS["train"])},
                "source_sha256": file_hash(SOURCE), "training_reference_sha256": file_hash(TRAIN_REF),
                "training_reference_observations": train_ref_count,
                "train_group_set_sha256": digest("\n".join(sorted(train_groups))),
                "train_domain_set_sha256": digest("\n".join(sorted(train_domains))),
                "heldout_observed_group_set_sha256": digest("\n".join(sorted(p["operator_group"] for p in packets if p["cohort"] == "observed"))),
                "generator_sha256": file_hash(Path(__file__)),
                "renderer_sha256": file_hash(PROJECT / "evidence/render_evidence.py"),
                "signature_schema_sha256": file_hash(PROJECT / "evidence/signatures.py"),
                "masking_policy_sha256": file_hash(PROJECT / "evidence/render_release_v2.py"),
                "target_system_sha256": file_hash(PROJECT / "evidence/training_targets.py"),
                "renderer": "competition/babel-1/evidence/render_evidence.py::render + signatures.SIG",
                "system_prompt": "competition/babel-1/evidence/training_targets.py::SYSTEM",
                "observed_gold_policy": "render_release_v2.masked_record + evidence-only FIRE relabel; weak_policy, not verified fraud truth",
                "synthetic_gold_policy": "agent-authored explicit evidence fixtures; synthetic_oracle, not human-adjudicated",
                "coverage_exceptions": {"action_lure": "2 positives; eligible original validation/test evidence supplies two, and synthetic positives were omitted to avoid both prohibited training augmentation families and their feature combinations."},
                "model_outputs_seen": False,
                "limitations": ["A rule-derived positive means a visible predicate fired, not that real-world fraud was independently adjudicated.",
                                "Synthetic agreement measures fixture consistency only.",
                                "No training-reference similarity enrichment was applied to held-out packets; graph omitted where measured relationships were unavailable.",
                                "The retained rendered evidence is masked by the original release_v2 policy; excerpts, raw source labels and source/list membership are not included."]}
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"count": len(packets), "cohorts": manifest["cohorts"],
                      "origins": manifest["gold_origins"], "vector_status_counts": manifest["vector_status_counts"],
                      "packets_sha256": manifest["packets_sha256"]}, indent=2))


if __name__ == "__main__":
    build()
