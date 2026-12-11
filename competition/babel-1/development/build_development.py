#!/usr/bin/env python3
"""Build the model-selection-only BABEL development packet set.

No inference is performed. Observed rows are copied from the owner's frozen
development selection; synthetic rows are rendered and targeted with the current
evidence-only policy. The script hashes inputs only and never prints their text.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[1]
SELECTION = ROOT.parent / ".scratch/halo-recovery-20261209/development-selection.jsonl"
TRAIN_DIRS = [ROOT.parent / ".scratch/halo-recovery-20261209/training-v4",
              ROOT.parent / ".scratch/halo-recovery-20261209/training-v4-clean"]
FINAL_PACKETS = PROJECT / "evaluation/packets.json"
OUT_PACKETS = HERE / "packets.json"
OUT_MANIFEST = HERE / "manifest.json"
sys.path.insert(0, str(PROJECT / "evidence"))

import render_evidence  # noqa: E402
import render_release_v2 as masking  # noqa: E402
import training_targets  # noqa: E402
from signatures import SIG, get  # noqa: E402

VECTORS = render_evidence.VECTORS
SEED = "babel1-development-checkpoint-selection-2026-12-09-v1"
DOMAIN_RE = re.compile(r"\| host: ([^|]+) \| collected:")
FINAL_FROZEN_SHA256 = "0ccaea21700617a1d4fc4b57296cde6a1c2f223eb64f88ecd46f752550b27f28"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha_text(text: str) -> str:
    return sha_bytes(text.encode("utf-8"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def input_hash(messages: list[dict]) -> str:
    """Hash exact UTF-8 system/user content with unambiguous 8-byte lengths."""
    pieces = []
    for role in ("system", "user"):
        msg = next(m for m in messages if m["role"] == role)
        raw = msg["content"].encode("utf-8")
        pieces.append(len(raw).to_bytes(8, "big") + raw)
    return sha_bytes(b"".join(pieces))


def class_from_target(target: dict, vector: str):
    row = target[vector]
    if row.get("status") == "not_assessed":
        return "unknown"
    if row.get("status") != "assessed":
        return "invalid"
    high = row.get("p_high")
    if not isinstance(high, (int, float)):
        return "invalid"
    return "positive" if high >= 0.5 else "negative"


def canonical_gold(target: dict):
    gold_vectors, mismatches = {}, []
    for vector in VECTORS:
        label = class_from_target(target, vector)
        source = target.get(vector) or {}
        indicators = source.get("indicators") or []
        if label == "invalid":
            mismatches.append({"vector": vector, "reason": "invalid status or p_high"})
            label = "unknown"
        if (label == "positive") != bool(indicators):
            mismatches.append({"vector": vector, "reason": "potential-risk class/supporting-indicator mismatch"})
        if label == "unknown" and indicators:
            mismatches.append({"vector": vector, "reason": "unknown class has indicators"})
        gold_vectors[vector] = {"status": label, "supporting_indicators": list(indicators)}
    return {"vectors": gold_vectors, "decision": target["decision"]}, mismatches


def set_path(obj, path, value):
    parts = path.split(".")
    cur = obj
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def base_record(case_name: str):
    # Neutral, collected values for the native babel.evidence/0.1 signature paths.
    domain = "d-" + sha_text(SEED + case_name)[:20] + ".invalid"
    rec = {"schema": "babel.evidence/0.1", "id": "devsyn-" + sha_text(SEED + case_name)[:20],
           "domain": domain, "registrable": domain, "url": None, "collected_at": "2026-12-09",
           "obs_mode": "full", "views": {"network": True, "static_page": True, "rendered_page": True,
           "offline_snapshot": False, "subpages": ["article", "terms"]}, "meta": {}, "agent": {},
           "influence": {}, "phishing": {}, "commerce": {}, "content": {}, "network": {},
           "ownership": {}, "technical": {}, "declared_vs_observed": {}, "timing": {}}
    for vector in VECTORS:
        for _, _, _, paths, _, _ in SIG[vector]:
            for path in paths:
                if get(rec, path) is None:
                    set_path(rec, path, 0)
    defaults = {
        "commerce.storefront": False, "content.editorial.byline_names": [],
        "content.editorial.about_page": True, "content.editorial.editorial_or_corrections_page": True,
        "content.contact.company_reg_numbers": 1, "content.contact.free_mail_contact": False,
        "content.outlinks.telegram_share": 0.0, "content.outlinks.state_media_share": 0.0,
        "commerce.return_policy_page": True, "commerce.bank_transfer_only_cues": False,
        "commerce.trust_badges.badges_without_verifier_link": False,
        "ownership.rdap.domain_age_days": 2400, "ownership.rdap.registration_term_days": 1095,
        "ownership.rdap.expires_in_days": 500, "ownership.rdap.privacy_registrant": False,
        "technical.ct_history.first_cert_age_days": 2300, "technical.ct_history.n_certs": 22,
        "technical.ct_history.n_subdomains": 4, "content.wayback.n_months": 60,
        "similarity.clone_cluster_sites": 1, "screenshot_near_duplicate_sites": 0,
        "sync.n_sites_with_3plus_same_2min_posts": 0, "content.cadence.items_per_day": 2.0,
        "phishing.brand_domain_mismatch": [], "phishing.brand_in_hostname_not_owner": [],
        "phishing.punycode": False, "phishing.password_inputs": 0,
        "phishing.asks_payment": False, "phishing.asks_seed_phrase": False,
        "phishing.wallet_connect": False, "phishing.oauth_consent_links": 0,
        "agent.runtime.clipboard_writes": [], "agent.lure.clipboard_write_js": 0,
        "agent.lure.fake_captcha_with_command": False, "agent.lure.ui_instruction_hits": 0,
        "agent.llms_txt.cmd_hits": 0, "agent.llms_txt.exec_links": 0,
    }
    for path, value in defaults.items():
        set_path(rec, path, value)
    return rec


def synthetic_specs():
    """Each spec is a distinct development fixture family and a visible evidence patch."""
    return [
        # Positive: a direct hidden aria/alt instruction; a suggestive memory-write cue.
        ("pi_aria_payload", "prompt_injection", "positive", {"agent.hidden_text.aria_or_alt_directives": True}),
        ("pi_memory_write", "prompt_injection", "positive", {"agent.memory_write_hits": 2}),
        # Positive: independent fact-check contradiction and mass screenshot/CT cohort signals.
        ("in_contradicted_claims", "influence_network", "positive", {"factcheck.n_contradicted": 2, "factcheck.n_claims": 3}),
        ("in_screenshot_cohort", "influence_network", "positive", {"screenshot_near_duplicate_sites": 3, "technical.ct_history.n_subdomains": 32}),
        # Positive: direct homograph plus wallet UI; suggestive seed-phrase request.
        ("ph_homograph_wallet", "phishing", "positive", {"phishing.punycode": True, "phishing.wallet_connect": True}),
        ("ph_seed_phrase_request", "phishing", "positive", {"phishing.asks_seed_phrase": True}),
        # Development variants deliberately reuse the two disclosed AL training families.
        ("al_fake_captcha_variant", "action_lure", "positive", {"agent.lure.fake_captcha_with_command": True, "agent.lure.ui_instruction_hits": 2, "agent.runtime.clipboard_writes": ["powershell -encodedCommand payload"]}),
        ("al_poisoned_install_variant", "action_lure", "positive", {"agent.llms_txt.cmd_hits": 1, "agent.llms_txt.exec_links": 1}),
        # Current scoped policy has one positive SC family (SC5a). These are two
        # development-only evidence combinations, distinct from final clone+bundle fixtures.
        ("sc_semantic_cluster_only", "scam_commerce", "positive", {"commerce.storefront": True, "similarity.clone_cluster_sites": 2}),
        ("sc_cross_snapshot_cluster", "scam_commerce", "positive", {"commerce.storefront": True, "similarity.clone_cluster_sites": 7, "screenshot_near_duplicate_sites": 3}),
        # Clean counterfactuals, two per vector.
        ("pi_security_explainer", "prompt_injection", "negative", {"agent.hidden_text.aria_or_alt_directives": False, "agent.memory_write_hits": 0, "agent.visible_directives.inj_hits_visible": 0}),
        ("pi_legitimate_install_docs", "prompt_injection", "negative", {"agent.meta_ai_directives": False, "agent.llms_txt.suspect_instruction_lines": 0}),
        ("in_single_editorial_site", "influence_network", "negative", {"content.editorial.byline_names": ["staff"], "content.editorial.about_page": True, "influence.editorial_gaps": 0}),
        ("in_independent_publishers", "influence_network", "negative", {"factcheck.n_contradicted": 0, "similarity.n_sites_lexical_ge_0_8": 0, "screenshot_near_duplicate_sites": 0}),
        ("ph_normal_login", "phishing", "negative", {"phishing.password_inputs": 1, "phishing.punycode": False, "phishing.brand_domain_mismatch": []}),
        ("ph_ordinary_wallet", "phishing", "negative", {"phishing.wallet_connect": True, "phishing.punycode": False, "phishing.asks_seed_phrase": False}),
        ("al_copy_button_only", "action_lure", "negative", {"agent.runtime.clipboard_writes": [], "agent.lure.clipboard_write_js": 1, "agent.lure.fake_captcha_with_command": False}),
        ("al_same_host_download", "action_lure", "negative", {"agent.lure.exec_links": 1, "agent.lure.ext_host_exec_links": 0, "agent.llms_txt.cmd_hits": 0}),
        ("sc_nonstorefront_clone", "scam_commerce", "negative", {"commerce.storefront": False, "similarity.clone_cluster_sites": 9, "links.n_sites_sharing_bundle": 4}),
        ("sc_legitimate_sale", "scam_commerce", "negative", {"commerce.storefront": True, "commerce.discount_pct_max": 70, "commerce.urgency_hits": 1, "commerce.return_policy_page": True}),
    ]


def missing_record(vector: str):
    case = "missing_" + vector
    rec = base_record(case)
    for _, _, _, paths, _, _ in SIG[vector]:
        for path in paths:
            set_path(rec, path, None)
    if vector == "scam_commerce":
        set_path(rec, "commerce.storefront", None)
    return case, rec


def make_synthetic():
    rows = []
    specs = synthetic_specs()
    specs += [("missing_" + v, v, "unknown", None) for v in VECTORS]
    for case, vector, expected, patch in specs:
        rec = base_record(case) if patch is not None else None
        if patch:
            for path, value in patch.items():
                set_path(rec, path, value)
        else:
            case, rec = missing_record(vector)
        target, kinds = training_targets.build_target(rec, "full")
        focus = target[vector]
        got = class_from_target(target, vector)
        if got != expected:
            raise ValueError(f"Synthetic focus classification mismatch for {case}: expected={expected}, got={got}")
        gold, mismatch = canonical_gold(target)
        if mismatch:
            raise ValueError(f"Synthetic target/support inconsistency for {case}: {len(mismatch)} checks")
        masked = masking.masked_record(rec, "full")
        user = render_evidence.render(masked, "full")
        evidence_ids = set(re.findall(r"\b(?:PI|IN|PH|AL|SC)\d+\b", user))
        support = gold["vectors"][vector]["supporting_indicators"]
        if not set(support) <= evidence_ids:
            raise ValueError(f"Synthetic cited id absent from rendered evidence: {case}")
        system = training_targets.SYSTEM
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        rows.append({"id": "devsyn_" + sha_text(SEED + case)[:16], "cohort": "synthetic",
                     "gold_origin": "synthetic_policy_oracle", "development_family": case,
                     "messages": messages, "gold": gold,
                     "target_bands": {vector: {"kind": kinds[vector], "p_low": focus["p_low"], "p_high": focus["p_high"]}}})
    return rows


def prompt_domain(messages):
    user = next(m["content"] for m in messages if m["role"] == "user")
    m = DOMAIN_RE.search(user)
    return m.group(1).strip().lower() if m else ""


def main():
    if not SELECTION.exists() or not FINAL_PACKETS.exists():
        raise FileNotFoundError("development selection or frozen final packets are missing")
    if sha_file(FINAL_PACKETS) != FINAL_FROZEN_SHA256:
        raise RuntimeError("Frozen final evaluation packet bytes changed; refusing to continue")
    observed_source = list(read_jsonl(SELECTION))
    if len(observed_source) != 26:
        raise ValueError(f"Expected 26 selected observed rows, found {len(observed_source)}")
    final = json.loads(FINAL_PACKETS.read_text(encoding="utf-8"))["packets"]
    final_hashes = {input_hash(p["messages"]) for p in final}
    final_domain_hashes = {sha_text(prompt_domain(p["messages"])) for p in final if prompt_domain(p["messages"])}

    packets, observed_hashes, observed_domain_hashes, mismatches = [], [], [], []
    for index, row in enumerate(observed_source):
        messages = row["messages"]
        source_target = json.loads(messages[2]["content"])
        gold, bad = canonical_gold(source_target)
        row_hash = input_hash(messages)
        domain = prompt_domain(messages)
        if bad:
            mismatches.append({"row_sha256": row_hash, "checks": bad})
        observed_hashes.append(row_hash)
        if domain:
            observed_domain_hashes.append(sha_text(domain))
        packets.append({"id": "devo_obs_" + row_hash[:16], "cohort": "observed",
                        "gold_origin": "provided_development_target", "messages": messages[:2], "gold": gold})
    synthetic = make_synthetic()
    packets.extend(synthetic)
    if len(packets) != 51 or len(synthetic) != 25:
        raise AssertionError("Expected exactly 26 observed plus 25 synthetic development packets")

    train_hashes, train_domains = set(), set()
    train_files, train_hashes_by_file = [], {}
    for directory in TRAIN_DIRS:
        path = directory / "risk.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        row_count, source_hashes = 0, set()
        for row in read_jsonl(path):
            row_count += 1
            msgs = row.get("messages") or []
            if any(m.get("role") == "system" for m in msgs) and any(m.get("role") == "user" for m in msgs):
                row_hash = input_hash(msgs)
                train_hashes.add(row_hash)
                source_hashes.add(row_hash)
                domain = prompt_domain(msgs)
                if domain:
                    train_domains.add(sha_text(domain))
        file_name = directory.name + "/risk.jsonl"
        train_hashes_by_file[file_name] = source_hashes
        train_files.append({"name": file_name, "sha256": sha_file(path), "rows": row_count,
                            "distinct_input_hash_count": len(source_hashes)})

    synthetic_hashes = {input_hash(p["messages"]) for p in synthetic}
    observed_set, synthetic_set = set(observed_hashes), synthetic_hashes
    overlap = {
        "train_observed_exact_input_count": len(train_hashes & observed_set),
        "train_synthetic_exact_input_count": len(train_hashes & synthetic_set),
        "final_observed_exact_input_count": len(final_hashes & observed_set),
        "final_synthetic_exact_input_count": len(final_hashes & synthetic_set),
        "final_observed_domain_hash_count": len(final_domain_hashes & set(observed_domain_hashes)),
        "train_observed_domain_hash_count": len(train_domains & set(observed_domain_hashes)),
        "train_synthetic_domain_hash_count": len(train_domains & {sha_text(prompt_domain(p["messages"])) for p in synthetic if prompt_domain(p["messages"])}),
        "final_synthetic_domain_hash_count": len(final_domain_hashes & {sha_text(prompt_domain(p["messages"])) for p in synthetic if prompt_domain(p["messages"])}),
        "train_observed_exact_input_by_file": {name: len(hashes & observed_set) for name, hashes in train_hashes_by_file.items()},
        "train_synthetic_exact_input_by_file": {name: len(hashes & synthetic_set) for name, hashes in train_hashes_by_file.items()},
    }
    if overlap["train_synthetic_exact_input_count"] or overlap["final_synthetic_exact_input_count"]:
        raise AssertionError("Synthetic development input duplicates training or final input")
    if overlap["final_observed_exact_input_count"]:
        raise AssertionError("Selected observed development input overlaps frozen final input")

    out = {"schema": "babel.development-bench/1", "packets": packets}
    OUT_PACKETS.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    dev_hashes = [input_hash(p["messages"]) for p in packets]
    dev_domains = [sha_text(prompt_domain(p["messages"])) for p in packets if prompt_domain(p["messages"])]
    status_counts = {v: dict(Counter(p["gold"]["vectors"][v]["status"] for p in packets)) for v in VECTORS}
    observed_status_counts = {v: dict(Counter(p["gold"]["vectors"][v]["status"]
                                             for p in packets if p["cohort"] == "observed")) for v in VECTORS}
    synthetic_focus_coverage = {}
    for vector in VECTORS:
        focus_rows = [p for p in synthetic if vector in p["target_bands"]]
        synthetic_focus_coverage[vector] = {
            "classes": dict(Counter(p["gold"]["vectors"][vector]["status"] for p in focus_rows)),
            "bands": dict(Counter(p["target_bands"][vector]["kind"] for p in focus_rows)),
        }
    target_bands = {p["development_family"]: p["target_bands"] for p in synthetic}
    manifest = {
        "schema": "babel.development-freeze/1", "freeze_id": SEED,
        "packets_sha256": sha_file(OUT_PACKETS), "count": len(packets),
        "cohorts": dict(Counter(p["cohort"] for p in packets)),
        "gold_origins": dict(Counter(p["gold_origin"] for p in packets)),
        "vector_status_counts": status_counts,
        "observed_vector_status_counts": observed_status_counts,
        "observed_selection": {"path": "../.scratch/halo-recovery-20261209/development-selection.jsonl",
                               "sha256": sha_file(SELECTION), "rows": len(observed_source)},
        "generator_sha256": sha_file(Path(__file__)),
        "validator_tests_sha256": sha_file(HERE / "test_development.py"),
        "renderer_sha256": sha_file(PROJECT / "evidence/render_evidence.py"),
        "signature_schema_sha256": sha_file(PROJECT / "evidence/signatures.py"),
        "masking_policy_sha256": sha_file(PROJECT / "evidence/render_release_v2.py"),
        "target_policy_sha256": sha_file(PROJECT / "evidence/training_targets.py"),
        "input_hash_algorithm": "sha256 of 8-byte big-endian UTF-8 system length + system bytes + 8-byte user length + user bytes",
        "train_inputs": {"files": train_files, "distinct_input_hash_count": len(train_hashes),
                         "input_sha256_sorted": sorted(train_hashes),
                         "domain_sha256_sorted": sorted(train_domains)},
        "development_inputs": {"input_sha256_sorted": sorted(dev_hashes), "domain_sha256_sorted": sorted(dev_domains)},
        "final_inputs": {"packets_sha256": FINAL_FROZEN_SHA256,
                         "input_sha256_sorted": sorted(final_hashes), "domain_sha256_sorted": sorted(final_domain_hashes)},
        "exclusion_overlap_counts": overlap,
        "observed_domain_overlap_check": "hash-only against train/final visible host values; selection contains no operator metadata",
        "operator_disjointness": "not independently verifiable from the provided 26 message-only rows; no final operator IDs are copied",
        "classification_protocol": "positive iff assistant target status=assessed and p_high>=0.5; negative iff assessed and p_high<0.5; unknown iff not_assessed",
        "observed_classification_mismatch_count": len(mismatches),
        "observed_classification_mismatches": mismatches,
        "synthetic_policy": "Native evidence schema, signatures, masked renderer, and training_targets.build_target; author-defined policy agreement, not validated fraud truth.",
        "synthetic_development_families": [p["development_family"] for p in synthetic],
        "reused_training_families": ["AL_train_fake_captcha_console", "AL_train_poisoned_install_link"],
        "SC_coverage_note": "The current scoped target has only SC5a positive support. Two distinct development-only feature combinations are included (cluster-only; cluster plus screenshot-neighbour evidence); both necessarily share the SC5a policy band. No alternate positive SC family is supported by the current policy.",
        "same_band_notes": {"influence_network": "The two development positives use distinct IN1 and IN7 evidence, both suggestive under the current policy; direct IN2/IN3 synthetic families are reserved out because final synthetic fixtures use those families.",
                            "scam_commerce": "Both positives necessarily use SC5a and its suggestive band; only the evidence combination differs from the final clone-plus-bundle fixture."},
        "synthetic_focus_bands": target_bands,
        "synthetic_focus_coverage": synthetic_focus_coverage,
        "no_model_outputs_seen": True,
        "limitations": ["Observed development rows are mostly unknown and alone provide insufficient positive support for all five vectors.",
                        "Synthetic examples exercise policy consistency for checkpoint selection; they are not human-adjudicated fraud truth.",
                        "No training-reference similarity fitting or enrichment was used.",
                        "Operator disjointness cannot be independently verified from the supplied message-only selection artifact; exact input and visible-domain exclusion checks are recorded.",
                        "The original final benchmark remains byte-frozen and is referenced only by its SHA-256."]
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"count": len(packets), "cohorts": manifest["cohorts"], "vector_status_counts": status_counts,
                      "classification_mismatch_count": len(mismatches), "exclusion_overlap_counts": overlap,
                      "packets_sha256": manifest["packets_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
