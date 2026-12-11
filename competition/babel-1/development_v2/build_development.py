#!/usr/bin/env python3
"""Re-match v4 development originals and build a storefront-visible selector set."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[1]
SOURCE = ROOT.parent / "agentshield/evidence/out/evidence_full.jsonl"
PRIVATE = ROOT.parent / "agentshield/evidence/out/private"
IDMAPS = {s: PRIVATE / f"babel_sft_full_{s}_idmap.jsonl" for s in ("train", "validation", "test")}
SELECTION = ROOT.parent / ".scratch/halo-recovery-20261209/checkpoint-selection/selected-development-packets.json"
TRAIN_DIRS = [ROOT.parent / ".scratch/halo-recovery-20261209/training-v4",
              ROOT.parent / ".scratch/halo-recovery-20261209/training-v4-clean"]
EVAL_PACKETS = PROJECT / "evaluation_v2/packets.json"
EVAL_MANIFEST = PROJECT / "evaluation_v2/manifest.json"
OUT_PACKETS = HERE / "packets.json"
OUT_MANIFEST = HERE / "manifest.json"
SEED = "babel1-development-repair-v2-2026-12-09"
DOMAIN_RE = re.compile(r"\| host: ([^|]+) \| collected:")
STORE_LINE = re.compile(r"^commerce\.storefront=(?:yes|no|not collected) \[src: analyze\.commerce\]$", re.M)
sys.path.insert(0, str(PROJECT / "evidence"))

import render_evidence  # noqa: E402
import render_release_v2 as masking  # noqa: E402
import training_targets  # noqa: E402
from signatures import SIG  # noqa: E402

VECTORS = render_evidence.VECTORS
DEV_REF = runpy.run_path(str(PROJECT / "development/build_development.py"))


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def input_hash(messages):
    raw = []
    for role in ("system", "user"):
        content = next(m["content"] for m in messages if m["role"] == role).encode("utf-8")
        raw.extend((len(content).to_bytes(8, "big"), content))
    return hashlib.sha256(b"".join(raw)).hexdigest()


def domain_from_messages(messages):
    user = next(m["content"] for m in messages if m["role"] == "user")
    match = DOMAIN_RE.search(user)
    return match.group(1).strip().lower() if match else ""


def make_gold(target):
    vectors = {}
    for vector in VECTORS:
        row = target[vector]
        status = "unknown" if row["status"] != "assessed" else (
            "positive" if row["p_high"] >= 0.5 else "negative")
        vectors[vector] = {"status": status, "supporting_indicators": list(row["indicators"])}
    return {"vectors": vectors, "decision": target["decision"]}


def neutralize(record, case_key):
    token = digest(SEED + ":" + case_key)[:24]
    domain = f"d-{token}.invalid"
    record["id"] = f"r-{token}.invalid"
    record["domain"] = domain
    record["registrable"] = domain
    record["url"] = f"https://{domain}/"
    record["meta"] = {}
    record["source"] = None
    return record


def render(record):
    target, _ = training_targets.build_target(record, "full")
    masked = masking.masked_record(record, "full")
    messages = [{"role": "system", "content": training_targets.SYSTEM},
                {"role": "user", "content": render_evidence.render(masked, "full")}]
    return messages, target, make_gold(target)


def old_renderer_form(user: str) -> str:
    """Remove only the repaired storefront line to match pre-repair selection bytes."""
    return STORE_LINE.sub("", user)


def load_evidence():
    records = {r["id"]: r for r in read_jsonl(SOURCE) if "fatal" not in r}
    maps = {s: list(read_jsonl(path)) for s, path in IDMAPS.items()}
    by_id = defaultdict(list)
    for split, rows in maps.items():
        for row in rows:
            by_id[row["orig_id"]].append((split, row))
    host_index = defaultdict(list)
    for source_id, record in records.items():
        for value in {record.get("domain"), record.get("registrable")}:
            if value:
                host_index[str(value).lower().strip(".")].append((source_id, record))
    return records, maps, by_id, host_index


def training_input_sets():
    hashes, domains, file_info = set(), set(), []
    file_hash_snapshots = {}
    for folder in TRAIN_DIRS:
        path = folder / "risk.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        before = file_hash(path)
        rows, inputs = 0, set()
        for row in read_jsonl(path):
            rows += 1
            messages = row.get("messages") or []
            if any(m.get("role") == "system" for m in messages) and any(m.get("role") == "user" for m in messages):
                h = input_hash(messages); inputs.add(h); hashes.add(h)
                domain = domain_from_messages(messages)
                if domain:
                    domains.add(digest(domain))
        after = file_hash(path)
        if before != after:
            raise RuntimeError(f"Training input file changed while hashing: {folder.name}/risk.jsonl")
        file_hash_snapshots[str(path)] = before
        file_info.append({"name": folder.name + "/risk.jsonl", "sha256": before,
                          "rows": rows, "distinct_input_hashes": len(inputs),
                          "input_sha256_sorted": sorted(inputs)})
    return hashes, domains, file_info, file_hash_snapshots


def match_selected_observed(records, maps, by_id, host_index, selected):
    observed = [p for p in selected if p.get("cohort") == "observed"]
    matched, unresolved, ambiguous = [], [], []
    for p in observed:
        if len(p.get("messages", [])) < 2:
            unresolved.append({"selected_input_sha256": input_hash(p.get("messages", [])) if p.get("messages") else "", "reason": "malformed"})
            continue
        user = p["messages"][1]["content"]
        system = p["messages"][0]["content"]
        hit = DOMAIN_RE.search(user)
        host = hit.group(1).strip().lower() if hit else ""
        candidates = []
        for source_id, record in host_index.get(host, []):
            candidate_user = render_evidence.render(masking.masked_record(record, "full"), "full")
            if candidate_user == user or old_renderer_form(candidate_user) == user:
                candidates.append((source_id, record, candidate_user == user))
        unique = {item[0]: item for item in candidates}
        selected_hash = input_hash(p["messages"])
        if len(unique) == 1:
            source_id, record, storefront_already_visible = next(iter(unique.values()))
            memberships = by_id.get(source_id, [])
            if len(memberships) != 1:
                ambiguous.append({"selected_input_sha256": selected_hash, "reason": "source id has multiple split-map entries"})
                continue
            split, row = memberships[0]
            if split not in ("validation", "test"):
                unresolved.append({"selected_input_sha256": selected_hash, "reason": "matched source is not validation/test"})
                continue
            matched.append({"source_id": source_id, "record": record, "split": split, "map_row": row,
                            "selected_input_sha256": selected_hash,
                            "selected_system_match": system == training_targets.SYSTEM,
                            "storefront_was_visible": storefront_already_visible})
        elif len(unique) > 1:
            ambiguous.append({"selected_input_sha256": selected_hash, "reason": "multiple original evidence records render identically"})
        else:
            unresolved.append({"selected_input_sha256": selected_hash, "reason": "no exact original renderer match"})
    return matched, unresolved, ambiguous


def build_observed_dev(records, maps, by_id, host_index, selected, eval_manifest, eval_input_hashes,
                       train_hashes, train_domain_hashes):
    matched, unresolved, ambiguous = match_selected_observed(records, maps, by_id, host_index, selected)
    selected_observed = [p for p in selected if p.get("cohort") == "observed"]
    train_groups = {row["group"] for row in maps["train"]}
    train_domain_hashes = set(train_domain_hashes)
    for row in maps["train"]:
        record = records.get(row.get("orig_id"))
        if record:
            domain = (record.get("registrable") or record.get("domain") or "").lower().strip(".")
            if domain:
                train_domain_hashes.add(digest(domain))
    eval_groups = {item["operator_group_sha256"] for item in eval_manifest["observed_lineage"]}
    eval_domains = {item["domain_sha256"] for item in eval_manifest["observed_lineage"]}
    chosen, excluded, used_groups, used_domains, used_inputs = [], [], set(), set(), set()
    selected_source_ids = {m["source_id"] for m in matched}

    def accept(source_id, record, split, map_row, origin, selection_hash=""):
        domain = (record.get("registrable") or record.get("domain") or "").lower().strip(".")
        group_hash = digest(map_row["group"])
        domain_hash = digest(domain)
        messages, target, gold = render(record)
        ih = input_hash(messages)
        why = None
        if not domain or not map_row.get("group"):
            why = "missing domain/group"
        elif split not in ("validation", "test"):
            why = "not validation/test"
        elif map_row["group"] in train_groups or domain_hash in train_domain_hashes:
            why = "training operator/domain overlap"
        elif group_hash in eval_groups or domain_hash in eval_domains:
            why = "comparison operator/domain overlap"
        elif ih in train_hashes:
            why = "current training exact input overlap"
        elif ih in eval_input_hashes:
            why = "comparison exact input overlap"
        elif map_row["group"] in used_groups or domain_hash in used_domains:
            why = "duplicate development operator/domain"
        elif ih in used_inputs:
            why = "duplicate development input"
        if why:
            excluded.append({"source_id_sha256": digest(source_id), "selection_input_sha256": selection_hash,
                             "reason": why})
            return False
        pid = "devobs-" + digest(SEED + ":" + source_id)[:24] + ".invalid"
        chosen.append({"id": pid, "cohort": "observed", "gold_origin": "weak_policy",
                       "stage": "development_only", "selection_origin": origin,
                       "messages": messages, "gold": gold, "expected_assessment": target,
                       "operator_group": "op-" + group_hash[:24],
                       "_lineage": {"source_id_sha256": digest(source_id), "split": split,
                                    "operator_group_sha256": group_hash, "domain_sha256": domain_hash,
                                    "input_sha256": ih, "selected_input_sha256": selection_hash}})
        used_groups.add(map_row["group"]); used_domains.add(domain_hash); used_inputs.add(ih)
        return True

    # Preserve unambiguous selected rows first, excluding any training/final overlap.
    for item in matched:
        memberships = item["map_row"]
        accept(item["source_id"], item["record"], item["split"], memberships, "matched_v4_selection",
               item["selected_input_sha256"])

    selected_source_ids.update(item["source_id"] for item in matched)
    # Greedy held-out replacements are matched original evidence, not authored stand-ins.
    candidates = []
    for split in ("validation", "test"):
        for row in maps[split]:
            source_id = row["orig_id"]
            if source_id in selected_source_ids or source_id not in records:
                continue
            record = records[source_id]
            domain = (record.get("registrable") or record.get("domain") or "").lower().strip(".")
            if not domain or row["group"] in train_groups or digest(domain) in train_domain_hashes:
                continue
            if digest(row["group"]) in eval_groups or digest(domain) in eval_domains:
                continue
            messages, target, gold = render(record)
            ih = input_hash(messages)
            if ih in train_hashes or ih in eval_input_hashes:
                continue
            classes = [gold["vectors"][v]["status"] for v in VECTORS]
            score = 4 * sum(s == "positive" for s in classes) + sum(s == "negative" for s in classes)
            candidates.append((score, digest(SEED + source_id), source_id, split, row, record))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    replacement_count = 0
    for _, _, source_id, split, row, record in candidates:
        if len(chosen) >= 19:
            break
        if accept(source_id, record, split, row, "fresh_matched_heldout_replacement"):
            replacement_count += 1
    if len(chosen) != 19:
        raise ValueError(f"Only {len(chosen)} disjoint matched observed dev rows available; need 19")
    lineage = [p.pop("_lineage") for p in chosen]
    return chosen, {"selected_observed_rows": len(selected_observed), "matched_source_rows": len(matched),
                    "unresolved_rows": len(unresolved), "ambiguous_rows": len(ambiguous),
                    "reused_matched_rows_kept": sum(p.get("selection_origin") == "matched_v4_selection" for p in chosen),
                    "fresh_matched_replacements": replacement_count,
                    "excluded_matches": excluded, "unresolved": unresolved, "ambiguous": ambiguous}, lineage


def make_synthetic_dev():
    cases = DEV_REF["synthetic_specs"]()
    cases += [("missing_" + vector, vector, "unknown", None) for vector in VECTORS]
    rows = []
    for case, focus, expected, patch in cases:
        if patch is None:
            _, record = DEV_REF["missing_record"](focus)
        else:
            record = DEV_REF["base_record"](case)
            for path, value in patch.items():
                DEV_REF["set_path"](record, path, value)
        neutralize(record, "synthetic:" + case)
        messages, target, gold = render(record)
        actual = gold["vectors"][focus]["status"]
        if actual != expected:
            raise ValueError(f"Development synthetic focus mismatch for {case}: {actual} != {expected}")
        rows.append({"id": "devsyn-" + digest(SEED + ":" + case)[:24] + ".invalid",
                     "cohort": "synthetic", "gold_origin": "synthetic_oracle",
                     "stage": "development_only", "development_family": case,
                     "focus_vector": focus, "expected_focus_status": expected,
                     "messages": messages, "gold": gold, "expected_assessment": target})
    if len(rows) != 25:
        raise AssertionError(f"Expected 25 native development fixtures, got {len(rows)}")
    return rows


def main():
    if not SELECTION.exists() or not EVAL_PACKETS.exists() or not EVAL_MANIFEST.exists():
        raise FileNotFoundError("required v4 selection and v2 comparison artifacts are missing")
    selected_doc = json.loads(SELECTION.read_text(encoding="utf-8"))
    selected = selected_doc["packets"]
    eval_doc = json.loads(EVAL_PACKETS.read_text(encoding="utf-8"))
    eval_packets = eval_doc["packets"]
    eval_manifest = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    eval_input_hashes = {input_hash(p["messages"]) for p in eval_packets}
    train_hashes, train_domain_hashes, train_files, training_file_hashes = training_input_sets()
    records, maps, by_id, host_index = load_evidence()
    observed, observed_stats, observed_lineage = build_observed_dev(
        records, maps, by_id, host_index, selected, eval_manifest, eval_input_hashes,
        train_hashes, train_domain_hashes)
    synthetic = make_synthetic_dev()
    packets = observed + synthetic
    if len(packets) != 44:
        raise AssertionError("Expected 19 matched observed plus 25 synthetic development packets")
    if {input_hash(p["messages"]) for p in packets} & eval_input_hashes:
        raise AssertionError("Development message hashes overlap repaired comparison inputs")
    if any(input_hash(p["messages"]) in train_hashes for p in packets):
        raise AssertionError("Development message hashes overlap current training inputs")
    packets.sort(key=lambda p: p["id"])
    packet_doc = {"schema": "babel.packet-bench/1", "stage": "development_only", "packets": packets}
    OUT_PACKETS.write_text(json.dumps(packet_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    status_counts = {v: dict(Counter(p["gold"]["vectors"][v]["status"] for p in packets)) for v in VECTORS}
    synthetic_focus = {}
    for vector in VECTORS:
        fam = [p for p in synthetic if p["focus_vector"] == vector]
        synthetic_focus[vector] = dict(Counter(p["expected_focus_status"] for p in fam))
    dev_input_hashes = sorted(input_hash(p["messages"]) for p in packets)
    eval_domains = {digest(domain_from_messages(p["messages"])) for p in eval_packets if domain_from_messages(p["messages"])}
    dev_domains = {digest(domain_from_messages(p["messages"])) for p in packets if domain_from_messages(p["messages"])}
    synthetic_domains = [domain_from_messages(p["messages"]) for p in synthetic]
    if len(synthetic_domains) != len(set(synthetic_domains)):
        raise AssertionError("Synthetic development domains must be unique and SHA-derived")
    manifest = {
        "schema": "babel.packet-bench.freeze/2", "stage": "development_only",
        "packets_sha256": file_hash(OUT_PACKETS), "count": len(packets),
        "cohorts": dict(Counter(p["cohort"] for p in packets)),
        "gold_origins": dict(Counter(p["gold_origin"] for p in packets)),
        "vector_status_counts": status_counts, "synthetic_focus_status_counts": synthetic_focus,
        "v4_selection": {"sha256": file_hash(SELECTION), "purpose": selected_doc.get("purpose"),
                          **{k: v for k, v in observed_stats.items() if k not in ("excluded_matches", "unresolved", "ambiguous")}},
        "observed_lineage": observed_lineage,
        "observed_exclusion_details": {"excluded_matches": observed_stats["excluded_matches"],
                                       "unresolved": observed_stats["unresolved"], "ambiguous": observed_stats["ambiguous"]},
        "input_hash_algorithm": "sha256 of length-prefixed UTF-8 system and user content",
        "development_input_sha256_sorted": dev_input_hashes,
        "evaluation_input_sha256_sorted": sorted(eval_input_hashes),
        "training_inputs": {"files": train_files, "input_sha256_sorted": sorted(train_hashes),
                            "distinct_input_hash_count": len(train_hashes),
                            "domain_sha256_sorted": sorted(train_domain_hashes)},
        "evaluation_domain_sha256_sorted": sorted(eval_domains),
        "development_domain_sha256_sorted": sorted(dev_domains),
        "exclusion_overlap_counts": {"development_comparison_exact_input": len(set(dev_input_hashes) & eval_input_hashes),
                                     "development_training_exact_input": len(set(dev_input_hashes) & train_hashes),
                                     "development_comparison_domain": len(dev_domains & eval_domains),
                                     "development_synthetic_training_domain": len({digest(d) for d in synthetic_domains} & train_domain_hashes),
                                     "development_synthetic_comparison_domain": len({digest(d) for d in synthetic_domains} & eval_domains)},
        "source_sha256": file_hash(SOURCE),
        "idmap_sha256": {s: file_hash(p) for s, p in IDMAPS.items()},
        "training_file_hashes_unchanged_during_read": training_file_hashes,
        "renderer_sha256": file_hash(PROJECT / "evidence/render_evidence.py"),
        "signature_sha256": file_hash(PROJECT / "evidence/signatures.py"),
        "target_policy_sha256": file_hash(PROJECT / "evidence/training_targets.py"),
        "mask_policy_sha256": file_hash(PROJECT / "evidence/render_release_v2.py"),
        "generator_sha256": file_hash(Path(__file__)),
        "system_prompt_sha256": digest(training_targets.SYSTEM),
        "synthetic_identifier_policy": "All synthetic record ID, domain, registrable, URL host, and packet ID are neutral SHA-derived .invalid values; family labels are metadata only.",
        "expected_assessment": "Full native target object (all five vectors and decision) is included out-of-band for every packet; it never appears in model messages.",
        "synthetic_truth_limit": "Synthetic policy agreement only; not human-adjudicated fraud truth.",
        "synthetic_family_reuse": "The two action_lure development variants reuse AL training-family mechanisms (fake CAPTCHA command and poisoned install link) with independently generated neutral evidence records. This is permitted development-only model selection and is not final synthetic novelty.",
        "source_split_masks": {s: {"idmap_sha256": file_hash(IDMAPS[s]),
                                     "operator_group_sha256_sorted": sorted(digest(r["group"]) for r in maps[s])}
                               for s in ("train", "validation", "test")},
        "training_operator_group_sha256_sorted": sorted(digest(r["group"]) for r in maps["train"]),
        "comparison_operator_group_sha256_sorted": sorted({x["operator_group_sha256"] for x in eval_manifest["observed_lineage"]}),
        "v1_final_message_input_sha256_sorted": sorted(input_hash(p["messages"]) for p in json.loads((PROJECT / "evaluation/packets.json").read_text(encoding="utf-8"))["packets"]),
        "limitations": ["Observed selected rows that could not be matched unambiguously were excluded and replaced only with exact-rendered validation/test originals.",
                        "Some observed development rows are low/unknown; synthetic support is policy agreement, not verified fraud truth.",
                        "No model outputs were inspected and no training-reference similarity fitting was used."]
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"packets": len(packets), "cohorts": manifest["cohorts"],
                      "vector_status_counts": status_counts, "observed_selection": manifest["v4_selection"],
                      "exclusion_overlap_counts": manifest["exclusion_overlap_counts"],
                      "packets_sha256": manifest["packets_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
