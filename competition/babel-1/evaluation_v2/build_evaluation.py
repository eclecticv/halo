#!/usr/bin/env python3
"""Rebuild the 40-scenario comparison panel with visible storefront evidence.

The same v1 source scenarios are deliberately reused; this is a repair, not an
independent benchmark. No inference or training-reference fitting is performed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import runpy
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[1]
SOURCE = ROOT.parent / "agentshield/evidence/out/evidence_full.jsonl"
PRIVATE = ROOT.parent / "agentshield/evidence/out/private"
IDMAPS = {s: PRIVATE / f"babel_sft_full_{s}_idmap.jsonl" for s in ("train", "validation", "test")}
V1_PACKETS = PROJECT / "evaluation/packets.json"
V1_MANIFEST = PROJECT / "evaluation/manifest.json"
OUT_PACKETS = HERE / "packets.json"
OUT_MANIFEST = HERE / "manifest.json"
OUT_DEMO = HERE / "demo_examples.json"
V1_PACKETS_SHA = "0ccaea21700617a1d4fc4b57296cde6a1c2f223eb64f88ecd46f752550b27f28"
V1_SEED = "babel1-eval-freeze-2026-12-09-v1"
SEED = "babel1-evaluation-repair-v2-2026-12-09"
DOMAIN_RE = re.compile(r"\| host: ([^|]+) \| collected:")
sys.path.insert(0, str(PROJECT / "evidence"))

import render_evidence  # noqa: E402
import render_release_v2 as masking  # noqa: E402
import training_targets  # noqa: E402
from signatures import SIG  # noqa: E402

VECTORS = render_evidence.VECTORS
LEGACY = runpy.run_path(str(PROJECT / "evaluation/build_packets.py"))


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


def wire_hash(messages):
    return digest(json.dumps(messages, ensure_ascii=False, separators=(",", ":")))


def input_hash(messages):
    raw = []
    for role in ("system", "user"):
        content = next(m["content"] for m in messages if m["role"] == role).encode("utf-8")
        raw.extend((len(content).to_bytes(8, "big"), content))
    return hashlib.sha256(b"".join(raw)).hexdigest()


def domain_from_messages(messages):
    user = next(m["content"] for m in messages if m["role"] == "user")
    hit = DOMAIN_RE.search(user)
    return hit.group(1).strip().lower() if hit else ""


def target_to_gold(target):
    vectors = {}
    for vector in VECTORS:
        item = target[vector]
        if item["status"] != "assessed":
            status = "unknown"
        else:
            status = "positive" if item["p_high"] >= 0.5 else "negative"
        vectors[vector] = {"status": status, "supporting_indicators": list(item["indicators"])}
    return {"vectors": vectors, "decision": target["decision"]}


def render_record(record):
    target, _ = training_targets.build_target(record, "full")
    masked = masking.masked_record(record, "full")
    messages = [{"role": "system", "content": training_targets.SYSTEM},
                {"role": "user", "content": render_evidence.render(masked, "full")}]
    return messages, target, target_to_gold(target)


def neutralize_record(record, case_key: str, shared_domain: str | None = None):
    token = digest(SEED + ":" + case_key)[:24]
    domain = shared_domain or f"d-{token}.invalid"
    record["id"] = f"r-{token}.invalid"
    record["domain"] = domain
    record["registrable"] = domain
    record["url"] = f"https://{domain}/"
    record["meta"] = {}
    record["source"] = None
    return record


def load_source():
    maps = {s: list(read_jsonl(p)) for s, p in IDMAPS.items()}
    records = {r["id"]: r for r in read_jsonl(SOURCE) if "fatal" not in r}
    map_by_id = {row["orig_id"]: (split, row) for split, rows in maps.items() for row in rows}
    return maps, records, map_by_id


def observed_rows(v1_packets, maps, records, map_by_id):
    wanted = {p["id"]: p for p in v1_packets if p["cohort"] == "observed"}
    found = {}
    for split in ("validation", "test"):
        for row in maps[split]:
            old_id = "obs_" + digest(V1_SEED + row["orig_id"])[:16]
            if old_id in wanted:
                found[old_id] = (row["orig_id"], split, row)
    if set(found) != set(wanted):
        raise ValueError("Could not map every v1 observed scenario to its original validation/test id map")
    train_groups = {row["group"] for row in maps["train"]}
    train_domains = {((records[row["orig_id"]].get("registrable") or records[row["orig_id"]].get("domain") or "").lower())
                     for row in maps["train"] if row["orig_id"] in records}
    packets, lineage = [], []
    groups, domains = set(), set()
    for old_id, (source_id, split, row) in sorted(found.items()):
        record = records[source_id]
        domain = (record.get("registrable") or record.get("domain") or "").lower().strip(".")
        if not domain or row["group"] in train_groups or domain in train_domains:
            raise ValueError("A reused observed panel row is not operator/domain disjoint from original training")
        if row["group"] in groups or domain in domains:
            raise ValueError("The reused observed panel contains duplicate operator groups or domains")
        groups.add(row["group"]); domains.add(domain)
        messages, target, gold = render_record(record)
        pid = "v2obs_" + digest(SEED + ":" + source_id)[:20]
        packets.append({"id": pid, "cohort": "observed", "gold_origin": "weak_policy",
                        "stage": "repaired_matched_comparison", "title": "Observed forensic packet",
                        "operator_group": "op-" + digest(row["group"])[:24],
                        "messages": messages, "gold": gold})
        lineage.append({"v1_packet_id": old_id, "v2_packet_id": pid,
                        "source_id_sha256": digest(source_id), "split": split,
                        "operator_group_sha256": digest(row["group"]), "domain_sha256": digest(domain),
                        "message_sha256": wire_hash(messages), "new_observed_source_id": False})
    return packets, lineage, groups, domains, train_groups, train_domains


def synthetic_records():
    cases = LEGACY["synthetic_cases"]()
    if len(cases) != 25:
        raise ValueError(f"Expected the 25 original v1 synthetic scenarios; found {len(cases)}")
    out = []
    for name, focus, record, expected in cases:
        if name == "sc_clone_storefront":
            # Prepare the common counterfactual record once; both cases differ only
            # in the collector-observed storefront eligibility bit.
            pair = LEGACY["base_synthetic"]("sc-counterfactual-neutral")
            LEGACY["set_path"](pair, "similarity.clone_cluster_sites", 4)
            LEGACY["set_path"](pair, "links.n_sites_sharing_bundle", 2)
            record = copy.deepcopy(pair)
            LEGACY["set_path"](record, "commerce.storefront", True)
        elif name == "nonstorefront_clone":
            pair = LEGACY["base_synthetic"]("sc-counterfactual-neutral")
            LEGACY["set_path"](pair, "similarity.clone_cluster_sites", 4)
            LEGACY["set_path"](pair, "links.n_sites_sharing_bundle", 2)
            record = copy.deepcopy(pair)
            LEGACY["set_path"](record, "commerce.storefront", False)
        if name in ("sc_clone_storefront", "nonstorefront_clone"):
            shared = f"d-{digest(SEED + ':sc-counterfactual')[:24]}.invalid"
            neutralize_record(record, "sc-counterfactual", shared)
        else:
            neutralize_record(record, "eval:" + name)
        messages, target, gold = render_record(record)
        focused = gold["vectors"][focus]["status"]
        if expected != focused:
            raise ValueError(f"Current policy changed focus class for scenario {name}: expected {expected}, got {focused}")
        out.append({"id": "p-" + digest(SEED + ":" + name)[:24] + ".invalid",
                    "cohort": "synthetic", "gold_origin": "synthetic_oracle",
                    "stage": "repaired_matched_comparison", "title": name.replace("_", " "),
                    "development_family": name, "operator_group": "op-" + digest(SEED + ":op:" + name)[:24],
                    "messages": messages, "gold": gold})
    return out


def validate_pair(packets):
    yes = next(p for p in packets if p.get("development_family") == "sc_clone_storefront")
    no = next(p for p in packets if p.get("development_family") == "nonstorefront_clone")
    yes_user = yes["messages"][1]["content"]
    no_user = no["messages"][1]["content"]
    line = re.compile(r"^commerce\.storefront=(?:yes|no) \[src: analyze\.commerce\]$", re.M)
    yes_norm, no_norm = line.sub("commerce.storefront=<eligibility>", yes_user), line.sub("commerce.storefront=<eligibility>", no_user)
    if yes_norm != no_norm or "commerce.storefront=yes" not in yes_user or "commerce.storefront=no" not in no_user:
        raise AssertionError("SC5a counterfactual packets must differ visibly only by storefront eligibility")
    if yes["gold"]["vectors"]["scam_commerce"]["status"] == no["gold"]["vectors"]["scam_commerce"]["status"]:
        raise AssertionError("Visible storefront counterfactual did not change SC assessment")
    return {"positive_packet_id": yes["id"], "negative_packet_id": no["id"],
            "yes_message_sha256": wire_hash(yes["messages"]), "no_message_sha256": wire_hash(no["messages"]),
            "only_visible_difference": "commerce.storefront=yes vs commerce.storefront=no"}


def write_demo(packets):
    by_family = {p.get("development_family"): p for p in packets if p.get("development_family")}
    selected = [next(p for p in packets if p["cohort"] == "observed"),
                by_family["pi_hidden_directive"], by_family["ph_homograph_credentials"],
                by_family["sc_clone_storefront"], by_family["nonstorefront_clone"]]
    titles = ["Observed held-out evidence", "Hidden instruction evidence", "Credential form on a lookalike host",
              "Storefront clone indicators", "Non-storefront clone counterfactual"]
    descriptions = ["Original validation/test observation, re-rendered with the visible storefront field.",
                    "Synthetic policy fixture; not adjudicated fraud truth.",
                    "Synthetic policy fixture; not adjudicated fraud truth.",
                    "Synthetic SC5a storefront fixture; policy agreement only.",
                    "Same synthetic exhibits as the storefront case; only collector-observed storefront eligibility differs."]
    examples = []
    for p, title, description in zip(selected, titles, descriptions):
        examples.append({"id": p["id"], "title": title, "description": description,
                         "evidence": p["messages"][1]["content"],
                         "provenance": ("Observed held-out original; weak_policy, not adjudicated fraud truth."
                                        if p["cohort"] == "observed" else
                                        "Synthetic oracle fixture; not human-adjudicated." )})
    OUT_DEMO.write_text(json.dumps({"examples": examples}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    if file_hash(V1_PACKETS) != V1_PACKETS_SHA:
        raise RuntimeError("The frozen v1 comparison packet file changed; refusing to write v2")
    v1 = json.loads(V1_PACKETS.read_text(encoding="utf-8"))
    maps, records, map_by_id = load_source()
    observed, lineage, groups, domains, train_groups, train_domains = observed_rows(v1["packets"], maps, records, map_by_id)
    synthetic = synthetic_records()
    packets = observed + synthetic
    if len(packets) != 40:
        raise AssertionError(f"Expected 40 comparison scenarios, got {len(packets)}")
    ids = [p["id"] for p in packets]
    if len(ids) != len(set(ids)):
        raise AssertionError("Duplicate packet identifiers")
    action_positive = sum(p["gold"]["vectors"]["action_lure"]["status"] == "positive" for p in packets)
    if action_positive < 2:
        raise AssertionError("Must retain the original two action-lure positives")
    pair_proof = validate_pair(packets)
    for p in packets:
        text = json.dumps(p["messages"], ensure_ascii=False)
        if "gold" in text or [m["role"] for m in p["messages"]] != ["system", "user"]:
            raise AssertionError("Gold leakage or malformed model messages")
        for vector in VECTORS:
            cited = set(p["gold"]["vectors"][vector]["supporting_indicators"])
            visible = set(re.findall(r"\b(?:PI|IN|PH|AL|SC)\d+\b", p["messages"][1]["content"]))
            if not cited <= visible:
                raise AssertionError("Gold citation does not occur in visible renderer evidence")
    output = {"schema": "babel.packet-bench/1", "stage": "repaired_matched_comparison", "packets": packets}
    OUT_PACKETS.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_demo(packets)
    status_counts = {v: dict(Counter(p["gold"]["vectors"][v]["status"] for p in packets)) for v in VECTORS}
    synthetic_domains = [domain_from_messages(p["messages"]) for p in synthetic]
    observed_domain_hashes = {digest(d) for d in domains}
    train_domain_hashes = {digest(d) for d in train_domains if d}
    manifest = {
        "schema": "babel.packet-bench.freeze/2", "stage": "repaired_matched_comparison",
        "packets_sha256": file_hash(OUT_PACKETS), "count": 40,
        "demo_examples_sha256": file_hash(OUT_DEMO),
        "cohorts": dict(Counter(p["cohort"] for p in packets)),
        "gold_origins": dict(Counter(p["gold_origin"] for p in packets)),
        "vector_status_counts": status_counts,
        "action_lure_positive_count": action_positive,
        "v1": {"packet_sha256": V1_PACKETS_SHA, "same_scenarios_reused": 40,
               "observed_rows_reused": 15, "synthetic_scenarios_reused": 25,
               "new_observed_source_ids": 0, "statistical_independence_claim": False,
               "role": "diagnostic-only prior scenario set"},
        "observed_lineage": lineage,
        "source_split_masks": {s: {"idmap_sha256": file_hash(IDMAPS[s]),
                                     "operator_group_sha256_sorted": sorted(digest(r["group"]) for r in maps[s])}
                               for s in ("train", "validation", "test")},
        "training_operator_group_sha256_sorted": sorted(digest(r["group"]) for r in maps["train"]),
        "v1_final_message_input_sha256_sorted": sorted(input_hash(p["messages"]) for p in v1["packets"]),
        "comparison_message_input_sha256_sorted": sorted(input_hash(p["messages"]) for p in packets),
        "split_counts": dict(Counter(row["split"] for row in lineage)),
        "operator_group_disjoint_from_train": not (groups & train_groups),
        "domain_disjoint_from_train": not (domains & train_domains),
        "operator_group_overlap_count": len(groups & train_groups),
        "domain_overlap_count": len(domains & train_domains),
        "source_sha256": file_hash(SOURCE),
        "split_idmap_sha256": {s: file_hash(path) for s, path in IDMAPS.items()},
        "v1_manifest_sha256": file_hash(V1_MANIFEST),
        "training_reference_policy": "No held-out corpus enrichment or similarity fit; training reference was not queried.",
        "renderer_sha256": file_hash(PROJECT / "evidence/render_evidence.py"),
        "signature_sha256": file_hash(PROJECT / "evidence/signatures.py"),
        "target_policy_sha256": file_hash(PROJECT / "evidence/training_targets.py"),
        "mask_policy_sha256": file_hash(PROJECT / "evidence/render_release_v2.py"),
        "generator_sha256": file_hash(Path(__file__)),
        "system_prompt_sha256": digest(training_targets.SYSTEM),
        "storefront_counterfactual": pair_proof,
        "synthetic_identifier_policy": "Record ID, domain, registrable, URL host, and packet ID are SHA-derived neutral .invalid values; human scenario names are metadata only.",
        "comparison_conditions": [
            {"name": "BABEL tuned", "model": "Qwen/Qwen3.6-35B-A3B", "revision": "345d467b117d1fd5eda9b879a5988de9ae5f47a7", "adapter": "enabled"},
            {"name": "BABEL base", "model": "Qwen/Qwen3.6-35B-A3B", "revision": "345d467b117d1fd5eda9b879a5988de9ae5f47a7", "adapter": "disabled"},
            {"name": "peer 1", "model": "Qwen/Qwen3.5-35B-A3B", "revision": "2508b2437e382c605eb0fc52b83f5545960f6b4a"},
            {"name": "peer 2", "model": "Qwen/Qwen3-30B-A3B-Instruct-2507", "revision": "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"}],
        "limitations": ["This panel reuses all v1 scenarios and is not statistically independent of v1.",
                        "Observed weak_policy labels are rule-derived evidence labels, not adjudicated fraud truth.",
                        "Synthetic oracle fixtures test policy agreement only, not real-world fraud accuracy.",
                        "Graph is omitted unless an observed measured relationship is attached; no synthetic neighbours are invented."]
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"packets": len(packets), "cohorts": manifest["cohorts"], "vector_status_counts": status_counts,
                      "action_lure_positive_count": action_positive, "counterfactual": pair_proof,
                      "packets_sha256": manifest["packets_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
