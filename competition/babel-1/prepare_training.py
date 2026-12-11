"""Prepare a traced original-corpus SFT candidate with scoped targets and disclosed AL augmentation."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "evidence"))
import render_evidence  # noqa: E402
import render_release_v2 as masking  # noqa: E402
import render_release_v3_1 as legacy  # noqa: E402
from training_targets import SYSTEM, build_target  # noqa: E402


def synthetic_observations():
    """Yield explicitly synthetic training-only families, with paired clean controls."""
    for family in ("AL_train_fake_captcha_console", "AL_train_poisoned_install_link"):
        for index in range(18):
            for positive in (False, True):
                record = legacy.fixture_record(legacy.patch_fixture_rows()["brand_mention_only"])
                oid = f"synthetic:{family}:{index}:{int(positive)}"
                host = "evidence-" + hashlib.sha256(oid.encode()).hexdigest()[:16] + ".invalid"
                record.update({"id": oid, "domain": host, "registrable": host, "url": host, "collected_at": ""})
                record["phishing"]["brand_domain_mismatch"] = []
                record["ownership"]["rdap"]["domain_age_days"] = 400 + index * 17
                if family == "AL_train_fake_captcha_console":
                    record["agent"]["lure"]["fake_captcha_with_command"] = positive
                    record["agent"]["lure"]["ui_instruction_hits"] = index + 1
                else:
                    record["agent"]["llms_txt"]["cmd_hits"] = index + 1 if positive else 0
                    record["agent"]["llms_txt"]["suspect_instruction_lines"] = 0
                yield record, {"id": oid, "orig_id": oid, "group": family, "scenario_family": family,
                               "source": "explicit_synthetic_oracle", "view": "full", "synthetic": True,
                               "positive_construction": positive}


def render_row(record, meta):
    view = meta["view"]
    masked = masking.masked_record(record, view)
    user = render_evidence.render(masked, view)
    target, kinds = build_target(record, view)
    visible = {line.split()[0] for line in user.splitlines() if line and line[0].isupper()}
    for vector in render_evidence.VECTORS:
        assert set(target[vector]["indicators"]) <= visible
    expected = ("no_go" if any(t["status"] == "assessed" and t["p_low"] >= .7 for v, t in target.items() if v != "decision")
                else "caution" if any(t["status"] == "not_assessed" or t["p_high"] >= .5 for v, t in target.items() if v != "decision")
                else "go")
    assert target["decision"] == expected
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                         {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))}]}, kinds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=HERE.parents[2] / "agentshield/evidence/out")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-positive-rows", type=int, default=250)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    selected = defaultdict(list)
    for line in (args.source / "private/babel_sft_full_train_idmap.jsonl").open():
        meta = json.loads(line)
        if meta["source"] in masking.PERMISSIVE:
            selected[meta["orig_id"]].append(meta | {"synthetic": False})
    sidecar_path = args.source / "corpus_recovery_train.jsonl"
    sidecar = {row["id"]: row for row in map(json.loads, sidecar_path.open())}
    rows, metas, pools = [], [], defaultdict(list)
    counts = Counter()
    original_kinds = {v: Counter() for v in render_evidence.VECTORS}

    def append(record, meta, original):
        row, kinds = render_row(record, meta)
        position = len(rows)
        rows.append(row)
        metas.append(meta | {"band_kinds": kinds, "oversampled": False})
        for vector, kind in kinds.items():
            if original:
                original_kinds[vector][kind] += 1
            if kind in ("direct", "suggestive"):
                pools[vector].append(position)
        counts["original_rows" if original else "synthetic_rows"] += 1

    found = set()
    for line in (args.source / "evidence_recovery_train.jsonl").open():
        record = json.loads(line)
        oid = record["id"]
        if oid not in selected:
            continue
        assert oid in sidecar and oid not in found
        found.add(oid)
        record.update({key: value for key, value in sidecar[oid].items() if key != "id"})
        for meta in selected[oid]:
            append(record, meta, True)
    assert found == set(selected)
    for record, meta in synthetic_observations():
        row, kinds = render_row(record, meta)
        assert (kinds["action_lure"] in ("suggestive", "direct")) == meta["positive_construction"]
        append(record, meta, False)
    for vector in render_evidence.VECTORS:
        pool = pools[vector]
        assert pool, f"No positive support for {vector}"
        for index in range(max(0, args.min_positive_rows - len(pool))):
            position = pool[index % len(pool)]
            rows.append(rows[position])
            metas.append(metas[position] | {"oversampled": True, "oversample_for": vector})
            counts["oversampled_rows"] += 1
    groups = {meta["group"] for meta in metas}
    heldout_checks = {}
    for split in ("validation", "test"):
        heldout = [json.loads(line) for line in (args.source / f"private/babel_sft_full_{split}_idmap.jsonl").open()]
        overlap = groups & {meta["group"] for meta in heldout}
        assert not overlap, f"Operator-group overlap with {split}"
        heldout_checks[split] = len(overlap)
    train_path, meta_path = args.output / "risk.jsonl", args.output / "risk.meta.jsonl"
    with train_path.open("w") as output, meta_path.open("w") as metadata:
        for row, meta in zip(rows, metas, strict=True):
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            metadata.write(json.dumps(meta, ensure_ascii=False) + "\n")
    report = {"purpose": "original-operator-preserving SFT candidate; weak-policy targets and disclosed synthetic augmentation",
              "counts": dict(counts), "rows": len(rows), "unique_original_observations": len(found),
              "original_row_band_support": original_kinds, "positive_rows_before_oversampling": {v: len(pools[v]) for v in render_evidence.VECTORS},
              "synthetic_training_families": sorted({meta["scenario_family"] for meta in metas if meta["synthetic"]}),
              "heldout_group_overlap": heldout_checks, "source_policy": "existing PERMISSIVE set; not a new legal clearance",
              "corpus_sha256": hashlib.file_digest(sidecar_path.open("rb"), "sha256").hexdigest(),
              "risk_sha256": hashlib.file_digest(train_path.open("rb"), "sha256").hexdigest(),
              "meta_sha256": hashlib.file_digest(meta_path.open("rb"), "sha256").hexdigest(),
              "target_builder_sha256": hashlib.sha256((HERE / "evidence/training_targets.py").read_bytes()).hexdigest(),
              "replay_added": False, "final_token_audit_pending": True}
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
