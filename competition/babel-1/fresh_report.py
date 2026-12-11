"""Build the challenge_v1 comparison from saved scored rows; every number is computed here, none typed."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import bench_contract as contract

HERE = Path(__file__).resolve().parent
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261212


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _cluster(packet: dict) -> str:
    # Matched controlled pairs share one evidence family, so they are resampled together.
    return packet.get("pair_family") or packet["id"]


def _system(name: str, kind: str, rows: list[dict], packets: dict[str, dict]) -> dict:
    seeds = sorted({row["seed"] for row in rows})
    per_seed = []
    for seed in seeds:
        metrics = contract.summarize_rows([row for row in rows if row["seed"] == seed])
        per_seed.append({"seed": seed, "macro_f1": metrics["macro_f1"],
                         "decision_accuracy": metrics["decision_accuracy"],
                         "unsafe_go": metrics["unsafe_go_errors"],
                         "schema_valid_rate": metrics["schema_valid_rate"],
                         "citation_supported_rate": metrics["citation_supported_rate"]})
    pooled = contract.summarize_rows(rows)
    cohorts = {}
    for cohort in sorted({packets[row["packet_id"]]["cohort"] for row in rows}):
        subset = [row for row in rows if packets[row["packet_id"]]["cohort"] == cohort]
        summary = contract.summarize_rows(subset)
        cohorts[cohort] = {"n": len(subset), "macro_f1": summary["macro_f1"],
                           "decision_accuracy": summary["decision_accuracy"],
                           "unsafe_go": summary["unsafe_go_errors"]}
    f1 = [run["macro_f1"] for run in per_seed]
    return {"name": name, "kind": kind, "generations": len(rows), "seeds": seeds,
            "macro_f1_mean": statistics.fmean(f1), "macro_f1_min": min(f1), "macro_f1_max": max(f1),
            "decision_accuracy_pooled": pooled["decision_accuracy"],
            "unsafe_go_pooled": pooled["unsafe_go_errors"],
            "schema_valid_rate_pooled": pooled["schema_valid_rate"],
            "citation_supported_rate_pooled": pooled["citation_supported_rate"],
            "mean_output_tokens": pooled.get("mean_output_tokens"),
            "per_vector_f1_pooled": {vector: values["macro_f1"] for vector, values in pooled["by_vector"].items()},
            "per_seed": per_seed, "by_cohort": cohorts}


def _paired_bootstrap(tuned: list[dict], base: list[dict], packets: dict[str, dict]) -> dict:
    clusters = sorted({_cluster(packets[row["packet_id"]]) for row in tuned})
    by_cluster = {key: ([], []) for key in clusters}
    for row in tuned:
        by_cluster[_cluster(packets[row["packet_id"]])][0].append(row)
    for row in base:
        by_cluster[_cluster(packets[row["packet_id"]])][1].append(row)
    observed = contract.summarize_rows(tuned)["macro_f1"] - contract.summarize_rows(base)["macro_f1"]
    rng = random.Random(BOOTSTRAP_SEED)
    deltas = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        draw = [rng.choice(clusters) for _ in clusters]
        tuned_rows = [row for key in draw for row in by_cluster[key][0]]
        base_rows = [row for key in draw for row in by_cluster[key][1]]
        deltas.append(contract.summarize_rows(tuned_rows)["macro_f1"]
                      - contract.summarize_rows(base_rows)["macro_f1"])
    deltas.sort()
    return {"statistic": "pooled macro-F1, tuned minus base", "observed_delta": observed,
            "ci95_low": deltas[int(0.025 * BOOTSTRAP_RESAMPLES)],
            "ci95_high": deltas[int(0.975 * BOOTSTRAP_RESAMPLES) - 1],
            "share_of_resamples_delta_le_0": sum(delta <= 0 for delta in deltas) / BOOTSTRAP_RESAMPLES,
            "clusters": len(clusters), "resamples": BOOTSTRAP_RESAMPLES, "rng_seed": BOOTSTRAP_SEED,
            "cluster_rule": "controlled pairs by pair_family; each observed packet alone"}


def _markdown(report: dict) -> str:
    lines = ["# challenge_v1 results", "",
             f"Packets: {report['packet_count']} ({report['cohort_counts']}), file sha256 `{report['packets_sha256']}`.",
             "Frozen before any model output. Labels come from the same evidence policy the training targets use;",
             "the rules baseline reproduces that policy and is the label-source ceiling, not a competitor.", "",
             "| System | Kind | Gens | Macro-F1 mean (min-max over seeds) | Decision acc. | Unsafe go | Schema valid |",
             "|---|---|---:|---|---:|---:|---:|"]
    for system in report["systems"]:
        lines.append(f"| {system['name']} | {system['kind']} | {system['generations']} | "
                     f"{system['macro_f1_mean']:.3f} ({system['macro_f1_min']:.3f}-{system['macro_f1_max']:.3f}) | "
                     f"{system['decision_accuracy_pooled']:.3f} | {system['unsafe_go_pooled']} | "
                     f"{system['schema_valid_rate_pooled']:.3f} |")
    for baseline in report["baselines"]:
        lines.append(f"| {baseline['name']} | baseline | {baseline['n']} | {baseline['macro_f1']:.3f} | "
                     f"{baseline['decision_accuracy']:.3f} | {baseline['unsafe_go']} | 1.000 |")
    boot = report["paired_bootstrap"]
    lines += ["", f"Paired bootstrap ({boot['cluster_rule']}; {boot['clusters']} clusters, "
              f"{boot['resamples']} resamples, seed {boot['rng_seed']}): tuned minus base macro-F1 "
              f"{boot['observed_delta']:+.3f}, 95% interval {boot['ci95_low']:+.3f} to {boot['ci95_high']:+.3f}.", ""]
    return "\n".join(lines) + "\n"


def build(args: argparse.Namespace) -> dict:
    raw = args.packets.read_bytes()
    packets = {packet["id"]: packet for packet in json.loads(raw)["packets"]}
    packet_sha = hashlib.sha256(raw).hexdigest()
    h200_rows = _read_jsonl(args.h200_rows)
    hosted_rows = _read_jsonl(args.hosted_rows) if args.hosted_rows else []
    seen_sha: dict[str, str] = {}
    for row in h200_rows + hosted_rows:
        if row["packet_id"] not in packets:
            raise ValueError(f"row names unknown packet {row['packet_id']}")
        if seen_sha.setdefault(row["packet_id"], row["packet_sha256"]) != row["packet_sha256"]:
            raise ValueError(f"rows for {row['packet_id']} were scored against different packet bytes")
    tuned = [row for row in h200_rows if row["role"] == "tuned"]
    base = [row for row in h200_rows if row["role"] == "base"]
    systems = [_system("BABEL-1 v5 (Qwen3.6-35B-A3B + LoRA)", "native H200", tuned, packets),
               _system("Qwen3.6-35B-A3B base", "native H200", base, packets)]
    for model in sorted({row["model"] for row in hosted_rows}):
        systems.append(_system(model, "hosted reference",
                               [row for row in hosted_rows if row["model"] == model], packets))
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    baselines = []
    for key, name in (("rules", "rules (label-policy ceiling)"), ("always_caution_all_unknown", "always caution")):
        overall = rules[key]["overall"] if "overall" in rules[key] else rules[key]
        baselines.append({"name": name, "n": overall["n"], "macro_f1": overall["macro_f1"],
                          "decision_accuracy": overall["decision_accuracy"],
                          "unsafe_go": overall.get("unsafe_go_errors", overall.get("unsafe_go"))})
    cohort_counts = {}
    for packet in packets.values():
        cohort_counts[packet["cohort"]] = cohort_counts.get(packet["cohort"], 0) + 1
    return {"schema": "babel.fresh-report/1", "packets_sha256": packet_sha, "packet_count": len(packets),
            "cohort_counts": cohort_counts,
            "sources": {"h200_rows": str(args.h200_rows.name), "hosted_rows": str(args.hosted_rows.name) if args.hosted_rows else None,
                        "h200_rows_sha256": hashlib.sha256(args.h200_rows.read_bytes()).hexdigest(),
                        "hosted_rows_sha256": hashlib.sha256(args.hosted_rows.read_bytes()).hexdigest() if args.hosted_rows else None},
            "systems": systems, "baselines": baselines,
            "paired_bootstrap": _paired_bootstrap(tuned, base, packets)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=Path, default=HERE / "challenge_v1/packets.json")
    parser.add_argument("--h200-rows", type=Path, required=True)
    parser.add_argument("--hosted-rows", type=Path)
    parser.add_argument("--rules", type=Path, default=HERE / "results/20261211-rules-baseline-challenge.json")
    parser.add_argument("--out", type=Path, required=True, help="output stem; writes .json and .md")
    args = parser.parse_args()
    report = build(args)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(_markdown(report), encoding="utf-8")
    print(_markdown(report))


if __name__ == "__main__":
    main()
