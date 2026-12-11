"""Run the frozen BABEL packets through the local Brev-compatible B200 runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_contract as contract
import brev_runtime as runtime

MODEL_SPECS = tuple((model_id, revision, model_id == runtime.BABEL_ID)
                    for model_id, (revision, _) in runtime.MODEL_SPECS.items())


def load_packets(path: Path) -> tuple[dict, list[dict]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("schema") != "babel.packet-bench/1" or not isinstance(obj.get("packets"), list) or not obj["packets"]:
        raise ValueError("packet file must use babel.packet-bench/1 and contain packets")
    ids = set()
    for packet in obj["packets"]:
        pid = packet.get("id")
        if not isinstance(pid, str) or not pid or pid in ids:
            raise ValueError("packet IDs must be unique nonempty strings")
        ids.add(pid)
        messages = contract.packet_messages(packet)
        if [m["role"] for m in messages] != ["system", "user"]:
            raise ValueError(f"packet {pid} must contain exactly one system and one user message")
        if packet.get("cohort") not in ("observed", "synthetic", "controlled"):
            raise ValueError(f"packet {pid} needs observed, synthetic or controlled cohort")
        gold = packet.get("gold")
        if not isinstance(gold, dict) or gold.get("decision") not in contract.DECISIONS:
            raise ValueError(f"packet {pid} has invalid decision gold")
        contract.read_gold(gold, pid)
    return obj, obj["packets"]


def _parse_csv(value: str, allowed: list[str], name: str) -> list[str]:
    selected = [part.strip() for part in value.split(",") if part.strip()]
    if not selected or len(selected) != len(set(selected)) or any(x not in allowed for x in selected):
        raise ValueError(f"{name} must be a comma-separated subset of: {', '.join(allowed)}")
    return selected


def _cohort_summaries(rows: list[dict], packets: dict) -> dict:
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(packets[row["packet_id"]]["cohort"], []).append(row)
    return {key: contract.summarize_rows(value) for key, value in groups.items()}


def _save_checkpoint(path: Path, benchmark: dict, rows: list[dict], packet_by_id: dict, probes: dict) -> dict:
    models = []
    for mode in benchmark["modes"]:
        mode_rows = [row for row in rows if row["mode"] == mode]
        cohorts = _cohort_summaries(mode_rows, packet_by_id)
        models.append({"id": f"{benchmark['model_id']}:{mode}", "model_id": benchmark["model_id"],
            "revision": benchmark["revision"], "mode": mode, "checkpoint": benchmark["checkpoint"],
            "stage": benchmark["stage"], "hardware": "B200", "backend": "Halo 1.3.0 / pinned blackwell-1.3.0 image",
            "attention_backend": "flash_attention_2", "dtype": "bfloat16",
            "serving_variant": benchmark["serving_variants"][mode],
            "parameter_counts": benchmark.get("parameter_counts", {}).get(mode), "chat_template": "native nonthinking",
            "packet_sha256": benchmark["packet_file_sha256"], "metrics": cohorts["all"],
            "by_cohort": {k: v for k, v in cohorts.items() if k != "all"}, "cold_start_probe": probes.get(mode), "rows": mode_rows})
    run_index = {}
    for row in rows:
        key = (row["packet_id"], row["seed"], row["repeat"])
        pair = run_index.setdefault(key, {"packet_id": row["packet_id"], "packet_sha256": row["packet_sha256"],
            "seed": row["seed"], "repeat": row["repeat"], "cohort": row["cohort"], "outputs": {}})
        pair["outputs"][row["mode"]] = {"raw_text": row["raw_text"], "prediction": row["prediction"],
            "correctness": row["correctness"], "timing": row["timing"], "serving_variant": row.get("serving_variant"),
            "parameter_counts": row.get("parameter_counts"), "truncated": row["truncated"]}
    for model in models:
        model["runs"] = [pair for pair in run_index.values() if model["mode"] in pair["outputs"]]
    output = {"benchmark": benchmark, "models": models}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return output


def _output_path(args, model_id: str, modes: list[str]) -> Path:
    slug = model_id.replace("/", "-").replace(".", "-")
    if args.output and len(args.selected_models) == 1 and "{model}" not in args.output and "{modes}" not in args.output:
        return Path(args.output)
    pattern = args.output or str(Path(args.output_dir) / "benchmark-{model}-{modes}.json")
    rendered = pattern.replace("{model}", slug).replace("{modes}", "+".join(modes))
    return Path(rendered)


def run(args, engine=None) -> dict:
    packet_path = Path(args.packets)
    packet_doc, packets = load_packets(packet_path)
    seeds = [int(x) for x in args.seeds.split(",")]
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 or s > 2**32-1 for s in seeds):
        raise ValueError("--seeds must be unique 32-bit unsigned integers")
    if args.repeats < 1 or not 1 <= args.max_tokens <= 768:
        raise ValueError("repeats and max tokens must be positive; max tokens cannot exceed 768")
    model_ids = _parse_csv(args.model_ids, [x[0] for x in MODEL_SPECS], "--model-ids")
    modes = _parse_csv(args.modes, ["base", "tuned"], "--modes")
    args.selected_models = model_ids
    if "tuned" in modes and runtime.BABEL_ID not in model_ids:
        raise ValueError("tuned mode is available only for the Qwen3.6 BABEL model")
    runtime_doc = json.loads(Path(args.runtime).read_text(encoding="utf-8"))
    if runtime_doc.get("model_id") != runtime.BABEL_ID or runtime_doc.get("model_revision") != runtime.MODEL_SPECS[runtime.BABEL_ID][0]:
        raise ValueError("runtime identity must match runtime-candidate-v5.json pins")
    if runtime_doc.get("selection_status") != "NOT_QUALIFIED; corrected development evaluation pending":
        raise ValueError("runtime candidate qualification state changed; review before measuring")
    runtime_doc = {**runtime_doc, "checkpoint": args.checkpoint or runtime_doc["checkpoint"]}
    if engine is None:
        engine = runtime.InferenceEngine(args.adapter_root)
    packet_file_sha256 = hashlib.sha256(packet_path.read_bytes()).hexdigest()
    experiment_base = {"packet_schema": packet_doc["schema"], "packet_file_sha256": packet_file_sha256,
        "seeds": seeds, "repeats_per_seed": args.repeats, "max_new_tokens": args.max_tokens, "greedy": True,
        "hardware": "B200", "backend": "Halo 1.3.0 / pinned blackwell-1.3.0 image",
        "attention_backend": "flash_attention_2", "dtype": "bfloat16", "chat_template": "native nonthinking",
        "scorer_sha256": hashlib.sha256(Path(contract.__file__).read_bytes()).hexdigest(),
        "vector_classification": contract.VECTOR_CLASSIFICATION,
        "timing_notes": "TTFT synchronizes at the first completed prefill/logit step. Generation timing synchronizes CUDA at boundaries. The first scored request in each model/mode also records its cold-load probe; warm summaries exclude rows marked model_reloaded."}
    packet_by_id = {packet["id"]: packet for packet in packets}
    outputs = []
    for model_id in model_ids:
        revision = runtime.MODEL_SPECS[model_id][0]
        has_adapter = model_id == runtime.BABEL_ID
        selected_modes = modes if has_adapter else (
            ["base"] if runtime.BABEL_ID in model_ids and "tuned" in modes else modes
        )
        config = ({**runtime_doc, "model_id": model_id, "model_revision": revision,
                  "stage": "trained", "checkpoint": runtime_doc["checkpoint"], "merge_adapter": False} if has_adapter else
                 {"model_id": model_id, "model_revision": revision, "stage": "peer", "merge_adapter": False})
        variants = {m: ("peft_merged" if m == "tuned" else "base" if has_adapter else "peer_base") for m in selected_modes}
        experiment = {**experiment_base, "model_id": model_id, "serving_variants": variants}
        experiment_hash = hashlib.sha256(json.dumps(experiment, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        checkpoint = config.get("checkpoint", "base-model")
        benchmark = {"schema": "babel.packet-bench-results/1", "created_at": datetime.now(timezone.utc).isoformat(),
            "complete": False, "final_comparison": False, "comparison_status": "trained_pending_parent_merge" if has_adapter else "peer_baseline_pending_parent_merge",
            "experiment": experiment, "experiment_sha256": experiment_hash, "packet_file_sha256": packet_file_sha256,
            "model_id": model_id, "revision": revision, "checkpoint": checkpoint, "stage": config["stage"],
            "modes": selected_modes, "packet_count": len(packets), "serving_variants": variants, "parameter_counts": {}}
        path = _output_path(args, model_id, selected_modes)
        rows, probes = [], {}
        if path.exists():
            prior = json.loads(path.read_text(encoding="utf-8")); old = prior.get("benchmark", {})
            keys = ("experiment_sha256", "model_id", "revision", "checkpoint", "stage", "modes", "packet_count")
            if any(old.get(k) != benchmark.get(k) for k in keys): raise ValueError(f"existing checkpoint settings differ: {path}")
            if old.get("complete"): raise FileExistsError(f"completed benchmark already exists: {path}")
            rows = [row for model in prior.get("models", []) for row in model.get("rows", [])]
            probes = {model.get("mode"): model.get("cold_start_probe") for model in prior.get("models", [])
                      if model.get("cold_start_probe") is not None}
            benchmark["created_at"] = old["created_at"]
            benchmark["parameter_counts"] = old.get("parameter_counts", {})
        keys = {(r["packet_id"], r["seed"], r["repeat"], r["mode"]) for r in rows}
        # Keep one mode resident for its complete packet pass, then switch once.
        for mode in selected_modes:
            for seed_index, seed in enumerate(seeds):
                for packet_index, packet in enumerate(packets):
                    for repeat in range(args.repeats):
                        key = (packet["id"], seed, repeat, mode)
                        if key in keys: continue
                        request = {"messages": contract.packet_messages(packet), "mode": mode,
                                   "seed": seed, "max_new_tokens": args.max_tokens}
                        mode_config = {**config, "merge_adapter": mode == "tuned"}
                        result = json.loads(engine.analyze(json.dumps(mode_config), json.dumps(request, ensure_ascii=False)))
                        if result.get("parameter_counts") is not None:
                            benchmark["parameter_counts"][mode] = result["parameter_counts"]
                        row = contract.score_row(packet, result)
                        row.update({"seed": seed, "repeat": repeat, "mode": mode, "cohort": packet["cohort"],
                                    "serving_variant": result.get("serving_variant", variants[mode]),
                                    "parameter_counts": result.get("parameter_counts", benchmark["parameter_counts"].get(mode))})
                        if mode not in probes:
                            probes[mode] = {"mode": mode, "packet_id": packet["id"], "packet_sha256": row["packet_sha256"],
                                "raw_text": result["raw_text"], "correctness": row["correctness"],
                                "serving_variant": result.get("serving_variant", variants[mode]),
                                "parameter_counts": result.get("parameter_counts"), "timing": {k: result.get(k) for k in
                                ("latency_ms", "ttft_ms", "cold_start_ms", "input_tokens", "output_tokens", "truncated", "model_reloaded", "reload_reason")}}
                        rows.append(row); keys.add(key)
                        _save_checkpoint(path, benchmark, rows, packet_by_id, probes)
        benchmark["complete"] = True
        _save_checkpoint(path, benchmark, rows, packet_by_id, probes)
        outputs.append(str(path))
    return {"outputs": outputs, "packet_count": len(packets), "model_count": len(model_ids)}


def run_general_panel(engine, panel_path: Path, output_path: Path, config: dict, mode="tuned", max_tokens=256):
    """Capture native panel generations in the format consumed by score_panel.py."""
    if mode not in ("base", "tuned"):
        raise ValueError("general mode must be base or tuned")
    raw = panel_path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [row.get("id") for row in records]
    if not records or any(not isinstance(x, str) for x in ids) or len(ids) != len(set(ids)):
        raise ValueError("general panel must be nonempty JSONL with unique string IDs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    mode_config = {**config, "merge_adapter": mode == "tuned"}
    with tmp.open("w", encoding="utf-8") as handle:
        for row in records:
            request = {"messages": contract.packet_messages({"messages": row["messages"]}), "mode": mode, "seed": 42, "max_new_tokens": max_tokens}
            result = json.loads(engine.analyze(json.dumps(mode_config), json.dumps(request, ensure_ascii=False)))
            handle.write(json.dumps({"id": row["id"], "category": row.get("category"), "text": result["raw_text"],
                "generated_tokens": result["output_tokens"], "terminated": not result["truncated"],
                "seconds": result["generation_ms"] / 1000}, ensure_ascii=False) + "\n")
            handle.flush()
    tmp.replace(output_path)
    generated_sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    manifest = {"schema": "babel.general-panel-generations/1", "model_id": config["model_id"],
        "model_revision": config["model_revision"], "checkpoint": config.get("checkpoint"),
        "stage": config["stage"], "mode": mode, "merge_adapter": mode == "tuned", "seed": 42,
        "max_new_tokens": max_tokens, "panel_sha256": hashlib.sha256(raw).hexdigest(),
        "row_ids_sha256": hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "generations_sha256": generated_sha256, "rows": len(records), "output": str(output_path)}
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", default=str(HERE / "evaluation_v2/packets.json"))
    parser.add_argument("--runtime", default=str(HERE / "runtime-candidate-v5.json"))
    parser.add_argument("--adapter-root", default="/mnt/halo")
    parser.add_argument("--checkpoint", help="audited checkpoint identity path; defaults to v5 identity")
    parser.add_argument("--output", help="one-model output path; supports {model} and {modes}")
    parser.add_argument("--output-dir", default=str(HERE / "results-brev"))
    parser.add_argument("--model-ids", default=",".join(x[0] for x in MODEL_SPECS))
    parser.add_argument("--modes", default="base,tuned")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--general-panel", help="optional existing 100-row capability panel JSONL")
    parser.add_argument("--general-output", help="output JSONL for --general-panel")
    parser.add_argument("--general-mode", choices=("base", "tuned"), default="tuned")
    parser.add_argument("--general-only", action="store_true", help="run only --general-panel")
    args = parser.parse_args()
    if args.general_panel:
        if not args.general_output: parser.error("--general-output is required with --general-panel")
        doc = json.loads(Path(args.runtime).read_text(encoding="utf-8"))
        config = {**doc, "checkpoint": args.checkpoint or doc["checkpoint"], "stage": "trained",
                  "merge_adapter": args.general_mode == "tuned"}
        engine = runtime.InferenceEngine(args.adapter_root)
        panel_result = run_general_panel(engine, Path(args.general_panel), Path(args.general_output), config,
                                         mode=args.general_mode)
        result = {"general_panel": panel_result}
        if not args.general_only:
            result.update(run(args))
    elif args.general_only:
        parser.error("--general-only requires --general-panel")
    else:
        result = run(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
