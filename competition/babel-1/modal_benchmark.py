"""Same-packet base/tuned Modal benchmark. Does not publish or deploy an endpoint."""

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

MODEL_SPECS = (
    ("Qwen/Qwen3.6-35B-A3B", "345d467b117d1fd5eda9b879a5988de9ae5f47a7", True),
    ("Qwen/Qwen3.5-35B-A3B", "2508b2437e382c605eb0fc52b83f5545960f6b4a", False),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507", "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe", False),
)


def _pool_config(model_id: str, config: dict, mode: str) -> tuple[dict, bool]:
    merge_adapter = model_id == MODEL_SPECS[0][0] and mode == "tuned"
    return {**config, "merge_adapter": merge_adapter}, merge_adapter


def _serving_variant(model_id: str, mode: str) -> str:
    if model_id != MODEL_SPECS[0][0]:
        return "peer_base"
    return "peft_merged" if mode == "tuned" else "base"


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
        if [message["role"] for message in messages] != ["system", "user"]:
            raise ValueError(f"packet {pid} must contain exactly one system and one user message")
        if packet.get("cohort") not in ("observed", "synthetic"):
            raise ValueError(f"packet {pid} needs observed or synthetic cohort")
        gold = packet.get("gold")
        if not isinstance(gold, dict) or gold.get("decision") not in contract.DECISIONS:
            raise ValueError(f"packet {pid} has invalid decision gold")
        contract.read_gold(gold, pid)
    return obj, obj["packets"]


def invoke(service, config: dict, messages: list[dict], mode: str, seed: int, max_tokens: int, *, force_reload=False) -> dict:
    request = {"messages": messages, "mode": mode, "seed": seed, "max_new_tokens": max_tokens}
    if force_reload:
        request["force_reload"] = True
    started = time.perf_counter()
    returned = service.analyze.remote(json.dumps(config), json.dumps(request, ensure_ascii=False))
    round_trip_ms = (time.perf_counter() - started) * 1000
    result = json.loads(returned)
    if not isinstance(result, dict) or "raw_text" not in result:
        raise RuntimeError("Modal inference returned an invalid result envelope")
    result["client_round_trip_ms"] = round_trip_ms
    return result


def _cohort_summaries(rows: list[dict], packets_by_id: dict) -> dict:
    groups = {"all": rows, "observed": [], "synthetic": []}
    for row in rows:
        groups[packets_by_id[row["packet_id"]]["cohort"]].append(row)
    return {name: contract.summarize_rows(group) for name, group in groups.items()}


def _save_checkpoint(path: Path, benchmark: dict, model_rows: list[dict], packet_by_id: dict, cold_probe) -> dict:
    models = []
    for mode in benchmark["modes"]:
        rows = [row for row in model_rows if row["mode"] == mode]
        cohorts = _cohort_summaries(rows, packet_by_id)
        models.append({
            "id": f"{benchmark['model_id']}:{mode}", "model_id": benchmark["model_id"],
            "revision": benchmark["revision"], "mode": mode, "checkpoint": benchmark["checkpoint"],
            "stage": benchmark["stage"], "hardware": "B200",
            "backend": "Halo 1.3.0 / pinned blackwell-1.3.0 image",
            "attention_backend": "flash_attention_2", "dtype": "bfloat16",
            "serving_variant": benchmark.get("serving_variants", {}).get(mode),
            "parameter_counts": benchmark.get("parameter_counts", {}).get(mode),
            "chat_template": "native nonthinking", "packet_sha256": benchmark["packet_file_sha256"],
            "metrics": cohorts["all"], "by_cohort": {k: v for k, v in cohorts.items() if k != "all"},
            "cold_start_probe": cold_probe.get(mode) if isinstance(cold_probe, dict) else cold_probe, "rows": rows,
        })
    run_index = {}
    for row in model_rows:
        key = (row["packet_id"], row["seed"], row["repeat"])
        pair = run_index.setdefault(key, {"packet_id": row["packet_id"], "packet_sha256": row["packet_sha256"],
                                         "seed": row["seed"], "repeat": row["repeat"], "cohort": row["cohort"], "outputs": {}})
        pair["outputs"][row["mode"]] = {"raw_text": row["raw_text"], "prediction": row["prediction"],
                                        "correctness": row["correctness"], "timing": row["timing"],
                                        "serving_variant": row.get("serving_variant"),
                                        "parameter_counts": row.get("parameter_counts"),
                                        "truncated": row["truncated"]}
    for model in models:
        model["runs"] = [pair for pair in run_index.values() if model["mode"] in pair["outputs"]]
    output = {"benchmark": benchmark, "models": models}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return output


def _parse_csv(value: str, allowed: list[str], name: str) -> list[str]:
    selected = [part.strip() for part in value.split(",") if part.strip()]
    if not selected or len(selected) != len(set(selected)) or any(item not in allowed for item in selected):
        raise ValueError(f"{name} must be a comma-separated subset of: {', '.join(allowed)}")
    return selected


def _output_path(args, model_id: str, modes: list[str]) -> Path:
    slug = model_id.replace("/", "-").replace(".", "-")
    mode_slug = "+".join(modes)
    if args.output:
        path = Path(args.output)
        if len(args.selected_models) == 1 and "{model}" not in str(path) and "{modes}" not in str(path):
            return path
        name = path.name.replace("{model}", slug).replace("{modes}", mode_slug)
        if name == path.name:
            name = f"{path.stem}-{slug}-{mode_slug}{path.suffix or '.json'}"
        return path.with_name(name)
    return Path(args.output_dir) / f"benchmark-{slug}-{mode_slug}.json"


def run(args) -> dict:
    packet_doc, packets = load_packets(Path(args.packets))
    seeds = [int(x) for x in args.seeds.split(",")]
    if len(seeds) != len(set(seeds)) or not seeds or any(s < 0 or s > 2**32 - 1 for s in seeds):
        raise ValueError("--seeds must be unique comma-separated 32-bit unsigned integers")
    if args.repeats < 1 or not 1 <= args.max_tokens <= 768:
        raise ValueError("repeats and token budget must be positive; max tokens cannot exceed 768")
    model_ids = _parse_csv(args.model_ids, [spec[0] for spec in MODEL_SPECS], "--model-ids")
    modes = _parse_csv(args.modes, ["base", "tuned"], "--modes")
    args.selected_models = model_ids
    if not Path(args.runtime).is_file() and "Qwen/Qwen3.6-35B-A3B" in model_ids:
        raise ValueError("runtime.json is required for the BABEL model; peer-only jobs do not require it")
    runtime_doc = json.loads(Path(args.runtime).read_text(encoding="utf-8")) if Path(args.runtime).is_file() else {}
    configs = runtime_doc.get("models", runtime_doc) if isinstance(runtime_doc, dict) else {}
    packet_file_sha256 = hashlib.sha256(Path(args.packets).read_bytes()).hexdigest()
    experiment = {"packet_schema": packet_doc["schema"], "packet_file_sha256": packet_file_sha256,
                  "seeds": seeds, "repeats_per_seed": args.repeats, "max_new_tokens": args.max_tokens,
                  "greedy": True, "hardware": "B200", "backend": "Halo 1.3.0 / pinned blackwell-1.3.0 image",
                  "attention_backend": "flash_attention_2", "dtype": "bfloat16", "chat_template": "native nonthinking",
                  "scorer_sha256": hashlib.sha256(Path(contract.__file__).read_bytes()).hexdigest(),
                  "vector_classification": contract.VECTOR_CLASSIFICATION,
                  "timing_notes": "TTFT synchronizes at the first completed prefill/logit step. Generation and service latency synchronize CUDA at boundaries. The startup probe records any cold load but never forces a reload. client_round_trip_ms includes Modal dispatch and network; warm summaries exclude the startup probe and all rows marked model_reloaded."}
    import modal

    packets_by_id = {p["id"]: p for p in packets}
    completed = []
    for model_id in model_ids:
        model_id, revision, has_adapter = next(spec for spec in MODEL_SPECS if spec[0] == model_id)
        selected_modes = list(modes)
        if "tuned" in selected_modes and not has_adapter:
            raise ValueError(f"tuned mode is not available for peer model {model_id}")
        config = configs.get(model_id, {}) if isinstance(configs, dict) else {}
        if model_id == MODEL_SPECS[0][0] and not config and isinstance(runtime_doc, dict) and runtime_doc.get("model_id") == model_id:
            config = runtime_doc
        if not config and not has_adapter:
            config = {"model_id": model_id, "model_revision": revision, "stage": "peer"}
        if has_adapter and (not config or not config.get("checkpoint")):
            raise ValueError(f"checkpoint missing for {model_id}; refusing fallback")
        if config.get("model_id", model_id) != model_id or config.get("model_revision", revision) != revision:
            raise ValueError(f"runtime model pin mismatch for {model_id}")
        if has_adapter and config.get("stage") not in ("smoke", "trained"):
            raise ValueError(f"runtime stage missing for {model_id}")
        if not has_adapter and (config.get("stage") != "peer" or config.get("checkpoint")):
            raise ValueError(f"peer runtime must identify stage=peer and omit checkpoint: {model_id}")
        checkpoint = config.get("checkpoint", "").removeprefix("halo-runs:")
        config = {**config, "model_id": model_id, "model_revision": revision, "checkpoint": checkpoint}
        serving_variants = {mode: _serving_variant(model_id, mode) for mode in selected_modes}
        model_experiment = {**experiment, "model_id": model_id, "serving_variants": serving_variants}
        experiment_sha256 = hashlib.sha256(json.dumps(model_experiment, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        output_path = _output_path(args, model_id, selected_modes)
        benchmark = {"schema": "babel.packet-bench-results/1", "created_at": datetime.now(timezone.utc).isoformat(),
                     "complete": False, "final_comparison": False,
                     "comparison_status": "trained_pending_parent_merge" if has_adapter and config.get("stage") == "trained" else "smoke_preliminary" if has_adapter else "peer_baseline_pending_parent_merge",
                     "experiment": model_experiment, "experiment_sha256": experiment_sha256,
                     "packet_file_sha256": packet_file_sha256,
                     "model_id": model_id, "revision": revision, "checkpoint": checkpoint or "base-model",
                     "stage": config.get("stage"), "modes": selected_modes, "packet_count": len(packets),
                     "serving_variants": serving_variants, "parameter_counts": {}}
        model_rows = []
        if output_path.exists():
            prior = json.loads(output_path.read_text(encoding="utf-8"))
            prior_bench = prior.get("benchmark", {})
            immutable_keys = ("experiment_sha256", "model_id", "revision", "checkpoint", "stage", "modes", "packet_count")
            if any(prior_bench.get(key) != benchmark.get(key) for key in immutable_keys):
                raise ValueError(f"existing checkpoint settings differ: {output_path}")
            if prior_bench.get("complete"):
                raise FileExistsError(f"completed benchmark already exists: {output_path}")
            model_rows = [row for model in prior.get("models", []) for row in model.get("rows", [])]
            benchmark["created_at"] = prior_bench["created_at"]
            benchmark["parameter_counts"] = prior_bench.get("parameter_counts", {})
        row_keys = {(r["packet_id"], r["seed"], r["repeat"], r["mode"]) for r in model_rows}
        services = {}

        def service_for(mode):
            mode_config, merge_adapter = _pool_config(model_id, config, mode)
            if mode not in services:
                services[mode] = (modal.Cls.from_name("babel1-live-model", "ModelService")(
                    model_id=model_id, model_revision=revision, checkpoint=checkpoint,
                    merge_adapter=merge_adapter), mode_config)
            return services[mode]

        probes = {}
        for probe_mode in selected_modes:
            service, probe_config = service_for(probe_mode)
            cold_probe = invoke(service, probe_config, contract.packet_messages(packets[0]), probe_mode, seeds[0], args.max_tokens)
            if cold_probe.get("parameter_counts") is not None:
                benchmark["parameter_counts"][probe_mode] = cold_probe["parameter_counts"]
            probe_row = contract.score_row(packets[0], cold_probe)
            probes[probe_mode] = {
                "mode": probe_mode, "packet_id": packets[0]["id"], "packet_sha256": probe_row["packet_sha256"],
                "raw_text": cold_probe["raw_text"], "correctness": probe_row["correctness"],
                "serving_variant": cold_probe.get("serving_variant", serving_variants[probe_mode]),
                "parameter_counts": cold_probe.get("parameter_counts"),
                "timing": {k: cold_probe.get(k) for k in ("latency_ms", "ttft_ms", "cold_start_ms", "client_round_trip_ms", "input_tokens", "output_tokens", "truncated", "model_reloaded", "reload_reason")},
            }
        _save_checkpoint(output_path, benchmark, model_rows, packets_by_id, probes)
        for mode in selected_modes:
            warm_service, mode_config = service_for(mode)
            warm_result = invoke(warm_service, mode_config, contract.packet_messages(packets[0]), mode, seeds[0], args.max_tokens)
            if warm_result.get("parameter_counts") is not None:
                benchmark["parameter_counts"][mode] = warm_result["parameter_counts"]
        for seed_index, seed in enumerate(seeds):
            for packet_index, packet in enumerate(packets):
                messages = contract.packet_messages(packet)
                digest = contract.message_sha256(messages)
                for repeat in range(args.repeats):
                    order = selected_modes if len(selected_modes) == 1 or (seed_index + packet_index + repeat) % 2 == 0 else list(reversed(selected_modes))
                    for mode in order:
                        key = (packet["id"], seed, repeat, mode)
                        if key in row_keys:
                            continue
                        mode_service, mode_config = service_for(mode)
                        result = invoke(mode_service, mode_config, messages, mode, seed, args.max_tokens)
                        scored = contract.score_row(packet, result)
                        scored.update({"seed": seed, "repeat": repeat, "mode": mode, "cohort": packet["cohort"]})
                        scored["serving_variant"] = result.get("serving_variant", serving_variants[mode])
                        scored["parameter_counts"] = result.get("parameter_counts", benchmark["parameter_counts"].get(mode))
                        model_rows.append(scored)
                        row_keys.add(key)
                        _save_checkpoint(output_path, benchmark, model_rows, packets_by_id, probes)
        benchmark["complete"] = True
        _save_checkpoint(output_path, benchmark, model_rows, packets_by_id, probes)
        completed.append(str(output_path))
    return {"outputs": completed, "packet_count": len(packets), "model_count": len(model_ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", default=str(HERE / "evaluation/packets.json"))
    parser.add_argument("--runtime", default=str(HERE / "runtime.json"))
    parser.add_argument("--output", help="single-model output path; supports {model} and {modes} placeholders")
    parser.add_argument("--output-dir", default=str(HERE / "results"))
    parser.add_argument("--model-ids", default=",".join(spec[0] for spec in MODEL_SPECS))
    parser.add_argument("--modes", default="base", help="comma-separated base,tuned (tuned only exists for BABEL)")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=768)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    result = run(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
