import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import bench_contract as contract
import brev_benchmark as benchmark
import brev_runtime as runtime


def packet(pid="p1"):
    return {"id": pid, "cohort": "observed", "messages": [
        {"role": "system", "content": "system"}, {"role": "user", "content": "PI1a evidence"}],
        "gold": {"vectors": {v: "unknown" for v in contract.VECTORS}, "decision": "caution",
                 "supporting_indicators": {v: [] for v in contract.VECTORS}}}


def _args(tmp_path, packets_file, runtime_file, **values):
    defaults = dict(packets=str(packets_file), runtime=str(runtime_file), adapter_root=str(tmp_path),
        checkpoint="/recovery/candidate/adapter/checkpoint-200", output=str(tmp_path / "result.json"),
        output_dir=str(tmp_path), model_ids=runtime.BABEL_ID, modes="base,tuned", seeds="42",
        repeats=1, max_tokens=8, selected_models=[])
    defaults.update(values)
    return SimpleNamespace(**defaults)


def _fixture_files(tmp_path):
    adapter = tmp_path / "recovery/candidate/adapter/checkpoint-200"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    packets_file = tmp_path / "packets.json"
    packets_file.write_text(json.dumps({"schema": "babel.packet-bench/1", "packets": [packet()]}))
    runtime_file = Path(__file__).parent / "runtime-candidate-v5.json"
    return packets_file, runtime_file


class FakeEngine:
    def __init__(self): self.calls = []
    def analyze(self, config_json, request_json):
        config, request = json.loads(config_json), json.loads(request_json)
        self.calls.append((config, request))
        return json.dumps({"raw_text": "{}", "latency_ms": 2.0, "generation_ms": 1.5, "ttft_ms": 0.5,
            "cold_start_ms": 0.0, "input_tokens": 12, "output_tokens": 1, "truncated": False, "model_reloaded": False,
            "serving_variant": "peft_merged" if request["mode"] == "tuned" else "base", "parameter_counts": None})


def test_benchmark_uses_frozen_scorer_hashes_and_writes_incremental_schema(tmp_path):
    packets_file, runtime_file = _fixture_files(tmp_path)
    engine = FakeEngine()
    args = _args(tmp_path, packets_file, runtime_file)
    result = benchmark.run(args, engine)
    saved = json.loads(Path(result["outputs"][0]).read_text())
    exp = saved["benchmark"]["experiment"]
    assert result["packet_count"] == 1
    assert saved["benchmark"]["schema"] == "babel.packet-bench-results/1"
    assert exp["scorer_sha256"] == hashlib.sha256(Path(contract.__file__).read_bytes()).hexdigest()
    assert exp["packet_file_sha256"] == hashlib.sha256(packets_file.read_bytes()).hexdigest()
    assert saved["benchmark"]["complete"] is True
    assert {m["mode"] for m in saved["models"]} == {"base", "tuned"}
    assert all(m["runs"] and m["rows"] for m in saved["models"])
    assert len(engine.calls) == 2  # the first scored request doubles as each mode's cold-load probe


def test_benchmark_preserves_candidate_as_unqualified_and_rejects_changed_identity(tmp_path):
    packets_file, runtime_file = _fixture_files(tmp_path)
    engine = FakeEngine()
    benchmark.run(_args(tmp_path, packets_file, runtime_file), engine)
    assert json.loads(runtime_file.read_text())["selection_status"].startswith("NOT_QUALIFIED")
    changed = tmp_path / "changed.json"
    doc = json.loads(runtime_file.read_text()); doc["model_revision"] = "latest"
    changed.write_text(json.dumps(doc))
    try:
        benchmark.run(_args(tmp_path, packets_file, changed, output=str(tmp_path / "other.json")), FakeEngine())
    except ValueError as exc:
        assert "identity" in str(exc)
    else:
        raise AssertionError("changed candidate pin must not be benchmarked")


def test_frozen_v2_packet_set_loads_without_editing_or_relabeling():
    frozen = Path(__file__).parent / "evaluation_v2/packets.json"
    doc, packets = benchmark.load_packets(frozen)
    assert doc["schema"] == "babel.packet-bench/1"
    assert len(packets) == 40


def test_general_panel_generation_path_keeps_ids_and_hashes_input(tmp_path):
    panel = tmp_path / "panel.jsonl"
    source_rows = [
        {"id": "g1", "category": "math", "messages": [{"role": "user", "content": "hello"}]},
        {"id": "g2", "category": "writing", "messages": [{"role": "user", "content": "goodbye"}]},
    ]
    panel.write_text("".join(json.dumps(row) + "\n" for row in source_rows))
    cfg = {"model_id": runtime.BABEL_ID, "model_revision": runtime.MODEL_SPECS[runtime.BABEL_ID][0],
           "checkpoint": "/recovery/v5/checkpoint-200", "stage": "trained"}
    outputs, engines = {}, {}
    for mode in ("base", "tuned"):
        engine = FakeEngine(); engines[mode] = engine
        outputs[mode] = tmp_path / f"{mode}.jsonl"
        result = benchmark.run_general_panel(engine, panel, outputs[mode], cfg, mode=mode)
        generated = [json.loads(line) for line in outputs[mode].read_text().splitlines()]
        metadata = json.loads(outputs[mode].with_suffix(".jsonl.manifest.json").read_text())
        assert [row["id"] for row in generated] == [row["id"] for row in source_rows]
        assert result["panel_sha256"] == hashlib.sha256(panel.read_bytes()).hexdigest()
        assert result["row_ids_sha256"] == hashlib.sha256(json.dumps(["g1", "g2"], separators=(",", ":")).encode()).hexdigest()
        assert result["generations_sha256"] == hashlib.sha256(outputs[mode].read_bytes()).hexdigest()
        assert metadata["mode"] == mode and metadata["model_id"] == runtime.BABEL_ID
        assert metadata["checkpoint"] == cfg["checkpoint"]
        assert all(row["text"] == "{}" and "seconds" in row for row in generated)
        assert all(call[1]["seed"] == 42 and call[1]["mode"] == mode for call in engine.calls)
        assert all(call[0]["merge_adapter"] is (mode == "tuned") for call in engine.calls)
    assert engines["base"].calls[0][1]["mode"] != engines["tuned"].calls[0][1]["mode"]


def test_all_four_roles_default_modes_orchestrate_babel_pair_and_base_only_peers(tmp_path):
    packets_file, runtime_file = _fixture_files(tmp_path)
    ids = [item[0] for item in benchmark.MODEL_SPECS]
    args = _args(tmp_path, packets_file, runtime_file, model_ids=",".join(ids), modes="base,tuned",
                 output=None, output_dir=str(tmp_path))
    engine = FakeEngine()
    result = benchmark.run(args, engine)
    assert result["model_count"] == 3
    roles = [(config["model_id"], request["mode"], config["merge_adapter"])
             for config, request in engine.calls]
    assert roles == [
        (runtime.BABEL_ID, "base", False), (runtime.BABEL_ID, "tuned", True),
        ("Qwen/Qwen3.5-35B-A3B", "base", False),
        ("Qwen/Qwen3-30B-A3B-Instruct-2507", "base", False),
    ]


def test_peer_only_tuned_benchmark_is_rejected(tmp_path):
    packets_file, runtime_file = _fixture_files(tmp_path)
    args = _args(tmp_path, packets_file, runtime_file, model_ids="Qwen/Qwen3.5-35B-A3B", modes="tuned")
    try:
        benchmark.run(args, FakeEngine())
    except ValueError as exc:
        assert "only for the Qwen3.6" in str(exc)
    else:
        raise AssertionError("peer-only tuned benchmark must be rejected")
