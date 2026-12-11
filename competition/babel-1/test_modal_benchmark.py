import json
import sys
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bench_contract
import modal_benchmark
import select_checkpoints


def packet(pid="p1", role="user", cohort="observed"):
    return {
        "id": pid,
        "cohort": cohort,
        "messages": [{"role": "system", "content": "system"}, {"role": role, "content": "PI1a evidence"}],
        "gold": {
            "vectors": {vector: "unknown" for vector in bench_contract.VECTORS},
            "decision": "caution",
            "supporting_indicators": {vector: [] for vector in bench_contract.VECTORS},
        },
    }


def test_packet_contract_requires_system_user_and_all_vector_labels(tmp_path):
    target = tmp_path / "packets.json"
    target.write_text(json.dumps({"schema": "babel.packet-bench/1", "packets": [packet()]}))
    _, packets = modal_benchmark.load_packets(target)
    assert packets[0]["id"] == "p1"
    target.write_text(json.dumps({"schema": "babel.packet-bench/1", "packets": [packet(role="assistant")]}))
    try:
        modal_benchmark.load_packets(target)
    except ValueError as exc:
        assert "system and one user" in str(exc)
    else:
        raise AssertionError("assistant content must not be injected into a benchmark packet")


def test_packet_hashes_are_the_exact_message_payload(tmp_path):
    target = tmp_path / "packets.json"
    target.write_text(json.dumps({"schema": "babel.packet-bench/1", "packets": [packet()]}))
    _, packets = modal_benchmark.load_packets(target)
    assert bench_contract.message_sha256(packets[0]["messages"]) == bench_contract.message_sha256(
        [{"role": "system", "content": "system"}, {"role": "user", "content": "PI1a evidence"}])


def test_model_filters_and_output_paths_separate_parallel_jobs(tmp_path):
    ids = [entry[0] for entry in modal_benchmark.MODEL_SPECS]
    assert modal_benchmark._parse_csv(ids[1], ids, "--model-ids") == [ids[1]]
    args = SimpleNamespace(output=None, output_dir=str(tmp_path), selected_models=[ids[1]])
    path = modal_benchmark._output_path(args, ids[1], ["base"])
    assert path.name == "benchmark-Qwen-Qwen3-5-35B-A3B-base.json"


def test_development_selector_selects_checkpoint_with_merged_tuned_pool():
    config = {"checkpoint": "/runs/adapter/checkpoint-200", "merge_adapter": False}
    selected = select_checkpoints.tuned_pool_config(config, 100)
    assert selected == {"checkpoint": "/runs/adapter/checkpoint-100", "merge_adapter": True}
    assert config["checkpoint"].endswith("checkpoint-200")


def test_packet_checkpoint_saves_raw_result_incrementally(tmp_path):
    pkt = packet()
    generated = {"raw_text": "{}", "latency_ms": 4.0, "model_reloaded": False}
    row = bench_contract.score_row(pkt, generated)
    row.update({"seed": 42, "repeat": 0, "mode": "base", "cohort": "observed"})
    benchmark = {"model_id": "Qwen/test", "revision": "abc", "checkpoint": "base-model",
                 "stage": "peer", "modes": ["base"], "packet_file_sha256": "hash"}
    target = tmp_path / "partial.json"
    result = modal_benchmark._save_checkpoint(target, benchmark, [row], {pkt["id"]: pkt}, None)
    saved = json.loads(target.read_text())
    assert saved["models"][0]["rows"][0]["raw_text"] == "{}"
    assert result["benchmark"]["model_id"] == "Qwen/test"


def test_frozen_packet_artifact_loads_and_scores_all_40_packets():
    frozen = Path(__file__).parent / "evaluation" / "packets.json"
    _, packets = modal_benchmark.load_packets(frozen)
    assert len(packets) == 40
    scored = [bench_contract.score_row(pkt, {"raw_text": "{}"}) for pkt in packets]
    assert len(scored) == 40
    assert all(not row["correctness"]["schema_valid"] for row in scored)


def test_run_resolves_first_model_and_reaches_only_mocked_modal_transport(tmp_path, monkeypatch):
    import json
    import types

    pkt = packet()
    pkt["gold"]["vectors"] = {
        vector: {"status": "unknown", "supporting_indicators": []}
        for vector in bench_contract.VECTORS
    }
    packets_file = tmp_path / "packets.json"
    packets_file.write_text(json.dumps({"schema": "babel.packet-bench/1", "packets": [pkt]}))
    model_id, revision, _ = modal_benchmark.MODEL_SPECS[0]
    runtime_file = tmp_path / "runtime.json"
    runtime_file.write_text(json.dumps({"models": {model_id: {
        "model_id": model_id, "model_revision": revision,
        "checkpoint": "halo-runs:mock-checkpoint", "stage": "smoke",
    }}}))
    calls = []

    class Remote:
        def remote(self, config, request):
            calls.append((json.loads(config), json.loads(request)))
            return json.dumps({"raw_text": "{}", "latency_ms": 1, "model_reloaded": False})

    services = {}
    def service_for(merge_adapter):
        return services.setdefault(merge_adapter, types.SimpleNamespace(analyze=Remote()))

    class Cls:
        @classmethod
        def from_name(cls, app, name):
            assert (app, name) == ("babel1-live-model", "ModelService")
            return lambda **kwargs: service_for(kwargs["merge_adapter"])

    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(Cls=Cls))
    args = SimpleNamespace(
        packets=str(packets_file), runtime=str(runtime_file),
        seeds="42", repeats=1, max_tokens=8,
        model_ids=model_id, modes="base,tuned",
        output=str(tmp_path / "result.json"), output_dir=str(tmp_path),
    )
    result = modal_benchmark.run(args)
    assert result["model_count"] == 1
    assert len(services) == 2
    assert len(calls) == 6  # one cold probe and warmup per pool, then both measured mode calls
    assert [request[1]["mode"] for request in calls] == ["base", "tuned", "base", "tuned", "base", "tuned"]
    assert all(request[0]["merge_adapter"] is (request[1]["mode"] == "tuned") for request in calls)
    assert all(request[1]["messages"] == pkt["messages"] and request[1]["seed"] == 42
               and request[1]["max_new_tokens"] == 8 for request in calls)
    saved = json.loads(Path(result["outputs"][0]).read_text())
    experiment = saved["benchmark"]["experiment"]
    assert experiment["scorer_sha256"] == __import__("hashlib").sha256(
        Path(bench_contract.__file__).read_bytes()).hexdigest()
    assert experiment["vector_classification"] == bench_contract.VECTOR_CLASSIFICATION
    variants = {model["mode"]: model["serving_variant"] for model in saved["models"]}
    assert variants == {"base": "base", "tuned": "peft_merged"}
