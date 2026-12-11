import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import hosted_benchmark as hb
import bench_contract


def packet():
    vectors = {v: {"status": "assessed", "p_low": 0.1, "p_high": 0.2, "indicators": []}
               for v in bench_contract.VECTORS}
    return {"id": "p1", "cohort": "observed", "gold_origin": "weak_policy",
            "selection_origin": "fixed", "messages": [{"role": "system", "content": "Exact π prompt"},
            {"role": "user", "content": "PI1 original body  "}],
            "gold": {"vectors": {v: "negative" for v in bench_contract.VECTORS}, "decision": "go"}}


def envelope(model):
    content = json.dumps({**{v: {"status": "assessed", "p_low": 0.0, "p_high": 0.1, "indicators": []}
                          for v in bench_contract.VECTORS}, "decision": "go"})
    message = {"role": "assistant", "content": content, "reasoning_content": "internal"}
    return {"id": "resp-1", "model": model, "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 23, "completion_tokens_details": {"reasoning_tokens": 4}}}


def write_packets(path, rows=None):
    path.write_text(json.dumps({"schema": "babel.packet-bench/1", "stage": "development_only",
                                "packets": rows or [packet()]}), encoding="utf-8")


def test_cli_preserves_prompt_and_writes_durable_scored_capture(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets)
    out = tmp_path / "out"
    seen = []

    class Proc:
        returncode = 0
        stdout = json.dumps(envelope("openai/gpt-oss-120b"))
        stderr = ""

    def run(cmd, **kwargs):
        seen.append((cmd, kwargs))
        return Proc()

    monkeypatch.setattr(hb.subprocess, "run", run)
    assert hb.main(["--packets", str(packets), "--out", str(out), "--model", "openai/gpt-oss-120b"]) == 0
    cmd, call = seen[0]
    payload = json.loads(call["input"])
    assert cmd == ["baseten", "model-api", "predict", "--profile", "babel-credit-check", "--file", "-", "--output", "json"]
    assert payload["messages"] == packet()["messages"]
    assert payload["temperature"] == 0 and payload["seed"] == 42 and payload["max_tokens"] == 768
    assert payload["reasoning_effort"] == "low"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    capture = json.loads((out / "captures.jsonl").read_text().splitlines()[0])
    assert capture["response"] == envelope("openai/gpt-oss-120b")
    row = json.loads((out / "rows.jsonl").read_text().splitlines()[0])
    assert row["raw_text"] == capture["response"]["choices"][0]["message"]["content"]
    assert row["reasoning_content"] == "internal" and row["timing"]["client_round_trip_ms"] >= 0
    assert row["timing"]["generation_ms"] is None and row["timing"]["ttft_ms"] is None
    assert json.loads((out / "summary.json").read_text())["groups"]["cohort:observed"]["n"] == 1


def test_glm_thinking_request_is_opt_in_and_protocol_hash_is_immutable(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets)
    out = tmp_path / "out"
    seen = []

    def run(cmd, **kwargs):
        seen.append(json.loads(kwargs["input"]))
        return type("P", (), {"returncode": 0, "stdout": json.dumps(envelope("zai-org/GLM-5.4")), "stderr": ""})()

    monkeypatch.setattr(hb.subprocess, "run", run)
    args = ["--packets", str(packets), "--out", str(out), "--model", "zai-org/GLM-5.4"]
    assert hb.main(args) == 0
    assert "chat_template_kwargs" not in seen[0]
    assert hb.main(["--packets", str(packets), "--out", str(tmp_path / "opt-in"), "--model", "zai-org/GLM-5.4",
                    "--disable-thinking"]) == 0
    assert seen[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert hb.main(args + ["--disable-thinking"]) == 2


def test_truncation_and_empty_content_are_preserved_as_invalid_scored_rows():
    response = envelope("zai-org/GLM-5.4")
    response["choices"][0].update(message={"role": "assistant", "content": "", "reasoning_content": "why"}, finish_reason="length")
    result = hb.response_result(response, 9.5)
    row = bench_contract.score_row(packet(), result)
    assert result["raw_text"] == "" and result["reasoning_content"] == "why"
    assert result["truncated"] is True
    assert row["correctness"]["schema_valid"] is False
    assert row["timing"]["client_round_trip_ms"] == 9.5


def test_credit_cap_reserves_before_retry_and_stops_on_credit_error(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets)
    out = tmp_path / "out"
    calls = []

    def run(*args, **kwargs):
        calls.append(1)
        return type("P", (), {"returncode": 1, "stdout": "", "stderr": "402 insufficient credits"})()

    monkeypatch.setattr(hb.subprocess, "run", run)
    assert hb.main(["--packets", str(packets), "--out", str(out), "--model", "openai/gpt-oss-120b",
                    "--credit-cap-usd", "0.001"]) == 1
    assert len(calls) == 1
    assert json.loads((out / "manifest.json").read_text())["status"] == "partial"
    assert json.loads((out / "summary.json").read_text())["status"] == "partial"
    cap_out = tmp_path / "cap"
    assert hb.main(["--packets", str(packets), "--out", str(cap_out), "--model", "openai/gpt-oss-120b",
                    "--credit-cap-usd", "0.0000000001"]) == 1
    assert len(calls) == 1


def test_only_retries_transient_errors_twice_and_limits_initial_calls(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets, [packet(), {**packet(), "id": "p2"}])
    calls = []

    def run(*args, **kwargs):
        calls.append(1)
        return type("P", (), {"returncode": 1, "stdout": "", "stderr": "503 service unavailable"})()

    monkeypatch.setattr(hb.subprocess, "run", run)
    monkeypatch.setattr(hb.time, "sleep", lambda _: None)
    assert hb.main(["--packets", str(packets), "--out", str(tmp_path / "out"), "--model", "openai/gpt-oss-120b",
                    "--max-calls", "1"]) == 1
    assert len(calls) == 1


def test_transient_retry_count_is_limited_to_two(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets)
    calls = []

    def run(*args, **kwargs):
        calls.append(1)
        return type("P", (), {"returncode": 1, "stdout": "", "stderr": "503 unavailable"})()

    monkeypatch.setattr(hb.subprocess, "run", run)
    monkeypatch.setattr(hb.time, "sleep", lambda _: None)
    assert hb.main(["--packets", str(packets), "--out", str(tmp_path / "out"), "--model", "zai-org/GLM-5.4",
                    "--credit-cap-usd", "0.1"]) == 1
    assert len(calls) == 3


def test_subprocess_timeouts_are_captured_and_retried(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets)
    calls = []

    def run(*args, **kwargs):
        calls.append(1)
        raise hb.subprocess.TimeoutExpired(args[0], 180, output=b"partial", stderr=b"waiting")

    monkeypatch.setattr(hb.subprocess, "run", run)
    monkeypatch.setattr(hb.time, "sleep", lambda _: None)
    out = tmp_path / "out"
    assert hb.main(["--packets", str(packets), "--out", str(out), "--model", "zai-org/GLM-5.4",
                    "--credit-cap-usd", "0.1"]) == 1
    assert len(calls) == 3
    captures = [json.loads(line) for line in (out / "captures.jsonl").read_text().splitlines()]
    assert len(captures) == 3
    assert captures[0]["transport"] == {"timeout": True, "stdout": "partial", "stderr": "waiting"}


def test_manifest_refuses_changed_packet_hash_on_resume(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets)
    out = tmp_path / "out"
    monkeypatch.setattr(hb.subprocess, "run", lambda *a, **k: type("P", (), {
        "returncode": 0, "stdout": json.dumps(envelope("openai/gpt-oss-120b")), "stderr": ""})())
    args = ["--packets", str(packets), "--out", str(out), "--model", "openai/gpt-oss-120b"]
    assert hb.main(args) == 0
    original_manifest = (out / "manifest.json").read_bytes()
    write_packets(packets, [{**packet(), "messages": [{"role": "system", "content": "changed"}]}])
    assert hb.main(args) == 2
    assert (out / "manifest.json").read_bytes() == original_manifest


def test_rejects_foreign_served_model_without_counting_a_completed_row(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets)
    out = tmp_path / "out"
    monkeypatch.setattr(hb.subprocess, "run", lambda *a, **k: type("P", (), {
        "returncode": 0, "stdout": json.dumps(envelope("zai-org/GLM-5.4")), "stderr": ""})())
    assert hb.main(["--packets", str(packets), "--out", str(out),
                    "--model", "openai/gpt-oss-120b"]) == 1
    assert not (out / "rows.jsonl").exists()
    assert json.loads((out / "captures.jsonl").read_text())["response"]["model"] == "zai-org/GLM-5.4"


def test_cli_summarizes_each_model_separately_and_pins_scorer(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets)
    out = tmp_path / "out"
    def run(*a, **kwargs):
        model = json.loads(kwargs["input"])["model"]
        response = envelope(model)
        if model == "zai-org/GLM-5.4":
            response["choices"][0]["message"]["content"] = "not valid JSON"
        return type("P", (), {"returncode": 0, "stdout": json.dumps(response), "stderr": ""})()
    monkeypatch.setattr(hb.subprocess, "run", run)
    assert hb.main(["--packets", str(packets), "--out", str(out),
                    "--model", "openai/gpt-oss-120b", "--model", "zai-org/GLM-5.4"]) == 0
    groups = json.loads((out / "summary.json").read_text())["groups"]
    assert groups["model:openai/gpt-oss-120b"]["schema_valid_rate"] == 1
    assert groups["model:zai-org/GLM-5.4"]["schema_valid_rate"] == 0
    protocol = json.loads((out / "manifest.json").read_text())["protocol"]
    assert len(protocol["scorer_sha256"]) == 64


@pytest.mark.parametrize("model,prices", [
    ("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B", {"input": 0.20, "output": 0.50}),
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017", {"input": 0.30, "output": 1.20}),
])
def test_additional_references_preserve_packets_and_disable_thinking(tmp_path, monkeypatch, model, prices):
    packets = tmp_path / "packets.json"
    write_packets(packets, [packet(), {**packet(), "id": "p2"}])
    seen = []
    expected_served = ("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
                       if model.startswith("nvidia/") else model)

    def invoke(requested, payload, profile):
        seen.append(payload)
        return envelope(expected_served), {"returncode": 0}, 1.0

    monkeypatch.setattr(hb, "_invoke", invoke)
    monkeypatch.setattr(hb.time, "sleep", lambda _: None)
    out = tmp_path / "out"
    assert hb.main(["--packets", str(packets), "--out", str(out), "--model", model,
                    "--disable-thinking", "--credit-cap-usd", "0.1"]) == 0
    assert hb.MODEL_PRICES[model] == prices
    assert len(seen) == 2
    assert seen[0]["messages"] == packet()["messages"]
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[0]["max_tokens"] == 768
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["reserved_usd"] <= 0.1
    assert len(manifest["completed_keys"]) == 2
    assert manifest["protocol"]["served_models"][model] == expected_served
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert all(row["model"] == model and row["model_returned"] == expected_served for row in rows)


def test_nemotron_refuses_any_variant_except_declared_nvfp4(tmp_path, monkeypatch):
    packets = tmp_path / "packets.json"
    write_packets(packets)
    requested = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B"
    monkeypatch.setattr(hb, "_invoke", lambda *a: (envelope(requested), {"returncode": 0}, 1.0))
    out = tmp_path / "out"
    assert hb.main(["--packets", str(packets), "--out", str(out), "--model", requested]) == 1
    assert not (out / "rows.jsonl").exists()

