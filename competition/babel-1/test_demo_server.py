import json
import sys
from email.message import Message
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "demo"))
import server


def test_examples_remove_gold_and_target_labels(tmp_path):
    path = tmp_path / "examples.json"
    path.write_text(json.dumps({"examples": [{"id": "x", "evidence": "safe", "gold": {"decision": "go"}, "labels": [1]}]}))
    assert server.public_examples(path) == {"examples": [{"id": "x", "evidence": "safe"}]}


def test_static_files_cannot_escape_demo_root_or_expose_code():
    assert server.safe_static_path("/../runtime.json") is None
    assert server.safe_static_path("/%2e%2e/runtime.json") is None
    assert server.safe_static_path("/server.py") is None


def test_request_requires_evidence_and_rejects_oversize():
    for body, expected in (({}, "provide"), ({"evidence": "x" * (server.MAX_EVIDENCE_CHARS + 1)}, "limit")):
        try:
            server.prepare_messages(body)
        except ValueError as exc:
            assert expected in str(exc)
        else:
            raise AssertionError("invalid evidence was accepted")


def test_api_analyze_rejects_invalid_mode_and_seed():
    assert server._analyze({"mode": "execute", "evidence": "x"})[0] == 400
    assert server._analyze({"mode": "base", "evidence": "x", "seed": True})[0] == 400


def test_runtime_defaults_to_candidate_v5_and_reports_unqualified(tmp_path):
    assert server.RUNTIME_PATH.name == "runtime-candidate-v5.json"
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"model_id": server.MODEL_ID, "model_revision": server.MODEL_REVISION,
                                "checkpoint": "/checkpoint", "stage": "trained", "selection_status": "NOT_QUALIFIED"}))
    runtime = server.read_runtime(path)
    assert runtime["ready"] is False
    assert runtime["stage"] == "NOT_QUALIFIED"


def test_read_runtime_resolves_runtime_path_at_call_time(monkeypatch, tmp_path):
    path = tmp_path / "override.json"
    path.write_text(json.dumps({"model_id": server.MODEL_ID, "model_revision": server.MODEL_REVISION,
                                "checkpoint": "/checkpoint", "stage": "trained", "selection_status": "NOT_QUALIFIED"}))
    monkeypatch.setattr(server, "RUNTIME_PATH", path)
    assert server.read_runtime()["stage"] == "NOT_QUALIFIED"


def test_status_does_not_probe_unqualified_model(monkeypatch, tmp_path):
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"model_id": server.MODEL_ID, "model_revision": server.MODEL_REVISION,
                                "checkpoint": "/checkpoint", "stage": "trained", "selection_status": "NOT_QUALIFIED"}))
    monkeypatch.setattr(server, "INFERENCE_URL", "http://127.0.0.1:8788/analyze")
    monkeypatch.setattr(server, "_open_http", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected probe")))
    status = server._runtime_health(server.read_runtime(path))
    assert status["ready"] is False and status["stage"] == "NOT_QUALIFIED"


def test_inference_url_only_allows_loopback_analyze(monkeypatch):
    for value in ("https://127.0.0.1:8788/analyze", "http://example.com:8788/analyze",
                  "http://127.0.0.1:8788/analyze?target=x", "http://127.0.0.1/analyze"):
        monkeypatch.setattr(server, "INFERENCE_URL", value)
        assert server._configured_inference_url() is None


def test_qualified_health_requires_matching_identity(monkeypatch):
    monkeypatch.setattr(server, "INFERENCE_URL", "http://127.0.0.1:8788/analyze")
    runtime = {"ready": True, "model_id": server.MODEL_ID, "checkpoint": "/checkpoint", "stage": "QUALIFIED"}
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, _limit): return json.dumps({"ready": True, "model_id": server.MODEL_ID,
            "model_revision": server.MODEL_REVISION, "checkpoint": "/checkpoint"}).encode()
    calls = []
    def open_health(request, timeout):
        calls.append((request.full_url, timeout))
        return Response()
    monkeypatch.setattr(server, "_open_http", open_health)
    assert server._runtime_health(runtime)["ready"] is True
    assert calls == [("http://127.0.0.1:8788/health", 2)]
    class Mismatch(Response):
        def read(self, _limit): return json.dumps({"ready": True, "model_id": "other"}).encode()
    monkeypatch.setattr(server, "_open_http", lambda *args, **kwargs: Mismatch())
    assert server._runtime_health(runtime)["ready"] is False
    for health in ({"ready": True}, {"ready": True, "model_id": server.MODEL_ID},
                   {"ready": True, "model_id": server.MODEL_ID, "model_revision": server.MODEL_REVISION},
                   {"ready": True, "model_revision": server.MODEL_REVISION, "checkpoint": "/checkpoint"}):
        class MissingIdentity(Response):
            def read(self, _limit): return json.dumps(health).encode()
        monkeypatch.setattr(server, "_open_http", lambda *args, **kwargs: MissingIdentity())
        assert server._runtime_health(runtime)["ready"] is False


def test_analyze_posts_runtime_envelope_and_parses_response(monkeypatch, tmp_path):
    vectors = ("prompt_injection", "influence_network", "phishing", "action_lure", "scam_commerce")
    assessment = {vector: {"status": "not_assessed", "p_low": None, "p_high": None, "indicators": []} for vector in vectors}
    assessment["decision"] = "caution"
    raw = json.dumps(assessment)
    config = {"model_id": server.MODEL_ID, "model_revision": server.MODEL_REVISION, "checkpoint": "/checkpoint",
              "stage": "trained", "selection_status": "QUALIFIED"}
    runtime_file = tmp_path / "runtime.json"
    runtime_file.write_text(json.dumps(config))
    monkeypatch.setattr(server, "RUNTIME_PATH", runtime_file)
    monkeypatch.setattr(server, "INFERENCE_URL", "http://127.0.0.1:8788/analyze")
    monkeypatch.setattr(server, "_runtime_health", lambda runtime: {**runtime, "ready": True})
    monkeypatch.setattr(server, "prepare_messages", lambda body: [{"role": "user", "content": "x"}])
    calls = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, _limit): return json.dumps({"raw_text": raw, "latency_ms": 12, "ttft_ms": 4, "truncated": True}).encode()
    def fake_urlopen(request, timeout):
        calls.append((request.full_url, json.loads(request.data), timeout))
        return Response()
    monkeypatch.setattr(server, "_open_http", fake_urlopen)
    status, response = server._analyze({"mode": "base", "evidence": "x", "seed": 17})
    result = response["results"]["base"]
    assert status == 200 and result["assessment"] == assessment and result["raw_text"] == raw
    assert calls[0][0] == "http://127.0.0.1:8788/analyze"
    assert json.loads(calls[0][1]["config_json"]) == {**config, "merge_adapter": False}
    assert json.loads(calls[0][1]["request_json"]) == {
        "messages": [{"role": "user", "content": "x"}], "mode": "base", "max_new_tokens": 768, "seed": 17}


def test_compare_sends_distinct_adapter_configs_without_mutating_runtime(monkeypatch, tmp_path):
    vectors = ("prompt_injection", "influence_network", "phishing", "action_lure", "scam_commerce")
    assessment = {vector: {"status": "not_assessed", "p_low": None, "p_high": None, "indicators": []} for vector in vectors}
    assessment["decision"] = "caution"
    original = {"model_id": server.MODEL_ID, "model_revision": server.MODEL_REVISION, "checkpoint": "/checkpoint",
                "stage": "trained", "selection_status": "QUALIFIED", "merge_adapter": True}
    runtime_path = tmp_path / "runtime.json"
    runtime_path.write_text(json.dumps(original))
    monkeypatch.setattr(server, "RUNTIME_PATH", runtime_path)
    monkeypatch.setattr(server, "INFERENCE_URL", "http://127.0.0.1:8788/analyze")
    monkeypatch.setattr(server, "_runtime_health", lambda runtime: {**runtime, "ready": True})
    monkeypatch.setattr(server, "prepare_messages", lambda body: [{"role": "user", "content": "same"}])
    sent = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, _limit): return json.dumps({"raw_text": json.dumps(assessment)}).encode()
    def open_runtime(request, timeout):
        sent.append(json.loads(request.data))
        return Response()
    monkeypatch.setattr(server, "_open_http", open_runtime)
    status, _ = server._analyze({"mode": "compare", "evidence": "same"})
    configs = [json.loads(item["config_json"]) for item in sent]
    assert status == 200
    assert [config["merge_adapter"] for config in configs] == [False, True]
    assert json.loads(runtime_path.read_text()) == original
    assert configs[0] == {**original, "merge_adapter": False}
    assert configs[1] == original


def test_unavailable_runtime_returns_503(monkeypatch):
    monkeypatch.setattr(server, "prepare_messages", lambda body: [{"role": "user", "content": "x"}])
    monkeypatch.setattr(server, "_runtime_health", lambda runtime: {"ready": False, "stage": "NOT_QUALIFIED"})
    status, body = server._analyze({"mode": "base", "evidence": "x"})
    assert status == 503 and body["stage"] == "NOT_QUALIFIED"


def test_post_rejects_foreign_origin_and_non_json_before_analysis(monkeypatch):
    monkeypatch.setattr(server, "_analyze", lambda _body: (_ for _ in ()).throw(AssertionError("analysis must not run")))
    class Request:
        path = "/api/analyze"
        server = type("HTTPServer", (), {"server_address": ("127.0.0.1", 8767)})()
        rfile = BytesIO(b"{}")
        def __init__(self, origin, content_type):
            self.headers = Message()
            self.headers["Content-Length"] = "2"
            self.headers["Content-Type"] = content_type
            if origin:
                self.headers["Origin"] = origin
        def _json(self, status, body): return status, body
    assert server.Handler.do_POST(Request("https://attacker.example", "application/json"))[0] == 403
    assert server.Handler.do_POST(Request("http://127.0.0.1:8767", "text/plain"))[0] == 415


def test_policy_decision_is_separate_from_raw_model_decision():
    assessment = {vector: {"status": "assessed", "p_low": 0.0, "p_high": 0.4}
                 for vector in ("prompt_injection", "influence_network", "phishing", "action_lure", "scam_commerce")}
    assessment["prompt_injection"].update(p_low=0.7, p_high=0.9)
    assessment["decision"] = "go"
    assert server._policy_decision(assessment) == "no_go"
    assert assessment["decision"] == "go"
    assessment["prompt_injection"].update(p_low=0.0, p_high=0.5)
    assert server._policy_decision(assessment) == "caution"
    assessment["prompt_injection"].update(p_high=0.49)
    assert server._policy_decision(assessment) == "go"
    assessment["scam_commerce"].update(status="not_assessed", p_low=None, p_high=None)
    assert server._policy_decision(assessment) == "caution"
