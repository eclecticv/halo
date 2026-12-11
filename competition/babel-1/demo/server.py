"""Loopback-only demo API for the locally tunneled inference runtime."""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import threading
import uuid
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
RUNTIME_PATH = PROJECT / os.environ.get("BABEL_RUNTIME_PATH", "runtime-candidate-v5.json")
INFERENCE_URL = os.environ.get("BABEL_INFERENCE_URL", "")
EXAMPLES_PATH = ROOT / "examples.json"
PACKETS_PATH = PROJECT / "evaluation" / "packets.json"
RESULTS_PATH = PROJECT / "results" / "benchmark-results.json"
MAX_BODY = 64 * 1024
MAX_EVIDENCE_CHARS = 46_000
MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
MODEL_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
_call_lock = threading.Lock()


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


_http = build_opener(_NoRedirect())
EXPECTED_BENCHMARK_ROLES = {
    ("Qwen/Qwen3.6-35B-A3B", "base"),
    ("Qwen/Qwen3.6-35B-A3B", "tuned"),
    ("Qwen/Qwen3.5-35B-A3B", "base"),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507", "base"),
}
sys.path.insert(0, str(PROJECT))
import bench_contract


def _default_packets_path() -> Path:
    v2 = PROJECT / "evaluation_v2" / "packets.json"
    return v2 if v2.is_file() else PACKETS_PATH


@lru_cache(maxsize=2)
def load_packet_data(path: Path | None = None) -> tuple[str, dict[str, dict]]:
    path = path or _default_packets_path()
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "babel.packet-bench/1" or not isinstance(document.get("packets"), list):
        raise ValueError("evaluation packets do not match babel.packet-bench/1")
    prompts, packets = set(), {}
    for packet in document["packets"]:
        messages = packet.get("messages")
        if not isinstance(messages, list) or len(messages) != 2 or [m.get("role") for m in messages] != ["system", "user"]:
            raise ValueError("every evaluation packet must have one system and one user message")
        if any(not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("packet messages must have string content")
        prompts.add(messages[0]["content"])
        if packet.get("id") in packets:
            raise ValueError("evaluation packet IDs must be unique")
        packets[packet["id"]] = packet
    if len(prompts) != 1:
        raise ValueError("evaluation packets must use one consistent system prompt")
    return next(iter(prompts)), packets


def _runtime_system_prompt() -> str | None:
    try:
        config = json.loads(RUNTIME_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    prompt = config.get("system_prompt") if isinstance(config, dict) else None
    if prompt is not None and (not isinstance(prompt, str) or not prompt):
        raise ValueError("runtime system_prompt must be a nonempty string")
    return prompt


def read_runtime(path: Path | None = None) -> dict:
    path = path or RUNTIME_PATH
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"ready": False, "model_id": MODEL_ID, "checkpoint": "", "stage": "unconfigured", "backend": "Brev SSH tunnel"}
    ok = (isinstance(obj, dict) and obj.get("stage") == "trained"
          and obj.get("selection_status") == "QUALIFIED"
          and obj.get("model_id", MODEL_ID) == MODEL_ID
          and obj.get("model_revision", MODEL_REVISION) == MODEL_REVISION
          and isinstance(obj.get("checkpoint"), str) and bool(obj["checkpoint"]))
    model_id = obj.get("model_id", MODEL_ID) if isinstance(obj, dict) else MODEL_ID
    checkpoint = obj.get("checkpoint", "") if isinstance(obj, dict) else ""
    stage = obj.get("selection_status", obj.get("stage", "unconfigured")) if isinstance(obj, dict) else "unconfigured"
    return {"ready": bool(ok), "model_id": model_id, "checkpoint": checkpoint, "stage": stage,
            "backend": "Brev SSH tunnel"}


def _configured_inference_url() -> str | None:
    try:
        parsed = urlsplit(INFERENCE_URL)
        valid = (parsed.scheme == "http" and parsed.hostname == "127.0.0.1" and parsed.port is not None
                 and parsed.path == "/analyze" and not parsed.query and not parsed.fragment and not parsed.username)
    except ValueError:
        return None
    if not valid:
        return None
    return INFERENCE_URL


def _open_http(request: Request, timeout: int):
    return _http.open(request, timeout=timeout)


def _runtime_health(runtime: dict) -> dict:
    url = _configured_inference_url()
    status = {**runtime, "ready": False}
    if not runtime.get("ready"):
        return status
    if url is None:
        status["stage"] = "paused"
        return status
    try:
        origin = url.rsplit("/analyze", 1)[0]
        with _open_http(Request(origin + "/health", headers={"Accept": "application/json"}), timeout=2) as response:
            health = json.loads(response.read(16_384))
        identity = (all(isinstance(health.get(key), str) and health[key] for key in
                        ("model_id", "model_revision", "checkpoint"))
                    and health["model_id"] == runtime["model_id"]
                    and health["model_revision"] == MODEL_REVISION
                    and health["checkpoint"] == runtime["checkpoint"])
        status["ready"] = health.get("ready") is True and identity
        if not status["ready"]:
            status["stage"] = "paused" if health.get("ready") is not True else "identity_mismatch"
    except Exception:
        status["stage"] = "paused"
    return status


def public_examples(path: Path | None = None, supplemental_path: Path | None = None) -> dict:
    if path is None:
        v2 = ROOT / "examples-v2.json"
        path = v2 if v2.is_file() else ROOT / "examples.json"
    if supplemental_path is None:
        supplemental_path = path.parent / "training_graph_examples.json"
    public = []
    seen = set()
    for source in (path, supplemental_path):
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            if source == path:
                return {"examples": []}
            continue
        rows = data.get("examples", []) if isinstance(data, dict) else []
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                continue
            if row["id"] in seen:
                raise ValueError(f"duplicate public example ID: {row['id']}")
            seen.add(row["id"])
            public.append({k: v for k, v in row.items() if k not in ("gold", "target", "labels", "expected", "correctness")})
    return {"examples": public}


def read_benchmark(path: Path | None = None) -> tuple[int, dict]:
    pending = {"error": "measured benchmark results are pending"}
    path = path or RESULTS_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 503, pending
    if not isinstance(data, dict) or not isinstance(data.get("benchmark"), dict) or data["benchmark"].get("complete") is not True:
        return 503, pending
    models = data.get("models")
    if not isinstance(models, list) or len(models) != len(EXPECTED_BENCHMARK_ROLES):
        return 503, pending
    if any(not isinstance(row, dict) or not isinstance(row.get("model_id"), str)
           or not isinstance(row.get("mode"), str) for row in models):
        return 503, pending
    roles = {(row["model_id"], row["mode"]) for row in models}
    if roles != EXPECTED_BENCHMARK_ROLES:
        return 503, pending
    return 200, {"benchmark": data["benchmark"], "models": models}


def safe_static_path(raw_path: str) -> Path | None:
    decoded = unquote(urlsplit(raw_path).path)
    if decoded in ("", "/"):
        candidate = ROOT / "index.html"
    else:
        rel = decoded.lstrip("/")
        if not rel or "\\" in rel or any(part in ("", ".", "..") for part in rel.split("/")):
            return None
        # Public static assets only; never expose Python or data/config files.
        if Path(rel).suffix.lower() not in (".html", ".css", ".js", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".woff2"):
            return None
        candidate = ROOT / rel
    try:
        candidate.resolve(strict=True).relative_to(ROOT.resolve())
    except (OSError, ValueError):
        return None
    return candidate if candidate.is_file() else None


def prepare_messages(body: dict, examples: dict | None = None, packet_data=None) -> list[dict[str, str]]:
    packet_prompt, packet_index = packet_data or load_packet_data()
    configured_prompt = _runtime_system_prompt()
    if configured_prompt is not None and configured_prompt != packet_prompt:
        raise ValueError("runtime system_prompt differs from the frozen benchmark prompt")
    evidence = body.get("evidence")
    if body.get("example_id") is not None:
        rows = (examples or public_examples())["examples"]
        found = next((x for x in rows if x.get("id") == body["example_id"]), None)
        if found is None:
            raise ValueError("unknown example_id")
        packet = packet_index.get(body["example_id"])
        example_evidence = found.get("evidence")
        if isinstance(example_evidence, str):
            content = example_evidence
        elif example_evidence is not None:
            content = json.dumps(example_evidence, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        else:
            raise ValueError("selected example has no evidence")
        if packet is not None:
            if content != packet["messages"][1]["content"]:
                raise ValueError("selected example does not match its frozen benchmark packet")
            return [{"role": m["role"], "content": m["content"]} for m in packet["messages"]]
        example_messages = found.get("messages")
        if isinstance(example_messages, list) and len(example_messages) == 2 and [m.get("role") for m in example_messages] == ["system", "user"]:
            if any(not isinstance(m.get("content"), str) for m in example_messages) or example_messages[1]["content"] != content:
                raise ValueError("added example messages do not match its evidence")
            return [{"role": m["role"], "content": m["content"]} for m in example_messages]
        if len(content) > MAX_EVIDENCE_CHARS:
            raise ValueError("evidence exceeds the character limit")
        return [{"role": "system", "content": packet_prompt}, {"role": "user", "content": content}]
    if isinstance(evidence, str):
        content = evidence
    elif evidence is not None:
        content = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    else:
        raise ValueError("provide example_id or evidence")
    if len(content) > MAX_EVIDENCE_CHARS:
        raise ValueError("evidence exceeds the character limit")
    return [{"role": "system", "content": packet_prompt}, {"role": "user", "content": content}]


def _policy_decision(assessment: dict | None) -> str | None:
    if not isinstance(assessment, dict) or not all(isinstance(assessment.get(v), dict) for v in bench_contract.VECTORS):
        return None
    vectors = [assessment[v] for v in bench_contract.VECTORS]
    if any(item.get("status") == "assessed" and item.get("p_low", 0) >= 0.70 for item in vectors):
        return "no_go"
    if any(item.get("status") != "assessed" or item.get("p_high", 0) >= 0.50 for item in vectors):
        return "caution"
    return "go"


def _analyze(body: dict) -> tuple[int, dict]:
    if not isinstance(body, dict):
        return 400, {"error": "request body must be an object"}
    mode = body.get("mode")
    if mode not in ("base", "tuned", "compare"):
        return 400, {"error": "mode must be base, tuned, or compare"}
    seed = body.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        return 400, {"error": "seed must be a 32-bit unsigned integer"}
    try:
        messages = prepare_messages(body)
    except ValueError as exc:
        return 400, {"error": str(exc)}
    runtime = _runtime_health(read_runtime())
    if not runtime["ready"]:
        return 503, {"error": "inference runtime is unavailable or paused", "stage": runtime["stage"]}
    config = json.loads(RUNTIME_PATH.read_text(encoding="utf-8"))
    model_id = config.get("model_id", MODEL_ID)
    model_revision = config.get("model_revision", MODEL_REVISION)
    checkpoint = config.get("checkpoint", "")
    url = _configured_inference_url()
    if url is None:
        return 503, {"error": "inference runtime is unavailable or paused", "stage": "paused"}
    config.update({"model_id": model_id, "model_revision": model_revision, "checkpoint": checkpoint})
    modes = ("base", "tuned") if mode == "compare" else (mode,)
    outputs = {}
    try:
        with _call_lock:
            for selected in modes:
                mode_config = {**config, "merge_adapter": selected == "tuned"}
                request = {"messages": messages, "mode": selected, "max_new_tokens": 768, "seed": seed}
                http_request = Request(url, data=json.dumps({
                    "config_json": json.dumps(mode_config), "request_json": json.dumps(request)
                }).encode("utf-8"), headers={"Content-Type": "application/json", "Accept": "application/json"}, method="POST")
                with _open_http(http_request, timeout=120) as response:
                    result = json.loads(response.read(2_000_000))
                if not isinstance(result, dict) or not isinstance(result.get("raw_text"), str):
                    raise ValueError("runtime returned an invalid response")
                assessment = bench_contract._parse_assessment(result.get("raw_text"))
                outputs[selected] = {"model": runtime["model_id"], "assessment": assessment,
                                     "policy_decision": _policy_decision(assessment),
                                     "raw_text": result["raw_text"], "metrics": {k: result.get(k) for k in ("latency_ms", "generation_ms", "ttft_ms", "input_tokens", "output_tokens", "cold_start_ms")},
                                     "truncated": result.get("truncated", False),
                                     "serving_variant": result.get("serving_variant"),
                                     "parameter_counts": result.get("parameter_counts")}
        return 200, {"request_id": str(uuid.uuid4()), "results": outputs}
    except Exception as exc:
        error = "inference runtime is paused" if isinstance(exc, OSError) else "live inference failed"
        return (503 if isinstance(exc, OSError) else 502), {"request_id": str(uuid.uuid4()), "results": outputs, "error": error}


class Handler(BaseHTTPRequestHandler):
    server_version = "BABELLocalDemo/1"

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def _json(self, status: int, data: dict):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/status":
            return self._json(200, _runtime_health(read_runtime()))
        if path == "/api/examples":
            return self._json(200, public_examples())
        if path == "/api/benchmark":
            status, body = read_benchmark()
            return self._json(status, body)
        target = safe_static_path(self.path)
        if target is None:
            return self._json(404, {"error": "not found"})
        payload = target.read_bytes()
        self.send_response(200)
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript", "image/svg+xml"):
            content_type += "; charset=utf-8"
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/analyze":
            return self._json(404, {"error": "not found"})
        origin = self.headers.get("Origin")
        expected_origin = f"http://{self.server.server_address[0]}:{self.server.server_address[1]}"
        if origin and origin.rstrip("/") != expected_origin:
            return self._json(403, {"error": "request origin is not allowed"})
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"error": "content type must be application/json"})
        length = self.headers.get("Content-Length")
        if not length or not length.isdecimal() or int(length) > MAX_BODY:
            return self._json(413, {"error": "request body missing or too large"})
        try:
            body = json.loads(self.rfile.read(int(length)))
        except (ValueError, UnicodeDecodeError):
            return self._json(400, {"error": "invalid JSON body"})
        status, payload = _analyze(body)
        return self._json(status, payload)

    def log_message(self, fmt, *args):
        # Never log request bodies, which may contain user evidence.
        print("demo", self.address_string(), fmt % args)


def main():
    host = "127.0.0.1"
    port = int(os.environ.get("BABEL_DEMO_PORT", "8767"))
    server = ThreadingHTTPServer((host, port), Handler)
    server.timeout = 2
    print(f"BABEL demo listening at http://{host}:{port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
