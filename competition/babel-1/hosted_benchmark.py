"""Run a bounded, resumable hosted reference benchmark over frozen packets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_contract as contract

MODEL_PRICES = {
    "openai/gpt-oss-120b": {"input": 0.10, "output": 0.50},
    "zai-org/GLM-5.4": {"input": 1.40, "output": 4.40},
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B": {"input": 0.20, "output": 0.50},
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"input": 0.30, "output": 1.20},
}
SERVED_MODEL_IDS = {
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B":
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
}
DEFAULT_PACKETS = HERE / "development_v2" / "packets.json"
RETRY_LIMIT = 2


class BenchmarkError(Exception):
    """A fatal benchmark or protocol condition."""


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_packets(path: Path) -> tuple[dict, list[dict], str]:
    raw = path.read_bytes()
    document = json.loads(raw)
    if (not isinstance(document, dict) or document.get("schema") != "babel.packet-bench/1"
            or not isinstance(document.get("packets"), list) or not document["packets"]):
        raise ValueError("packet file must use babel.packet-bench/1 and contain packets")
    ids: set[str] = set()
    for packet in document["packets"]:
        if not isinstance(packet, dict) or not isinstance(packet.get("id"), str) or not packet["id"] or packet["id"] in ids:
            raise ValueError("packet IDs must be unique nonempty strings")
        ids.add(packet["id"])
        contract.packet_messages(packet)
        gold = packet.get("gold")
        if not isinstance(gold, dict):
            raise ValueError(f"packet {packet['id']} has no gold record")
        contract.read_gold(gold, packet["id"])
    return document, document["packets"], hashlib.sha256(raw).hexdigest()


def _protocol(args: argparse.Namespace, packet_sha: str, packets: list[dict]) -> dict:
    return {
        "packets_sha256": packet_sha,
        "scorer_sha256": hashlib.sha256(Path(contract.__file__).read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "packet_ids": [p["id"] for p in packets],
        "profile": args.profile,
        "models": args.model,
        "served_models": {model: SERVED_MODEL_IDS.get(model, model) for model in args.model},
        "seeds": args.seed_values,
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0,
        "credit_cap_usd": args.credit_cap_usd,
        "disable_thinking": args.disable_thinking,
        "protocol": "baseten-model-api-openai-json-v1",
        "comparison": "HOSTED REFERENCE diagnostic; not same-hardware speedup or independently final",
    }


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _estimated_input_tokens(messages: list[dict]) -> int:
    return max(len(contract.message_bytes(messages)) + 512, 1)


def _cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price = MODEL_PRICES[model]
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000


def response_result(response: dict, round_trip_ms: float) -> dict:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Baseten response has no first choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("Baseten response choice has no message")
    content = message.get("content")
    raw_text = content if isinstance(content, str) else ""
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    result = {
        "raw_text": raw_text,
        "reasoning_content": message.get("reasoning_content"),
        "model": response.get("model"),
        "response_id": response.get("id"),
        "finish_reason": choice.get("finish_reason"),
        "usage": usage,
        "truncated": choice.get("finish_reason") == "length",
        "client_round_trip_ms": round_trip_ms,
        "input_tokens": prompt_tokens if isinstance(prompt_tokens, int) else None,
        "output_tokens": completion_tokens if isinstance(completion_tokens, int) else None,
        "generation_ms": None,
        "ttft_ms": None,
    }
    return result


def _request(model: str, messages: list[dict], seed: int, args: argparse.Namespace) -> dict:
    payload = {"model": model, "messages": messages, "max_tokens": args.max_new_tokens,
               "temperature": 0, "seed": seed}
    if model == "openai/gpt-oss-120b":
        payload["reasoning_effort"] = "low"
    if model in {"zai-org/GLM-5.4", "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B",
                 "deepseek-ai/DeepSeek-V4.1-Flash-1017"} and args.disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _transient(detail: str) -> bool:
    text = detail.lower()
    if any(term in text for term in ("401", "402", "403", "unauthorized", "forbidden", "insufficient credit", "credit balance", "billing")):
        return False
    return any(term in text for term in ("429", "rate limit", "500", "502", "503", "504", "5xx", "timed out", "timeout"))


def _invoke(model: str, payload: dict, profile: str) -> tuple[dict, dict, float]:
    command = ["baseten", "model-api", "predict", "--profile", profile, "--file", "-", "--output", "json"]
    started = time.monotonic()
    try:
        completed = subprocess.run(command, input=json.dumps(payload, ensure_ascii=False), text=True,
                                   capture_output=True, timeout=180, check=False)
    except subprocess.TimeoutExpired as exc:
        elapsed = (time.monotonic() - started) * 1000
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return {}, {"timeout": True, "stdout": stdout, "stderr": stderr}, elapsed
    elapsed = (time.monotonic() - started) * 1000
    raw = {"returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr}
    if completed.returncode:
        return {}, raw, elapsed
    try:
        response = json.loads(completed.stdout)
    except (ValueError, TypeError) as exc:
        raise BenchmarkError(f"Baseten returned invalid JSON: {exc}") from exc
    if not isinstance(response, dict):
        raise BenchmarkError("Baseten response must be a JSON object")
    return response, raw, elapsed


def _summaries(rows: list[dict], packet_map: dict[str, dict]) -> dict:
    groups: dict[str, list[dict]] = {"all": rows}
    for row in rows:
        packet = packet_map[row["packet_id"]]
        groups.setdefault(f"model:{row['model']}", []).append(row)
        for field in ("cohort", "gold_origin", "selection_origin"):
            value = str(packet.get(field, "unspecified"))
            groups.setdefault(f"{field}:{value}", []).append(row)
    return {key: contract.summarize_rows(value) for key, value in groups.items()}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=Path, default=DEFAULT_PACKETS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", default="babel-credit-check")
    parser.add_argument("--model", action="append", required=True, choices=tuple(MODEL_PRICES))
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--credit-cap-usd", type=float, default=2.0)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--disable-thinking", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest_ready = False
    try:
        if args.max_new_tokens < 1 or args.credit_cap_usd <= 0 or (args.max_calls is not None and args.max_calls < 1):
            raise ValueError("token, call, and credit limits must be positive")
        try:
            args.seed_values = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        except ValueError as exc:
            raise ValueError("--seeds must be comma-separated integers") from exc
        if not args.seed_values:
            raise ValueError("--seeds must include at least one integer")
        _, packets, packet_sha = _load_packets(args.packets)
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("--limit must be positive")
            packets = packets[:args.limit]
        packets_by_id = {p["id"]: p for p in packets}
        protocol = _protocol(args, packet_sha, packets)
        protocol_sha = hashlib.sha256(_json_bytes(protocol)).hexdigest()
        args.out.mkdir(parents=True, exist_ok=True)
        manifest_path = args.out / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("protocol_sha256") != protocol_sha or manifest.get("protocol") != protocol:
                raise ValueError("output protocol or packet hash differs; refusing resume")
            manifest_ready = True
        else:
            manifest = {"schema": "babel.hosted-reference/1", "created_at": datetime.now(timezone.utc).isoformat(),
                        "protocol": protocol, "protocol_sha256": protocol_sha, "status": "partial",
                        "reserved_usd": 0.0, "completed_keys": []}
            _atomic_json(manifest_path, manifest)
            manifest_ready = True

        captures_path, rows_path = args.out / "captures.jsonl", args.out / "rows.jsonl"
        rows = _read_jsonl(rows_path)
        done = {(r["packet_id"], r["model"], r["seed"]) for r in rows}
        expected = [(p, model, seed) for p in packets for model in args.model for seed in args.seed_values]
        expected_keys = {(p["id"], model, seed) for p, model, seed in expected}
        if len(done) != len(rows) or not done <= expected_keys:
            raise ValueError("rows.jsonl contains duplicate or unexpected packet/model/seed keys")
        rows_validated = True
        reserved = float(manifest.get("reserved_usd", 0))
        attempts_made = 0
        last_call: dict[str, float] = {}
        for packet, model, seed in expected:
            key = (packet["id"], model, seed)
            if key in done:
                continue
            messages = contract.packet_messages(packet)
            estimate_tokens = _estimated_input_tokens(messages)
            estimate_cost = _cost(model, estimate_tokens, args.max_new_tokens)
            success = False
            for attempt in range(RETRY_LIMIT + 1):
                if args.max_calls is not None and attempts_made >= args.max_calls:
                    manifest["status"] = "partial"
                    manifest["reserved_usd"] = reserved
                    _atomic_json(manifest_path, manifest)
                    _atomic_json(args.out / "summary.json", {"status": "partial", "comparison": protocol["comparison"],
                                                               "groups": _summaries(rows, packets_by_id)})
                    return 1
                if reserved + estimate_cost > args.credit_cap_usd:
                    raise BenchmarkError("next attempt would exceed --credit-cap-usd")
                reserved += estimate_cost
                manifest["reserved_usd"] = reserved
                _atomic_json(manifest_path, manifest)
                delay = {"openai/gpt-oss-120b": 60 / 14, "zai-org/GLM-5.4": 60 / 100,
                         "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B": 60 / 100,
                         "deepseek-ai/DeepSeek-V4.1-Flash-1017": 60 / 14}[model]
                elapsed_since = time.monotonic() - last_call.get(model, 0)
                if model in last_call and elapsed_since < delay:
                    time.sleep(delay - elapsed_since)
                started = time.monotonic()
                payload = _request(model, messages, seed, args)
                response, transport, round_trip = _invoke(model, payload, args.profile)
                last_call[model] = started
                attempts_made += 1
                reported_input = response.get("usage", {}).get("prompt_tokens") if isinstance(response.get("usage"), dict) else None
                reported_output = response.get("usage", {}).get("completion_tokens") if isinstance(response.get("usage"), dict) else None
                actual_cost = _cost(model, reported_input, reported_output) if isinstance(reported_input, int) and isinstance(reported_output, int) else estimate_cost
                reserved += max(0.0, actual_cost - estimate_cost)
                capture = {"packet_id": packet["id"], "model_requested": model, "seed": seed, "attempt": attempt + 1,
                           "protocol_sha256": protocol_sha, "packet_sha256": contract.message_sha256(messages),
                           "estimated_input_tokens": estimate_tokens, "reserved_attempt_usd": estimate_cost,
                           "actual_usage_usd": actual_cost if response else None,
                           "transport": transport, "response": response or None}
                if response:
                    _append_jsonl(captures_path, capture)
                    if response.get("model") != protocol["served_models"][model]:
                        raise BenchmarkError("served model identity does not match the declared protocol pin")
                    result = response_result(response, round_trip)
                    result["estimated_input_tokens"] = estimate_tokens
                    row = contract.score_row(packet, result)
                    row.update({"model": model, "model_returned": response.get("model"), "seed": seed,
                                "packet_id": packet["id"], "raw_response": response,
                                "reasoning_content": result["reasoning_content"], "finish_reason": result["finish_reason"],
                                "usage": result["usage"], "timing": {**row["timing"], "client_round_trip_ms": round_trip,
                                                                          "input_tokens": result["input_tokens"],
                                                                          "output_tokens": result["output_tokens"],
                                                                          "generation_ms": None, "ttft_ms": None}})
                    _append_jsonl(rows_path, row)
                    done.add(key)
                    manifest["completed_keys"] = [list(k) for k in sorted(done)]
                    success = True
                    break
                detail = str(transport.get("stderr", "")) + " " + str(transport.get("stdout", ""))
                _append_jsonl(captures_path, {**capture, "error": detail})
                transient = transport.get("timeout") is True or _transient(detail)
                if not transient or attempt >= RETRY_LIMIT:
                    raise BenchmarkError("request failed; see captures.jsonl")
            if not success:
                raise BenchmarkError("request exhausted retries")

        rows = _read_jsonl(rows_path)
        complete = expected_keys <= done
        manifest["status"] = "complete" if complete else "partial"
        manifest["completed_keys"] = [list(k) for k in sorted(done)]
        manifest["reserved_usd"] = reserved
        _atomic_json(manifest_path, manifest)
        _atomic_json(args.out / "summary.json", {"status": manifest["status"], "comparison": protocol["comparison"],
                                                   "groups": _summaries(rows, packets_by_id)})
        return 0 if complete else 1
    except (ValueError, OSError, json.JSONDecodeError, BenchmarkError, subprocess.SubprocessError) as exc:
        if manifest_ready and manifest_path.exists():
            manifest["status"] = "partial"
            manifest["reserved_usd"] = locals().get("reserved", manifest.get("reserved_usd", 0.0))
            manifest["error"] = str(exc)
            _atomic_json(manifest_path, manifest)
            if locals().get("rows_validated", False):
                rows = _read_jsonl(rows_path)
                _atomic_json(args.out / "summary.json", {"status": "partial", "comparison": manifest["protocol"]["comparison"],
                                                           "groups": _summaries(rows, packets_by_id)})
        print(f"hosted benchmark: {exc}", file=sys.stderr)
        return 1 if isinstance(exc, BenchmarkError) else 2


if __name__ == "__main__":
    raise SystemExit(main())
