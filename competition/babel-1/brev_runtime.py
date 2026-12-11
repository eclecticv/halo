"""Portable local B200 inference runtime for the frozen BABEL benchmark.

Run inside the pinned Halo Blackwell image. This module deliberately has no
provider SDK dependency; the adapter is read from a local mounted directory.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_SPECS = {
    "Qwen/Qwen3.6-35B-A3B": ("345d467b117d1fd5eda9b879a5988de9ae5f47a7", "AutoModelForImageTextToText"),
    "Qwen/Qwen3.5-35B-A3B": ("2508b2437e382c605eb0fc52b83f5545960f6b4a", "AutoModelForImageTextToText"),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": ("0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe", "AutoModelForCausalLM"),
}
BABEL_ID = "Qwen/Qwen3.6-35B-A3B"
MAX_INPUT_CHARS = 48_000
MAX_NEW_TOKENS = 768


def _normalized_checkpoint(value: Any) -> str:
    if isinstance(value, str) and value.startswith("halo-runs:"):
        return value.removeprefix("halo-runs:")
    return value


def resolve_adapter(config: dict, adapter_root: str | Path) -> Path:
    """Map the audited runtime identity's absolute volume path under a local root."""
    checkpoint = _normalized_checkpoint(config.get("checkpoint", ""))
    if not isinstance(checkpoint, str) or not checkpoint.startswith("/") or "\\" in checkpoint:
        raise ValueError("BABEL checkpoint must be an absolute audited volume path")
    parts = checkpoint.split("/")[1:]
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("BABEL checkpoint contains an unsafe path component")
    root = Path(adapter_root).expanduser().resolve()
    result = (root / Path(*parts)).resolve()
    if not result.is_relative_to(root):
        raise ValueError("BABEL checkpoint escapes the configured adapter root")
    return result


def validate_identity(config: dict, mode: str, adapter_root: str | Path) -> tuple[str, str, Path | None]:
    model_id = config.get("model_id")
    if model_id not in MODEL_SPECS:
        raise ValueError("model_id must identify one of the three pinned BABEL models")
    revision, _ = MODEL_SPECS[model_id]
    if config.get("model_revision") != revision:
        raise ValueError("model_revision does not match the frozen BABEL pin")
    if model_id == BABEL_ID:
        if config.get("stage") not in ("trained", "smoke") or mode not in ("base", "tuned"):
            raise ValueError("BABEL runtime requires stage smoke/trained and mode base/tuned")
        merge_adapter = config.get("merge_adapter")
        if not isinstance(merge_adapter, bool) or merge_adapter != (mode == "tuned"):
            raise ValueError("merge_adapter must be true only for tuned mode and false for base mode")
        adapter = resolve_adapter(config, adapter_root)
        if not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"required adapter file is missing: {adapter / 'adapter_model.safetensors'}")
        return model_id, revision, adapter if mode == "tuned" else None
    if config.get("stage") != "peer" or config.get("checkpoint") or mode != "base" or config.get("merge_adapter") is not False:
        raise ValueError("peer models accept stage=peer, no checkpoint, and base mode only")
    return model_id, revision, None


def exact_identity(config: dict, mode: str, adapter_root: str | Path) -> dict:
    model_id, revision, adapter = validate_identity(config, mode, adapter_root)
    return {"model_id": model_id, "model_revision": revision, "stage": config["stage"],
            "checkpoint": _normalized_checkpoint(config.get("checkpoint")) or None,
            "mode": mode, "merge_adapter": adapter is not None}


def _parameter_count(model, predicate=lambda _name, _parameter: True) -> int:
    return sum(p.numel() for name, p in model.named_parameters() if predicate(name, p))


def _require_b200(torch_module) -> str:
    if not torch_module.cuda.is_available():
        raise RuntimeError("runtime requires an available NVIDIA B200 GPU")
    name = torch_module.cuda.get_device_name(0)
    if "b200" not in name.lower():
        raise RuntimeError(f"runtime metadata requires B200, detected {name!r}")
    return name


def _merge_adapter(model, peft_model, adapter_dir: Path) -> tuple[Any, int]:
    adapted = peft_model.from_pretrained(model, str(adapter_dir), is_trainable=False)
    count = _parameter_count(adapted, lambda name, _p: "lora_" in name.lower())
    return adapted.merge_and_unload(safe_merge=True), count


class InferenceEngine:
    """One serialized model slot; loading and CUDA work are guarded by one lock."""

    def __init__(self, adapter_root: str | Path | None = None):
        self.adapter_root = Path(adapter_root or os.environ.get("BABEL_ADAPTER_ROOT", ".")).expanduser()
        self._lock = threading.RLock()
        self._model = self._tokenizer = None
        self._identity = None
        self._counts = None
        self._variant = None
        self._gpu_name = None

    def health(self) -> dict:
        with self._lock:
            ident = self._identity
            ready = bool(self._model is not None and ident)
            return {"ready": ready, "model_id": ident["model_id"] if ident else "",
                    "model_revision": ident["model_revision"] if ident else "",
                    "checkpoint": ident["checkpoint"] if ident else "",
                    "mode": ident["mode"] if ident else "",
                    "runtime": {"provider": "local", "image": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
                                "halo": "1.3.0", "hardware": "B200", "gpu_name": self._gpu_name, "dtype": "bfloat16",
                                "attention_backend": "flash_attention_2"}}

    def preload(self, config: dict, mode: str) -> None:
        """Load and verify the configured model before the HTTP server reports ready."""
        with self._lock:
            self._load(config, mode)

    def _load(self, config: dict, mode: str) -> None:
        import torch
        gpu_name = _require_b200(torch)
        import halo  # noqa: F401
        import transformers
        from halo.model_loading.finalization import finalize_loaded_model
        from transformers import AutoTokenizer

        model_id, revision, _adapter = validate_identity(config, mode, self.adapter_root)
        adapter = resolve_adapter(config, self.adapter_root) if model_id == BABEL_ID else None
        merge = model_id == BABEL_ID and mode == "tuned"
        identity = exact_identity(config, mode, self.adapter_root)
        key = identity
        if self._identity == key and self._model is not None:
            return
        self._model = self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tokenizer_source = str(adapter) if model_id == BABEL_ID else model_id
        local_only = False  # Base weights are downloaded normally when absent from cache.
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, revision=revision, local_files_only=local_only)
        if model_id == BABEL_ID and "set enable_thinking = false" not in tokenizer.get_chat_template():
            raise ValueError("checkpoint chat template is not the audited native nonthinking template")
        model_cls = getattr(transformers, MODEL_SPECS[model_id][1])
        model = model_cls.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16,
                                          device_map={"": 0}, attn_implementation="flash_attention_2",
                                          local_files_only=False)
        finalize_loaded_model(model)
        base_count, adapter_count = _parameter_count(model), 0
        if merge:
            from peft import PeftModel
            model, adapter_count = _merge_adapter(model, PeftModel, adapter)
        model.eval()
        self._counts = {"base": base_count, "adapter": adapter_count, "loaded": _parameter_count(model)}
        self._variant = "peft_merged" if merge else ("base" if model_id == BABEL_ID else "peer_base")
        self._gpu_name = gpu_name
        self._model, self._tokenizer, self._identity = model, tokenizer, identity

    def analyze(self, config_json: str, request_json: str) -> str:
        import torch
        from transformers import LogitsProcessor

        config, request = json.loads(config_json), json.loads(request_json)
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
            or not isinstance(m.get("content"), str) for m in messages
        ):
            raise ValueError("messages must be a nonempty list of role/content strings")
        if sum(len(m["content"]) for m in messages) > MAX_INPUT_CHARS:
            raise ValueError("evidence exceeds the input character limit")
        mode = request.get("mode")
        validate_identity(config, mode, self.adapter_root)
        force_reload = request.get("force_reload", False)
        if not isinstance(force_reload, bool):
            raise ValueError("force_reload must be a boolean")
        limit = request.get("max_new_tokens", MAX_NEW_TOKENS)
        seed = request.get("seed", 42)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_NEW_TOKENS:
            raise ValueError(f"max_new_tokens must be an integer from 1 to {MAX_NEW_TOKENS}")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed must be a 32-bit unsigned integer")
        started = time.perf_counter()
        with self._lock:
            if force_reload:
                self._model = self._tokenizer = self._identity = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            identity = exact_identity(config, mode, self.adapter_root)
            cold = self._model is None or self._identity != identity
            load_started = time.perf_counter()
            self._load(config, mode)
            torch.cuda.synchronize()
            cold_ms = (time.perf_counter() - load_started) * 1000 if cold else 0.0
            rendered = self._tokenizer.apply_chat_template(messages, tokenize=False,
                        add_generation_prompt=True, enable_thinking=False)
            inputs = self._tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
            eos_ids = {int(self._tokenizer.eos_token_id)} if self._tokenizer.eos_token_id is not None else set()
            im_end_id = self._tokenizer.convert_tokens_to_ids("<|im_end|>")
            if im_end_id is not None and im_end_id != self._tokenizer.unk_token_id:
                eos_ids.add(int(im_end_id))
            if not eos_ids:
                raise ValueError("tokenizer has no recognized native end-of-turn token")
            pad_id = self._tokenizer.pad_token_id or self._tokenizer.eos_token_id or next(iter(eos_ids))
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            decode_started = time.perf_counter()

            class FirstTokenTimer(LogitsProcessor):
                def __init__(self): self.first = None
                def __call__(self, input_ids, scores):
                    if self.first is None:
                        torch.cuda.synchronize()
                        self.first = time.perf_counter()
                    return scores

            timer = FirstTokenTimer()
            with torch.inference_mode():
                generated = self._model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                    use_cache=True, eos_token_id=sorted(eos_ids), pad_token_id=pad_id, logits_processor=[timer])
            torch.cuda.synchronize()
            ended = time.perf_counter()
            tokens = generated[0, inputs["input_ids"].shape[1]:]
            raw = self._tokenizer.decode(tokens, skip_special_tokens=True).strip()
            return json.dumps({"mode": mode, "raw_text": raw, "latency_ms": (ended-started)*1000,
                "generation_ms": (ended-decode_started)*1000, "ttft_ms": ((timer.first or ended)-decode_started)*1000,
                "cold_start_ms": cold_ms, "input_tokens": int(inputs["input_ids"].shape[1]),
                "model_reloaded": cold, "reload_reason": ("forced_probe" if force_reload else "model_identity_change") if cold else None,
                "output_tokens": int(tokens.numel()), "truncated": not (tokens.numel() and int(tokens[-1]) in eos_ids),
                "serving_variant": self._variant, "parameter_counts": self._counts},
                ensure_ascii=False, allow_nan=False)


def make_handler(engine: InferenceEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, value: dict):
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path != "/health": self._send(404, {"error": "not found"}); return
            self._send(200, engine.health())
        def do_POST(self):
            if self.path != "/analyze": self._send(404, {"error": "not found"}); return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2_000_000: raise ValueError("request body length is invalid")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or not isinstance(body.get("config_json"), str) or not isinstance(body.get("request_json"), str):
                    raise ValueError("body requires config_json and request_json strings")
                result = json.loads(engine.analyze(body["config_json"], body["request_json"]))
                self._send(200, result)
            except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:
                self._send(500, {"error": f"inference failed: {type(exc).__name__}: {exc}"})
        def log_message(self, _format, *_args): pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--adapter-root", default=os.environ.get("BABEL_ADAPTER_ROOT", "/mnt/halo"))
    parser.add_argument("--runtime", default=str(HERE / "runtime-candidate-v5.json"))
    parser.add_argument("--mode", choices=("base", "tuned"), default="tuned")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("runtime binds to loopback only")
    config = json.loads(Path(args.runtime).read_text(encoding="utf-8"))
    config["merge_adapter"] = args.mode == "tuned"
    engine = InferenceEngine(args.adapter_root)
    engine.preload(config, args.mode)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == "__main__":
    main()
