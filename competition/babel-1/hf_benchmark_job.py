"""Bounded Hugging Face Job worker for the frozen BABEL development benchmark.

The worker is deliberately inference-only. Run it in the pinned Halo Hopper
image on an H200; it does not train, quantize, publish a model, or claim that
the development packets are a fresh final evaluation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import signal
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_contract
try:
    import brev_benchmark as _original_benchmark
except ImportError:  # The pinned Hub bundle carries the scorer contract, not the local driver.
    _original_benchmark = None

MODEL_SPECS = {
    "Qwen/Qwen3.6-35B-A3B": ("345d467b117d1fd5eda9b879a5988de9ae5f47a7", "AutoModelForImageTextToText"),
    "Qwen/Qwen3.5-35B-A3B": ("2508b2437e382c605eb0fc52b83f5545960f6b4a", "AutoModelForImageTextToText"),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": ("0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe", "AutoModelForCausalLM"),
}
BABEL_ID = "Qwen/Qwen3.6-35B-A3B"
if _original_benchmark is not None and _original_benchmark.MODEL_SPECS != tuple(
    (model_id, revision, model_id == BABEL_ID) for model_id, (revision, _loader) in MODEL_SPECS.items()
):
    raise RuntimeError("HF worker model pins differ from the original benchmark driver")
RESULT_SCHEMA = "babel.packet-bench-results/1"
EXPECTED_ADAPTER_SHA256 = "a9f89a52f7b0a00107b260e134cd20466bc9526d2b50fd5f784f2cc77258e39f"
ROLE_MODELS = {
    "tuned": BABEL_ID,
    "base": BABEL_ID,
    "peer35": "Qwen/Qwen3.5-35B-A3B",
    "peer30": "Qwen/Qwen3-30B-A3B-Instruct-2507",
}
MAX_NEW_TOKENS = 768
MIN_FREE_DISK_GIB = 220
MIN_FREE_GPU_GIB = 100


@dataclass(frozen=True)
class Bundle:
    root: Path
    runtime: dict[str, Any]
    packets: list[dict[str, Any]]
    packet_file_sha256: str
    runtime_file_sha256: str
    adapter_sha256: str
    adapter_dir: Path


# Expected count and file hash per frozen set; a different packets.json is refused, never re-scored.
PACKET_SETS = {
    "development": {"count": 44, "sha256": None, "status": "development_reuse_not_fresh_final"},
    "challenge_v1": {"count": 33, "sha256": "27577d6cdd1447117c458b232ef6f60bed706a0327fda1e414adb7c914b18641",
                     "status": "fresh_challenge_v1_frozen_before_outputs"},
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _parse_csv(value: str, allowed: tuple[str, ...], name: str) -> list[str]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values or len(values) != len(set(values)) or any(item not in allowed for item in values):
        raise ValueError(f"{name} must be a unique comma-separated subset of: {', '.join(allowed)}")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-repo", required=True)
    parser.add_argument("--bundle-revision", required=True, help="full immutable 40-character Hub commit SHA")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-wall-seconds", type=int, default=5400)
    parser.add_argument("--roles", default="tuned,base,peer35,peer30")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--attention-backend", choices=("sdpa", "flash_attention_2"), default="sdpa")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="run the first two frozen packets per selected role")
    parser.add_argument("--general-only", action="store_true",
                        help="generate, but do not score, rows from the bundled general/dev.jsonl panel")
    parser.add_argument("--packet-set", choices=tuple(PACKET_SETS), default="development",
                        help="frozen packet set; challenge_v1 is the fresh set frozen before any model output")
    parser.add_argument("--no-upload", action="store_true",
                        help="judge mode: read the public bundle without a token and keep results local")
    parser.add_argument("--run-id", help="optional stable result directory name; defaults to protocol hash")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.bundle_revision):
        parser.error("--bundle-revision must be a full lowercase 40-character commit SHA")
    if not 1 <= args.max_wall_seconds <= 5400:
        parser.error("--max-wall-seconds must be between 1 and 5400")
    if args.batch_size != 1:
        parser.error("only --batch-size 1 is enabled; batched collection requires a verified pilot")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    try:
        args.roles = _parse_csv(args.roles, tuple(ROLE_MODELS), "--roles")
        seed_values = [part.strip() for part in args.seeds.split(",") if part.strip()]
        if not seed_values or len(seed_values) != len(set(seed_values)):
            raise ValueError("--seeds must contain unique unsigned 32-bit integers")
        if any(not re.fullmatch(r"\d+", item) for item in seed_values):
            raise ValueError("--seeds must contain unique unsigned 32-bit integers")
        args.seeds = [int(item) for item in seed_values]
    except ValueError as exc:
        parser.error(str(exc))
    if any(seed < 0 or seed > 2**32 - 1 for seed in args.seeds):
        parser.error("--seeds values must be unsigned 32-bit integers")
    if args.run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", args.run_id):
        parser.error("--run-id must be a simple path component of at most 96 characters")
    return args


def load_bundle(root: str | Path, *, expected_adapter_sha256: str = EXPECTED_ADAPTER_SHA256,
                expected_packet_count: int | None = 44) -> Bundle:
    root = Path(root).resolve()
    runtime_path = root / "runtime.json"
    packet_path = root / "packets.json"
    adapter_dir = root / "adapter"
    adapter_weights = adapter_dir / "adapter_model.safetensors"
    required = (runtime_path, packet_path, adapter_weights, adapter_dir / "adapter_config.json",
                adapter_dir / "tokenizer.json", adapter_dir / "tokenizer_config.json",
                adapter_dir / "chat_template.jinja")
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"bundle is missing required files: {', '.join(missing)}")
    runtime_doc = json.loads(runtime_path.read_text(encoding="utf-8"))
    if runtime_doc.get("model_id") != BABEL_ID:
        raise ValueError("runtime.json model_id does not match the frozen BABEL model")
    expected_revision = MODEL_SPECS[BABEL_ID][0]
    if runtime_doc.get("model_revision") != expected_revision or runtime_doc.get("stage") != "trained":
        raise ValueError("runtime.json must pin the frozen BABEL revision and trained stage")
    if runtime_doc.get("input_version") != "visible-storefront-v5" or runtime_doc.get("candidate_step") != 200:
        raise ValueError("runtime.json must identify the exported v5 step-200 candidate")
    if not isinstance(runtime_doc.get("checkpoint"), str) or not runtime_doc["checkpoint"]:
        raise ValueError("runtime.json must identify the exported v5 checkpoint")
    template = (adapter_dir / "chat_template.jinja").read_text(encoding="utf-8")
    tokenizer_cfg = json.loads((adapter_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    if "enable_thinking = false" not in template or not isinstance(tokenizer_cfg, dict):
        raise ValueError("adapter bundle lacks the audited native nonthinking tokenizer")
    adapter_hash = _sha256(adapter_weights)
    if adapter_hash != expected_adapter_sha256:
        raise ValueError(f"adapter weights SHA-256 mismatch: {adapter_hash}")
    if _original_benchmark is not None:
        _packet_doc, packets = _original_benchmark.load_packets(packet_path)
    else:
        _packet_doc = json.loads(packet_path.read_text(encoding="utf-8"))
        if (_packet_doc.get("schema") != "babel.packet-bench/1"
                or not isinstance(_packet_doc.get("packets"), list) or not _packet_doc["packets"]):
            raise ValueError("packet file must use babel.packet-bench/1 and contain packets")
        seen = set()
        packets = _packet_doc["packets"]
        for packet in packets:
            packet_id = packet.get("id")
            if not isinstance(packet_id, str) or not packet_id or packet_id in seen:
                raise ValueError("packet IDs must be unique nonempty strings")
            seen.add(packet_id)
            messages = bench_contract.packet_messages(packet)
            if [item["role"] for item in messages] != ["system", "user"]:
                raise ValueError(f"packet {packet_id} must contain exactly one system and one user message")
            if packet.get("cohort") not in ("observed", "synthetic", "controlled"):
                raise ValueError(f"packet {packet_id} needs observed, synthetic or controlled cohort")
            gold = packet.get("gold")
            if not isinstance(gold, dict) or gold.get("decision") not in bench_contract.DECISIONS:
                raise ValueError(f"packet {packet_id} has invalid decision gold")
            bench_contract.read_gold(gold, packet_id)
    if expected_packet_count is not None and len(packets) != expected_packet_count:
        raise ValueError(f"frozen packet count must be {expected_packet_count}, got {len(packets)}")
    return Bundle(root, runtime_doc, packets, _sha256(packet_path), _sha256(runtime_path),
                  adapter_hash, adapter_dir)


def make_request(packet: dict[str, Any], *, mode: str, seed: int) -> dict[str, Any]:
    """Keep the frozen message list byte-for-byte in the request envelope."""
    messages = packet.get("messages")
    if not isinstance(messages, list):
        raise ValueError("packet.get('messages') must be a list")
    return {"messages": messages, "mode": mode, "seed": seed, "max_new_tokens": MAX_NEW_TOKENS}


def score_generation(packet: dict[str, Any], output: dict[str, Any], *, mode: str,
                     seed: int, repeat: int, role: str | None = None) -> dict[str, Any]:
    row = bench_contract.score_row(packet, output)
    row.update({"seed": seed, "repeat": repeat, "mode": mode, "cohort": packet["cohort"],
                "role": role or mode,
                "serving_variant": output["serving_variant"],
                "parameter_counts": output.get("parameter_counts"), "hardware": "H200",
                "attention_backend": output.get("attention_backend", "sdpa"), "dtype": "bfloat16"})
    return row


def summarize_role_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(row["cohort"], []).append(row)
    return {"n": len(rows), "by_cohort": {key: bench_contract.summarize_rows(group)
                                             for key, group in groups.items()}}


def write_immutable_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    try:
        with path.open("x", encoding="utf-8") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
    except FileExistsError:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(f"existing immutable run manifest differs: {path}")


def read_matching_manifest(path: str | Path, expected: dict[str, Any]) -> dict[str, Any]:
    existing = json.loads(Path(path).read_text(encoding="utf-8"))
    if existing != expected:
        raise ValueError("existing run manifest does not match this exact protocol and source hash")
    return existing


class ResultStore:
    """Append-only attempt and scored-row logs; only a scored case can resume."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.attempts_path = self.root / "attempts.jsonl"
        self.raw_path = self.root / "raw-generations.jsonl"
        self.scored_path = self.root / "scored-rows.jsonl"

    @staticmethod
    def _append(path: Path, value: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            os.fsync(output.fileno())

    def append_attempt(self, row: dict[str, Any]) -> None:
        self._append(self.attempts_path, row)

    def append_raw(self, row: dict[str, Any]) -> None:
        self._append(self.raw_path, row)

    def append_scored(self, row: dict[str, Any]) -> None:
        self._append(self.scored_path, row)

    def scored_rows(self) -> list[dict[str, Any]]:
        if not self.scored_path.exists():
            return []
        return [json.loads(line) for line in self.scored_path.read_text(encoding="utf-8").splitlines() if line]

    def general_rows(self) -> list[dict[str, Any]]:
        path = self.root / "general-generations.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def append_general(self, row: dict[str, Any]) -> None:
        self._append(self.root / "general-generations.jsonl", row)

    def completed_keys(self) -> set[tuple[str, str, int, int]]:
        return {(row["packet_id"], row.get("role", row["mode"]), row["seed"], row["repeat"])
                for row in self.scored_rows()}


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _free_ram_gib() -> float:
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            key, value, *_ = line.replace(":", "").split()
            values[key] = int(value)
    except (OSError, ValueError):
        return 0.0
    return values.get("MemAvailable", 0) / (1024 * 1024)


def preflight(output_dir: Path) -> dict[str, Any]:
    """Check the worker's declared H200 and download capacity before snapshots."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("HF benchmark worker requires a visible NVIDIA H200 GPU")
    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    if "h200" not in gpu_name.lower():
        raise RuntimeError(f"H200 worker refuses detected GPU {gpu_name!r}; it will not relabel hardware")
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    free_disk = shutil.disk_usage(cache).free / (1024**3)
    if free_disk < MIN_FREE_DISK_GIB:
        raise RuntimeError(f"need at least {MIN_FREE_DISK_GIB} GiB free for the pinned three-model BF16 cache; found {free_disk:.1f} GiB")
    free_ram = _free_ram_gib()
    if free_ram < 128:
        raise RuntimeError(f"need at least 128 GiB available host RAM; found {free_ram:.1f} GiB")
    free_gpu, total_gpu = torch.cuda.mem_get_info(0)
    free_gpu_gib, total_gpu_gib = free_gpu / (1024**3), total_gpu / (1024**3)
    if free_gpu_gib < MIN_FREE_GPU_GIB:
        raise RuntimeError(f"need at least {MIN_FREE_GPU_GIB} GiB free H200 memory; found {free_gpu_gib:.1f} GiB")
    return {"hardware": "H200", "gpu_name": gpu_name, "gpu_total_memory_gib": total_gpu_gib,
            "gpu_free_memory_gib_before_load": free_gpu_gib, "host_ram_available_gib": free_ram,
            "cache_free_disk_gib_before_download": free_disk,
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": _version("transformers"),
            "peft": _version("peft"), "halo": _version("halo")}


class HfNativeEngine:
    """One-model-at-a-time native Transformers/PEFT BF16 inference slot."""

    def __init__(self, bundle: Bundle, attention_backend: str):
        self.bundle = bundle
        self.attention_backend = attention_backend
        self.model = self.tokenizer = self.torch = None
        self.role = None
        self.identity = None
        self.parameter_counts = None
        self.serving_variant = None
        self.gpu_name = None
        self.cold_load_ms = None

    @staticmethod
    def _parameter_count(model, predicate=lambda _name, _parameter: True) -> int:
        return sum(parameter.numel() for name, parameter in model.named_parameters() if predicate(name, parameter))

    def release(self) -> None:
        self.model = self.tokenizer = None
        self.role = self.identity = self.parameter_counts = self.serving_variant = None
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def load_role(self, role: str) -> None:
        import torch
        import halo  # noqa: F401
        import transformers
        from halo.model_loading.finalization import finalize_loaded_model
        from transformers import AutoTokenizer

        started = time.perf_counter()
        self.release()
        gpu_name = torch.cuda.get_device_name(0)
        if "h200" not in gpu_name.lower():
            raise RuntimeError(f"H200 worker refuses detected GPU {gpu_name!r}")
        model_id = ROLE_MODELS[role]
        revision, class_name = MODEL_SPECS[model_id]
        is_babel = model_id == BABEL_ID
        tokenizer_source = str(self.bundle.adapter_dir) if is_babel else model_id
        tokenizer_kwargs = {} if is_babel else {"revision": revision}
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=is_babel, **tokenizer_kwargs)
        chat_template = tokenizer.get_chat_template()
        if is_babel and "enable_thinking = false" not in chat_template:
            raise ValueError("local audited tokenizer is not the v5 nonthinking chat template")
        model_cls = getattr(transformers, class_name)
        model = model_cls.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation=self.attention_backend, local_files_only=False,
        )
        finalize_loaded_model(model)
        base_count = self._parameter_count(model)
        adapter_count = 0
        lora_parameters = []
        if role == "tuned":
            from peft import PeftModel
            adapted = PeftModel.from_pretrained(model, str(self.bundle.adapter_dir), is_trainable=False)
            lora_parameters = [(name, parameter) for name, parameter in adapted.named_parameters()
                               if "lora_" in name.lower()]
            adapter_count = sum(parameter.numel() for _name, parameter in lora_parameters)
            if adapter_count <= 0:
                raise RuntimeError("the pinned v5 adapter loaded with no LoRA tensors")
            model = adapted.merge_and_unload(safe_merge=True)
        model.eval()
        self.torch = torch
        self.model, self.tokenizer = model, tokenizer
        self.role, self.identity, self.gpu_name = role, (model_id, revision), gpu_name
        self.parameter_counts = {"base": base_count, "adapter_lora_parameters": adapter_count,
                                 "adapter_lora_tensor_count": len(lora_parameters) if role == "tuned" else 0,
                                 "loaded_after_merge": self._parameter_count(model)}
        self.serving_variant = "peft_merged" if role == "tuned" else ("base" if is_babel else "peer_base")
        self.cold_load_ms = (time.perf_counter() - started) * 1000

    def analyze(self, request: dict[str, Any], *, cold: bool) -> dict[str, Any]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("load_role must succeed before inference")
        torch = self.torch
        mode = request["mode"]
        if mode != ("tuned" if self.role == "tuned" else "base"):
            raise ValueError("request mode does not match the currently loaded role")
        started = time.perf_counter()
        rendered = self.tokenizer.apply_chat_template(
            request["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
        eos_ids = {int(self.tokenizer.eos_token_id)} if self.tokenizer.eos_token_id is not None else set()
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if im_end_id is not None and im_end_id != self.tokenizer.unk_token_id:
            eos_ids.add(int(im_end_id))
        if not eos_ids:
            raise ValueError("native tokenizer has no recognized end-of-turn token")
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id or next(iter(eos_ids))
        torch.manual_seed(request["seed"])
        torch.cuda.manual_seed_all(request["seed"])
        torch.cuda.synchronize()
        generation_started = time.perf_counter()
        from transformers import LogitsProcessor

        class FirstTokenTimer(LogitsProcessor):
            def __init__(self):
                self.first = None

            def __call__(self, input_ids, scores):
                if self.first is None:
                    torch.cuda.synchronize()
                    self.first = time.perf_counter()
                return scores

        token_timer = FirstTokenTimer()
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                eos_token_id=sorted(eos_ids), pad_token_id=pad_id, logits_processor=[token_timer],
            )
        torch.cuda.synchronize()
        ended = time.perf_counter()
        tokens = generated[0, inputs["input_ids"].shape[1]:]
        raw_text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return {"raw_text": raw_text, "latency_ms": (ended - started) * 1000,
                "generation_ms": (ended - generation_started) * 1000,
                "ttft_ms": ((token_timer.first or ended) - generation_started) * 1000,
                "cold_start_ms": self.cold_load_ms if cold else 0.0,
                "input_tokens": int(inputs["input_ids"].shape[1]), "output_tokens": int(tokens.numel()),
                "truncated": not (tokens.numel() and int(tokens[-1]) in eos_ids),
                "model_reloaded": cold, "reload_reason": "role_change" if cold else None,
                "serving_variant": self.serving_variant, "parameter_counts": self.parameter_counts,
                "attention_backend": self.attention_backend, "hardware": "H200", "gpu_name": self.gpu_name}


def _download_bundle(repo_id: str, revision: str, destination: Path) -> Path:
    token = os.environ.get("HF_TOKEN") or None  # None reads a public bundle anonymously
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        repo_id=repo_id, repo_type="model", revision=revision, token=token,
        local_dir=str(destination), allow_patterns=["runtime.json", "packets.json", "code/*",
                                                    "adapter/*", "general/dev.jsonl"],
    ))


def _protocol(args: argparse.Namespace, bundle: Bundle, packet_limit: int | None,
              general_panel_sha256: str | None = None,
              general_ids: list[str] | None = None) -> dict[str, Any]:
    source_hashes = {
        "worker": _sha256(Path(__file__).resolve()),
        "contract": _sha256(Path(bench_contract.__file__).resolve()),
        "adapter_config": _sha256(bundle.adapter_dir / "adapter_config.json"),
        "tokenizer_json": _sha256(bundle.adapter_dir / "tokenizer.json"),
        "tokenizer_config": _sha256(bundle.adapter_dir / "tokenizer_config.json"),
        "chat_template": _sha256(bundle.adapter_dir / "chat_template.jinja"),
    }
    selected = bundle.packets[:packet_limit] if packet_limit else bundle.packets
    return {
        "schema": RESULT_SCHEMA, "bundle_repo": args.bundle_repo, "bundle_revision": args.bundle_revision,
        "runtime": bundle.runtime, "runtime_file_sha256": bundle.runtime_file_sha256,
        "packet_file_sha256": bundle.packet_file_sha256, "packet_count": len(bundle.packets),
        "selected_packet_ids": [packet["id"] for packet in selected], "adapter_sha256": bundle.adapter_sha256,
        "model_specs": {role: {"model_id": ROLE_MODELS[role], "revision": MODEL_SPECS[ROLE_MODELS[role]][0]}
                        for role in args.roles},
        "packet_set": getattr(args, "packet_set", "development"), "roles": args.roles, "seeds": args.seeds, "repeats": args.repeats,
        "max_new_tokens": MAX_NEW_TOKENS, "attention_backend": args.attention_backend,
        "batch_size": args.batch_size, "smoke": args.smoke, "general_only": args.general_only,
        "general_panel_sha256": general_panel_sha256, "general_ids": general_ids or [],
        "source_sha256": source_hashes,
    }


def _new_attempt_id() -> str:
    return uuid.uuid4().hex


def _result_document(protocol: dict[str, Any], environment: dict[str, Any], store: ResultStore,
                     *, complete: bool, error: str | None = None) -> dict[str, Any]:
    rows = store.scored_rows()
    models = []
    for role in protocol["roles"]:
        model_id = ROLE_MODELS[role]
        role_rows = [row for row in rows if row.get("role", row["mode"]) == role]
        groups = {"all": role_rows}
        for row in role_rows:
            groups.setdefault(row["cohort"], []).append(row)
        mode = "tuned" if role == "tuned" else "base"
        runs = []
        for row in role_rows:
            runs.append({"packet_id": row["packet_id"], "packet_sha256": row["packet_sha256"],
                         "seed": row["seed"], "repeat": row["repeat"], "cohort": row["cohort"],
                         "outputs": {mode: {"raw_text": row["raw_text"], "prediction": row["prediction"],
                                            "correctness": row["correctness"], "timing": row["timing"],
                                            "serving_variant": row["serving_variant"],
                                            "parameter_counts": row.get("parameter_counts"),
                                            "truncated": row["truncated"]}}})
        cold_probe = next(({"mode": mode, "packet_id": row["packet_id"], "packet_sha256": row["packet_sha256"],
                            "raw_text": row["raw_text"], "correctness": row["correctness"],
                            "serving_variant": row["serving_variant"],
                            "parameter_counts": row.get("parameter_counts"), "timing": row["timing"]}
                           for row in role_rows if row["timing"].get("model_reloaded")), None)
        models.append({"id": f"{model_id}:{role}", "role": role, "model_id": model_id,
                       "revision": MODEL_SPECS[model_id][0], "mode": mode,
                       "checkpoint": protocol["runtime"].get("checkpoint") if model_id == BABEL_ID else "base-model",
                       "stage": "trained" if model_id == BABEL_ID else "peer",
                       "hardware": environment["hardware"], "gpu_name": environment["gpu_name"],
                       "backend": os.environ.get("BABEL_JOB_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0") + "; native Transformers/PEFT",
                       "attention_backend": protocol["attention_backend"], "dtype": "bfloat16",
                       "serving_variant": "peft_merged" if role == "tuned" else ("base" if role == "base" else "peer_base"),
                       "parameter_counts": next((r.get("parameter_counts") for r in role_rows if r.get("parameter_counts")), None),
                       "packet_sha256": protocol["packet_file_sha256"],
                       "metrics": bench_contract.summarize_rows(groups["all"]),
                       "by_cohort": {key: bench_contract.summarize_rows(value)
                                     for key, value in groups.items() if key != "all"},
                       "cold_start_probe": cold_probe, "rows": role_rows, "runs": runs})
    experiment = {"protocol": protocol, "protocol_sha256": hashlib.sha256(_json_bytes(protocol)).hexdigest()}
    benchmark_meta = {"schema": RESULT_SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
                      "complete": complete, "final_comparison": False,
                      "comparison_status": PACKET_SETS[protocol["packet_set"]]["status"],
                      "experiment": experiment, "experiment_sha256": experiment["protocol_sha256"],
                      "packet_file_sha256": protocol["packet_file_sha256"],
                      "model_id": "multi-model", "stage": "mixed", "modes": protocol["roles"],
                      "packet_count": protocol["packet_count"], "attention_backend": protocol["attention_backend"],
                      "dtype": "bfloat16", "hardware": environment["hardware"],
                      "parameter_counts": {model["role"]: model["parameter_counts"] for model in models},
                      "row_count": len(rows), "error": error}
    document = {"benchmark": benchmark_meta, "models": models}
    return document


def _upload_results(repo_id: str, token: str, run_id: str, run_dir: Path) -> None:
    from huggingface_hub import HfApi
    HfApi(token=token).upload_folder(
        repo_id=repo_id, repo_type="model", folder_path=str(run_dir),
        path_in_repo=f"results/{run_id}", commit_message=f"Save BABEL H200 benchmark {run_id}",
        allow_patterns=["run-manifest.json", "preflight.json", "result.json", "attempts.jsonl",
                        "raw-generations.jsonl", "scored-rows.jsonl", "general-generations.jsonl"],
    )


def _load_general_panel(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [row.get("id") for row in records]
    if not records or any(not isinstance(item, str) or not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("general panel must contain rows with unique nonempty string IDs")
    for row in records:
        if "gold" in row or "answer" in row or "target" in row:
            raise ValueError("general panel must not contain an answer key")
        bench_contract.packet_messages({"messages": row.get("messages")})
    return records, hashlib.sha256(raw).hexdigest()


def _result_for(protocol: dict[str, Any], environment: dict[str, Any], store: ResultStore,
                *, complete: bool, error: str | None = None) -> dict[str, Any]:
    if not protocol["general_only"]:
        return _result_document(protocol, environment, store, complete=complete, error=error)
    generations = store.general_rows()
    raw = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in generations).encode("utf-8")
    return {"benchmark": {"schema": RESULT_SCHEMA, "complete": complete,
                           "comparison_status": "general_panel_generation_only_not_scored",
                           "protocol": protocol, "environment": environment,
                           "generation_count": len(generations), "generations_sha256": hashlib.sha256(raw).hexdigest(),
                           "error": error}, "models": [], "general_generations": generations}


def _wall_alarm(_signum, _frame):
    raise TimeoutError("worker reached its process wall-time budget")


def run(args: argparse.Namespace, *, engine_factory=HfNativeEngine,
        downloader=_download_bundle, uploader=_upload_results) -> dict[str, Any]:
    started = time.monotonic()
    signal.signal(signal.SIGALRM, _wall_alarm)
    signal.alarm(args.max_wall_seconds)
    token = os.environ.get("HF_TOKEN")
    if getattr(args, "no_upload", False):
        uploader = lambda *_args: None  # noqa: E731  judges cannot write to the bundle repository
    elif not token:
        raise RuntimeError("HF_TOKEN must be provided through the Hugging Face Job secret store")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = preflight(args.output_dir)
    bundle_root = downloader(args.bundle_repo, args.bundle_revision, args.output_dir / "bundle-cache")
    packet_set = PACKET_SETS[args.packet_set]
    bundle = load_bundle(bundle_root, expected_adapter_sha256=EXPECTED_ADAPTER_SHA256,
                         expected_packet_count=packet_set["count"])
    if packet_set["sha256"] and bundle.packet_file_sha256 != packet_set["sha256"]:
        raise ValueError(f"{args.packet_set} packets.json hash {bundle.packet_file_sha256} is not the frozen set")
    general_records, general_hash = ([], None)
    if args.general_only:
        panel_path = bundle.root / "general/dev.jsonl"
        if not panel_path.is_file():
            raise FileNotFoundError("--general-only requires bundled general/dev.jsonl")
        general_records, general_hash = _load_general_panel(panel_path)
    protocol = _protocol(args, bundle, 2 if args.smoke and not args.general_only else None,
                         general_hash, [row["id"] for row in general_records])
    protocol_hash = hashlib.sha256(_json_bytes(protocol)).hexdigest()
    run_id = args.run_id or protocol_hash[:20]
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    stable_environment = {key: value for key, value in environment.items()
                          if key in ("hardware", "gpu_name", "gpu_total_memory_gib", "torch", "cuda",
                                     "transformers", "peft", "halo")}
    manifest = {"schema": RESULT_SCHEMA, "run_id": run_id, "protocol_sha256": protocol_hash,
                "packet_file_sha256": bundle.packet_file_sha256, "adapter_sha256": bundle.adapter_sha256,
                "protocol": protocol, "environment": stable_environment}
    manifest_path = run_dir / "run-manifest.json"
    write_immutable_manifest(manifest_path, manifest)
    preflight_path = run_dir / "preflight.json"
    if not preflight_path.exists():
        write_immutable_manifest(preflight_path, environment)
    store = ResultStore(run_dir)
    try:
        uploader(args.bundle_repo, token, run_id, run_dir)
    except Exception as exc:
        raise RuntimeError(f"could not upload initial immutable benchmark manifest: {type(exc).__name__}") from exc

    packets = bundle.packets[:2] if args.smoke and not args.general_only else ([] if args.general_only else bundle.packets)
    engine = engine_factory(bundle, args.attention_backend)
    upload_after = 0
    try:
        if args.general_only:
            expected_general = {(row["id"], role, seed, repeat) for role in args.roles for seed in args.seeds
                                for row in general_records for repeat in range(args.repeats)}
            completed_general = {(row["id"], row["role"], row["seed"], row["repeat"])
                                 for row in store.general_rows()}
            if not completed_general.issubset(expected_general):
                raise ValueError("existing general generations do not match this exact protocol")
        else:
            expected_keys = {(packet["id"], role, seed, repeat) for role in args.roles for seed in args.seeds
                             for packet in packets for repeat in range(args.repeats)}
            completed = store.completed_keys()
            if not completed.issubset(expected_keys):
                raise ValueError("existing scored rows contain cases outside this exact protocol")
        for role in args.roles:
            engine.load_role(role)
            first_for_role = True
            cases = general_records if args.general_only else packets
            for seed in args.seeds:
                for packet in cases:
                    packet_id = packet["id"]
                    for repeat in range(args.repeats):
                        key = (packet_id, role, seed, repeat)
                        if args.general_only:
                            if key in completed_general:
                                continue
                        elif key in completed:
                            continue
                        attempt_id = _new_attempt_id()
                        request = make_request(packet, mode=("tuned" if role == "tuned" else "base"), seed=seed)
                        started_case = time.perf_counter()
                        store.append_attempt({"attempt_id": attempt_id, "status": "started", "packet_id": packet_id,
                                              "packet_sha256": bench_contract.message_sha256(packet["messages"]),
                                              "role": role, "seed": seed, "repeat": repeat,
                                              "started_at": datetime.now(timezone.utc).isoformat()})
                        try:
                            output = engine.analyze(request, cold=first_for_role)
                        except Exception as exc:
                            store.append_attempt({"attempt_id": attempt_id, "status": "failed",
                                                  "error_type": type(exc).__name__,
                                                  "elapsed_ms": (time.perf_counter() - started_case) * 1000})
                            raise
                        first_for_role = False
                        output["client_round_trip_ms"] = (time.perf_counter() - started_case) * 1000
                        raw_row = {"attempt_id": attempt_id, "packet_id": packet_id,
                                   "packet_sha256": bench_contract.message_sha256(packet["messages"]),
                                   "role": role, "seed": seed, "repeat": repeat, "output": output}
                        store.append_raw(raw_row)
                        if args.general_only:
                            general_row = {"attempt_id": attempt_id, "id": packet_id,
                                           "category": packet.get("category"), "role": role,
                                           "model_id": ROLE_MODELS[role], "model_revision": MODEL_SPECS[ROLE_MODELS[role]][0],
                                           "seed": seed, "repeat": repeat, "text": output["raw_text"],
                                           "generated_tokens": output["output_tokens"],
                                           "terminated": not output["truncated"],
                                           "generation_ms": output["generation_ms"],
                                           "input_tokens": output["input_tokens"],
                                           "packet_sha256": raw_row["packet_sha256"]}
                            store.append_general(general_row)
                            completed_general.add(key)
                        else:
                            scored = score_generation(packet, output,
                                                      mode="tuned" if role == "tuned" else "base",
                                                      role=role, seed=seed, repeat=repeat)
                            scored["attempt_id"] = attempt_id
                            scored["packet_file_sha256"] = bundle.packet_file_sha256
                            store.append_scored(scored)
                            completed.add(key)
                        store.append_attempt({"attempt_id": attempt_id, "status": "succeeded",
                                              "elapsed_ms": output["client_round_trip_ms"]})
                        upload_after += 1
                        _atomic_json(run_dir / "result.json", _result_for(protocol, environment, store, complete=False))
                        if upload_after >= 5:
                            uploader(args.bundle_repo, token, run_id, run_dir)
                            upload_after = 0
            engine.release()
        completed_keys = completed_general if args.general_only else completed
        expected = expected_general if args.general_only else expected_keys
        if completed_keys != expected:
            raise RuntimeError(f"incomplete case set: {len(completed_keys)} of {len(expected)} cases")
        result = _result_for(protocol, environment, store, complete=True)
        result["benchmark"]["elapsed_wall_seconds"] = time.monotonic() - started
        _atomic_json(run_dir / "result.json", result)
        uploader(args.bundle_repo, token, run_id, run_dir)
        return {"run_id": run_id, "run_dir": str(run_dir), "complete": True,
                "cases": len(completed_keys), "protocol_sha256": protocol_hash}
    except BaseException as exc:
        _atomic_json(run_dir / "result.json", _result_for(
            protocol, environment, store, complete=False, error=f"{type(exc).__name__}: {exc}"))
        try:
            uploader(args.bundle_repo, token, run_id, run_dir)
        except Exception:
            pass
        raise
    finally:
        engine.release()
        signal.alarm(0)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run(args)
    except TimeoutError as exc:
        print(json.dumps({"complete": False, "error": str(exc)}), file=sys.stderr)
        return 124
    except Exception as exc:
        print(json.dumps({"complete": False, "error_type": type(exc).__name__, "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    saved = Path(result["run_dir"]) / "result.json"
    if saved.is_file():
        for model in json.loads(saved.read_text(encoding="utf-8")).get("models", []):
            metrics = model["metrics"]
            print(json.dumps({"role": model["role"], "n": metrics.get("n"), "macro_f1": metrics.get("macro_f1"),
                              "decision_accuracy": metrics.get("decision_accuracy"),
                              "unsafe_go": metrics.get("unsafe_go_errors"),
                              "schema_valid_rate": metrics.get("schema_valid_rate")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
