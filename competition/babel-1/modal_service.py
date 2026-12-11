"""Private Modal class serving BABEL inference; deploy with ``modal deploy``."""

import json
import threading
import time

import modal

APP_NAME = "babel1-live-model"
IMAGE_NAME = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
MODEL_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
MODEL_PINS = {
    MODEL_ID: MODEL_REVISION,
    "Qwen/Qwen3.5-35B-A3B": "2508b2437e382c605eb0fc52b83f5545960f6b4a",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe",
}
MODEL_CLASS_NAMES = {
    MODEL_ID: "AutoModelForImageTextToText",
    "Qwen/Qwen3.5-35B-A3B": "AutoModelForImageTextToText",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "AutoModelForCausalLM",
}
MAX_INPUT_CHARS = 48_000
MAX_NEW_TOKENS = 768

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = modal.Image.from_registry(IMAGE_NAME).entrypoint([]).env({"HF_HOME": "/mnt/halo/hf", "HALO_IN_CONTAINER": "1"})


def _normalized_checkpoint(value):
    if isinstance(value, str) and value.startswith("halo-runs:"):
        return value.removeprefix("halo-runs:")
    return value


def _safe_volume_path(value):
    return (isinstance(value, str) and value.startswith("/") and value != "/"
            and "\\" not in value and "//" not in value
            and all(part not in ("", ".", "..") for part in value.split("/")[1:]))


def _model_class(transformers, model_id):
    try:
        return getattr(transformers, MODEL_CLASS_NAMES[model_id])
    except KeyError as exc:
        raise ValueError(f"unsupported fixed model ID: {model_id}") from exc


def _validate_pool_mode(model_id, merge_adapter, mode):
    if not isinstance(merge_adapter, bool):
        raise ValueError("merge_adapter pool parameter must be boolean")
    if model_id == MODEL_ID:
        if merge_adapter != (mode == "tuned"):
            raise ValueError("BABEL base mode requires an unmerged pool and tuned mode requires a merged pool")
    elif mode != "base" or merge_adapter:
        raise ValueError("peer pools support base inference only and cannot merge an adapter")


def _merge_adapter(model, peft_model, adapter_dir):
    adapted = peft_model.from_pretrained(model, adapter_dir, is_trainable=False)
    adapter_count = _parameter_count(adapted, lambda name, _param: "lora_" in name.lower())
    return adapted.merge_and_unload(safe_merge=True), adapter_count


def _parameter_count(model, predicate=lambda _name, _param: True):
    return sum(parameter.numel() for name, parameter in model.named_parameters() if predicate(name, parameter))


@app.cls(image=image, gpu="B200", cpu=8, memory=131072, timeout=1200,
         max_containers=1, scaledown_window=120, volumes={"/mnt/halo": volume})
class ModelService:
    model_id: str = modal.parameter()
    model_revision: str = modal.parameter()
    checkpoint: str = modal.parameter(default="")
    merge_adapter: bool = modal.parameter(default=False)

    @modal.enter()
    def initialize(self):
        self._lock = threading.Lock()
        self._loaded_key = None
        self._model = None
        self._tokenizer = None
        self._parameter_counts = None
        self._serving_variant = None

    def _load(self, config: dict):
        import torch
        import halo  # noqa: F401
        import transformers
        from halo.model_loading.finalization import finalize_loaded_model
        from peft import PeftModel
        from transformers import AutoTokenizer

        model_id = self.model_id
        revision = self.model_revision
        merge_adapter = self.merge_adapter
        checkpoint = _normalized_checkpoint(self.checkpoint) or None
        if (config.get("model_id", model_id), config.get("model_revision", revision),
                _normalized_checkpoint(config.get("checkpoint", checkpoint)) or None) != (model_id, revision, checkpoint):
            raise ValueError("request runtime identity does not match its parameterized Modal model pool")
        if config.get("merge_adapter", merge_adapter) is not merge_adapter:
            raise ValueError("request merge_adapter does not match its parameterized Modal model pool")
        stage = config.get("stage")
        if model_id not in MODEL_PINS or revision != MODEL_PINS[model_id]:
            raise ValueError("runtime model ID/revision must match a pinned BABEL comparison model")
        if model_id == MODEL_ID:
            checkpoint = _normalized_checkpoint(checkpoint)
            if stage not in ("smoke", "trained"):
                raise ValueError("BABEL runtime stage must be explicitly smoke or trained")
            if not _safe_volume_path(checkpoint):
                raise ValueError("BABEL runtime checkpoint must be a safe absolute path inside halo-runs")
            adapter_dir = "/mnt/halo" + checkpoint
        elif stage != "peer" or checkpoint:
            raise ValueError("peer runtime must be stage peer and must not attach a BABEL adapter")
        cache_key = (model_id, revision, checkpoint, merge_adapter)
        if self._loaded_key == cache_key:
            return
        volume.reload()
        if self._model is not None:
            self._model = None
            self._tokenizer = None
            torch.cuda.empty_cache()
        if model_id == MODEL_ID:
            from pathlib import Path
            if not (Path(adapter_dir) / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(f"required {stage} adapter is missing: {checkpoint}")
        tokenizer_source = adapter_dir if model_id == MODEL_ID else model_id
        local_only = model_id == MODEL_ID
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, revision=revision, local_files_only=local_only)
        if model_id == MODEL_ID and "set enable_thinking = false" not in tokenizer.get_chat_template():
            raise ValueError("checkpoint chat template is not the audited native nonthinking template")
        model_class = _model_class(transformers, model_id)
        model = model_class.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="flash_attention_2", local_files_only=local_only)
        finalize_loaded_model(model)
        base_parameter_count = _parameter_count(model)
        adapter_parameter_count = 0
        if model_id == MODEL_ID and merge_adapter:
            model, adapter_parameter_count = _merge_adapter(model, PeftModel, adapter_dir)
        model.eval()
        self._parameter_counts = {
            "base": base_parameter_count, "adapter": adapter_parameter_count,
            "loaded": _parameter_count(model),
        }
        self._serving_variant = "peft_merged" if merge_adapter else ("base" if model_id == MODEL_ID else "peer_base")
        self._model, self._tokenizer, self._loaded_key = model, tokenizer, cache_key

    @modal.method()
    def analyze(self, config_json: str, request_json: str) -> str:
        import torch
        from transformers import LogitsProcessor

        config, request = json.loads(config_json), json.loads(request_json)
        request_started = time.perf_counter()
        config["checkpoint"] = _normalized_checkpoint(config.get("checkpoint"))
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
            or not isinstance(m.get("content"), str) for m in messages
        ):
            raise ValueError("messages must be a nonempty list of role/content strings")
        if sum(len(m["content"]) for m in messages) > MAX_INPUT_CHARS:
            raise ValueError("evidence exceeds the input character limit")
        mode = request.get("mode")
        if mode not in ("base", "tuned"):
            raise ValueError("remote analyze accepts exactly one mode: base or tuned")
        _validate_pool_mode(self.model_id, self.merge_adapter, mode)
        if not isinstance(request.get("force_reload", False), bool):
            raise ValueError("force_reload must be a boolean")
        if config.get("model_id", MODEL_ID) != MODEL_ID and mode != "base":
            raise ValueError("pinned peer models support baseline inference only")
        max_tokens = request.get("max_new_tokens", MAX_NEW_TOKENS)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= MAX_NEW_TOKENS:
            raise ValueError(f"max_new_tokens must be an integer from 1 to {MAX_NEW_TOKENS}")
        seed = request.get("seed", 42)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed must be a 32-bit unsigned integer")

        with self._lock:
            if request.get("force_reload", False):
                self._model = None
                self._tokenizer = None
                self._loaded_key = None
                torch.cuda.empty_cache()
            load_started = time.perf_counter()
            previous_key = self._loaded_key
            cold = self._model is None or self._loaded_key != (self.model_id, self.model_revision, self.checkpoint or None, self.merge_adapter)
            self._load(config)
            torch.cuda.synchronize()
            cold_start_ms = (time.perf_counter() - load_started) * 1000 if cold else 0.0
            reload_reason = ("forced_probe" if request.get("force_reload") else
                             "parameter_pool_initial_load" if previous_key is None else "unexpected_model_reload") if cold else None
            rendered = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = self._tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
            eos_ids = {int(self._tokenizer.eos_token_id)} if self._tokenizer.eos_token_id is not None else set()
            im_end_id = self._tokenizer.convert_tokens_to_ids("<|im_end|>")
            if im_end_id is not None and im_end_id != self._tokenizer.unk_token_id:
                eos_ids.add(int(im_end_id))
            if not eos_ids:
                raise ValueError("tokenizer has no recognized native end-of-turn token")
            pad_id = self._tokenizer.pad_token_id
            if pad_id is None:
                pad_id = self._tokenizer.eos_token_id or next(iter(eos_ids))
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            decode_started = time.perf_counter()

            class FirstTokenTimer(LogitsProcessor):
                def __init__(self):
                    self.first = None

                def __call__(self, input_ids, scores):
                    if self.first is None:
                        torch.cuda.synchronize()
                        self.first = time.perf_counter()
                    return scores

            timer = FirstTokenTimer()
            with torch.inference_mode():
                generated = self._model.generate(
                    **inputs, max_new_tokens=max_tokens, do_sample=False, use_cache=True,
                    eos_token_id=sorted(eos_ids), pad_token_id=pad_id,
                    logits_processor=[timer])
            torch.cuda.synchronize()
            generation_ended = time.perf_counter()
            tokens = generated[0, inputs["input_ids"].shape[1]:]
            text = self._tokenizer.decode(tokens, skip_special_tokens=True).strip()
            eos = tokens.numel() > 0 and int(tokens[-1]) in eos_ids
            torch.cuda.synchronize()
            ended = time.perf_counter()
            return json.dumps({
                "mode": mode, "raw_text": text, "latency_ms": (ended - request_started) * 1000,
                "generation_ms": (generation_ended - decode_started) * 1000,
                "ttft_ms": ((timer.first or ended) - decode_started) * 1000,
                "cold_start_ms": cold_start_ms, "input_tokens": int(inputs["input_ids"].shape[1]),
                "model_reloaded": cold, "reload_reason": reload_reason,
                "output_tokens": int(tokens.numel()), "truncated": not eos,
                "serving_variant": self._serving_variant,
                "parameter_counts": self._parameter_counts,
            }, ensure_ascii=False, allow_nan=False)


@app.local_entrypoint()
def serve_local_demo():
    """Run the loopback demo under Modal's authenticated local SDK environment."""
    import sys
    from pathlib import Path

    demo_dir = Path(__file__).resolve().parent / "demo"
    sys.path.insert(0, str(demo_dir))
    import server
    server.main()
