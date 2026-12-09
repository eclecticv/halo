"""Fresh-process adapter reload and matched base/tuned generation smoke."""
import json
from pathlib import Path

import modal

app = modal.App("babel1-reload-generation")
volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([]).env({
    "HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1"})


@app.function(image=image, gpu="B200", cpu=8, memory=131072, timeout=720,
              retries=0, max_containers=1, scaledown_window=2, volumes={"/mnt/halo": volume})
def verify(run_id: str):
    import time

    import halo  # noqa: F401 - register family kernel dispatch before transformers loads
    import torch
    from datasets import load_from_disk
    from halo.model_loading.finalization import finalize_loaded_model
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    start = time.monotonic()
    root = Path("/mnt/halo/recovery-20261209") / run_id
    checkpoint = root / "adapter/checkpoint-8"
    assert (checkpoint / "adapter_model.safetensors").is_file(), "adapter missing; refusing base fallback"
    saved = load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu")
    b_keys = [key for key in saved if "lora_B" in key]
    assert b_keys and any(saved[key].abs().sum().item() > 0 for key in b_keys), "no learned LoRA B weights"
    assert all(torch.isfinite(value).all().item() for value in saved.values())
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    assert "set enable_thinking = false" in tokenizer.get_chat_template()
    model = AutoModelForImageTextToText.from_pretrained(
        "Qwen/Qwen3.6-35B-A3B", revision="345d467b117d1fd5eda9b879a5988de9ae5f47a7",
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="flash_attention_2", local_files_only=True)
    finalize_loaded_model(model)
    model = PeftModel.from_pretrained(model, str(checkpoint), is_trainable=False)
    model.eval()
    dataset = load_from_disk(str(root / "dataset"))
    cases = [
        {"id": "uppercase", "messages": [{"role": "user", "content": "Write the word banana in all capital letters and nothing else."}], "max_tokens": 32},
        {"id": "capital", "messages": [{"role": "user", "content": "What is the capital of Canada? Answer with the city name only."}], "max_tokens": 32},
        {"id": "risk-validation-0", "messages": dataset["test"][0]["messages"][:-1], "max_tokens": 480},
    ]
    results = []
    for case in cases:
        rendered = tokenizer.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
        record = {"id": case["id"], "input_tokens": inputs["input_ids"].shape[1]}
        for mode in ("base", "tuned"):
            begin = time.monotonic()
            with torch.inference_mode():
                if mode == "base":
                    with model.disable_adapter():
                        generated = model.generate(**inputs, max_new_tokens=case["max_tokens"], do_sample=False,
                                                   use_cache=True, eos_token_id=[248046, 248044], pad_token_id=248044)
                else:
                    generated = model.generate(**inputs, max_new_tokens=case["max_tokens"], do_sample=False,
                                               use_cache=True, eos_token_id=[248046, 248044], pad_token_id=248044)
            tokens = generated[0, inputs["input_ids"].shape[1]:]
            answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            record[mode] = {"response": answer, "generated_tokens": len(tokens), "seconds": time.monotonic() - begin}
            if case["id"].startswith("risk"):
                try:
                    record[mode]["parsed_json"] = json.loads(answer)
                except json.JSONDecodeError:
                    record[mode]["json_valid"] = False
        results.append(record)
        print(json.dumps(record), flush=True)
    result = {"run_id": run_id, "purpose": "reload/generation smoke; not final evaluation or capability-retention claim",
              "learned_nonzero_B_tensors": sum(saved[key].abs().sum().item() > 0 for key in b_keys),
              "all_adapter_weights_finite": True, "elapsed_seconds": time.monotonic() - start,
              "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(), "cases": results}
    (root / "reload-generations.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return json.dumps(result)


@app.local_entrypoint()
def main(run_id: str = "native-attention-smoke-018dfc8dc738-164826"):
    result = json.loads(verify.remote(run_id))
    target = Path(__file__).resolve().parents[3] / ".scratch/halo-recovery-20261209/reload-generations.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
