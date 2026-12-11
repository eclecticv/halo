"""CPU contract tests for the bounded, native Hugging Face benchmark worker."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import bench_contract
import hf_benchmark_job as worker
import brev_runtime


def _bundle(tmp_path: Path) -> tuple[Path, str]:
    bundle = tmp_path / "bundle"
    (bundle / "adapter").mkdir(parents=True)
    (bundle / "code").mkdir()
    (bundle / "general").mkdir()
    (bundle / "adapter/adapter_model.safetensors").write_bytes(b"adapter fixture")
    (bundle / "adapter/adapter_config.json").write_text("{}", encoding="utf-8")
    (bundle / "adapter/tokenizer_config.json").write_text(
        json.dumps({"chat_template": "set enable_thinking = false"}), encoding="utf-8"
    )
    (bundle / "adapter/chat_template.jinja").write_text(
        "{%- set enable_thinking = false -%}", encoding="utf-8"
    )
    (bundle / "adapter/tokenizer.json").write_text("{}", encoding="utf-8")
    (bundle / "runtime.json").write_text(json.dumps({
        "model_id": worker.BABEL_ID,
        "model_revision": worker.MODEL_SPECS[worker.BABEL_ID][0],
        "checkpoint": "v5/checkpoint-200",
        "stage": "trained",
        "input_version": "visible-storefront-v5",
        "candidate_step": 200,
        "selection_status": "NOT_QUALIFIED; development comparison pending",
    }), encoding="utf-8")
    packet = {
        "id": "dev-1",
        "cohort": "observed",
        "messages": [
            {"role": "system", "content": "Original system bytes"},
            {"role": "user", "content": "Original evidence PI1a"},
        ],
        "gold": {
            "decision": "caution",
            "vectors": {vector: "unknown" for vector in bench_contract.VECTORS},
            "supporting_indicators": {vector: [] for vector in bench_contract.VECTORS},
        },
    }
    (bundle / "packets.json").write_text(json.dumps({
        "schema": "babel.packet-bench/1", "packets": [packet]
    }), encoding="utf-8")
    (bundle / "code/bench_contract.py").write_text(
        Path(bench_contract.__file__).read_text(encoding="utf-8"), encoding="utf-8"
    )
    return bundle, hashlib.sha256((bundle / "adapter/adapter_model.safetensors").read_bytes()).hexdigest()


class HFBenchmarkJobTests(unittest.TestCase):
    def test_model_ids_and_revisions_match_the_original_runtime(self):
        self.assertEqual(worker.MODEL_SPECS, brev_runtime.MODEL_SPECS)
        self.assertEqual(worker.RESULT_SCHEMA, "babel.packet-bench-results/1")

    def test_cli_contract_requires_pinned_private_bundle_and_defaults_to_single_item_sdpa(self):
        args = worker.parse_args([
            "--bundle-repo", "andorlabs/babel-1-v5-job",
            "--bundle-revision", "a" * 40,
            "--output-dir", "/data/results",
            "--max-wall-seconds", "5400",
            "--roles", "tuned,base,peer35,peer30",
            "--seeds", "42",
        ])
        self.assertEqual(args.attention_backend, "sdpa")
        self.assertEqual(args.batch_size, 1)
        self.assertEqual(args.max_wall_seconds, 5400)
        self.assertEqual(args.roles, ["tuned", "base", "peer35", "peer30"])
        with self.assertRaises(SystemExit):
            worker.parse_args(["--bundle-repo", "andorlabs/babel-1-v5-job", "--bundle-revision", "main",
                               "--output-dir", "/tmp/out"])


    def test_bundle_verifies_exact_adapter_and_native_tokenizer_without_rewriting_packets(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp_path = Path(folder)
            bundle, adapter_hash = _bundle(tmp_path)
            loaded = worker.load_bundle(bundle, expected_adapter_sha256=adapter_hash, expected_packet_count=1)
            self.assertEqual(loaded.adapter_sha256, adapter_hash)
            self.assertEqual(loaded.runtime["model_id"], worker.BABEL_ID)
            original = json.loads((bundle / "packets.json").read_text(encoding="utf-8"))["packets"][0]
            self.assertEqual(loaded.packets[0]["messages"], original["messages"])
            self.assertIsNot(loaded.packets[0]["messages"], original["messages"])
            (bundle / "adapter/adapter_model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                worker.load_bundle(bundle, expected_adapter_sha256=adapter_hash, expected_packet_count=1)


    def test_request_keeps_original_message_objects_without_prompt_scaffolding(self):
        packet = {"id": "dev-1", "messages": [
            {"role": "system", "content": "unchanged system"},
            {"role": "user", "content": "unchanged evidence"},
        ]}
        request = worker.make_request(packet, mode="base", seed=42)
        self.assertIs(request["messages"], packet["messages"])
        self.assertEqual(request, {"messages": packet["messages"], "mode": "base", "seed": 42, "max_new_tokens": 768})
        self.assertEqual(worker.bench_contract.message_bytes(request["messages"]), bench_contract.message_bytes(packet["messages"]))


    def test_scored_row_uses_original_benchmark_contract_and_keeps_h200_provenance(self):
        packet = {
        "id": "dev-1", "cohort": "synthetic",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "evidence"}],
        "gold": {"decision": "caution", "vectors": {v: "unknown" for v in bench_contract.VECTORS},
                 "supporting_indicators": {v: [] for v in bench_contract.VECTORS}},
    }
        output = {"raw_text": "{}", "latency_ms": 10.0, "generation_ms": 8.0,
              "ttft_ms": 2.0, "cold_start_ms": 3.0, "input_tokens": 20,
                  "output_tokens": 1, "truncated": False, "model_reloaded": True,
                  "serving_variant": "base", "parameter_counts": None}
        row = worker.score_generation(packet, output, mode="base", seed=42, repeat=0)
        self.assertEqual(row["correctness"], bench_contract.score_row(packet, output)["correctness"])
        summary = worker.summarize_role_rows([row])
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["by_cohort"]["synthetic"]["n"], 1)
        self.assertEqual(row["hardware"], "H200")


    def test_resume_manifest_rejects_any_protocol_or_source_hash_change(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp_path = Path(folder)
            manifest = {"schema": worker.RESULT_SCHEMA, "protocol_sha256": "a" * 64,
                "packet_file_sha256": "b" * 64, "adapter_sha256": "c" * 64}
            path = tmp_path / "run-manifest.json"
            worker.write_immutable_manifest(path, manifest)
            self.assertEqual(worker.read_matching_manifest(path, manifest), manifest)
            with self.assertRaisesRegex(ValueError, "does not match"):
                worker.read_matching_manifest(path, {**manifest, "protocol_sha256": "d" * 64})


    def test_generation_store_resumes_only_successful_exact_case_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp_path = Path(folder)
            store = worker.ResultStore(tmp_path)
            store.append_attempt({"attempt_id": "one", "packet_id": "p1", "mode": "tuned", "seed": 42})
            store.append_scored({"packet_id": "p1", "mode": "tuned", "seed": 42, "repeat": 0})
            self.assertEqual(store.completed_keys(), {("p1", "tuned", 42, 0)})
            self.assertEqual(json.loads((tmp_path / "attempts.jsonl").read_text().splitlines()[0])["attempt_id"], "one")
            self.assertEqual(len((tmp_path / "scored-rows.jsonl").read_text().splitlines()), 1)


def test_native_export_loads_external_jinja_without_embedded_config_template(tmp_path):
    root, adapter_hash = _bundle(tmp_path)
    (root / "adapter/tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Qwen3_5Tokenizer", "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>"}))
    loaded = worker.load_bundle(root, expected_adapter_sha256=adapter_hash, expected_packet_count=1)
    assert loaded.adapter_sha256 == adapter_hash
    (root / "adapter/chat_template.jinja").write_text("template without the audited nonthinking prefix")
    with pytest.raises(ValueError, match="native nonthinking"):
        worker.load_bundle(root, expected_adapter_sha256=adapter_hash, expected_packet_count=1)


def test_general_only_run_reports_completed_generation_count(tmp_path, monkeypatch):
    root, adapter_hash = _bundle(tmp_path)
    loaded = worker.load_bundle(root, expected_adapter_sha256=adapter_hash, expected_packet_count=1)
    prompts = [{"id": "general-one", "category": "instruction", "messages": [
        {"role": "user", "content": "Return the word checked."}]}]
    (root / "general/dev.jsonl").write_text("\n".join(json.dumps(row) for row in prompts) + "\n")
    monkeypatch.setenv("HF_TOKEN", "unit-test-token-not-a-real-credential")
    monkeypatch.setattr(worker, "load_bundle", lambda *a, **k: loaded)
    monkeypatch.setattr(worker, "preflight", lambda *_: {"hardware": "H200", "gpu_name": "unit-test GPU"})

    class FakeEngine(worker.HfNativeEngine):
        def __init__(self, *_):
            pass
        def load_role(self, role):
            self.role = role
        def release(self):
            pass
        def analyze(self, request, *, cold):
            return {"raw_text": "checked", "output_tokens": 1, "input_tokens": 6,
                    "truncated": False, "generation_ms": 1}

    args = worker.parse_args(["--bundle-repo", "andorlabs/babel-1-v5-job",
                              "--bundle-revision", "a" * 40, "--output-dir", str(tmp_path / "out"),
                              "--roles", "base", "--general-only"])
    result = worker.run(args, engine_factory=FakeEngine,
                        downloader=lambda *_: root, uploader=lambda *_: None)
    assert result["complete"] is True
    assert result["cases"] == 1
    saved = json.loads((Path(result["run_dir"]) / "result.json").read_text())
    assert saved["benchmark"]["generation_count"] == 1


def test_challenge_run_summarizes_controlled_cohort(tmp_path, monkeypatch):
    root, adapter_hash = _bundle(tmp_path)
    challenge = Path(__file__).parent / "challenge_v1/packets.json"
    (root / "packets.json").write_bytes(challenge.read_bytes())
    loaded = worker.load_bundle(root, expected_adapter_sha256=adapter_hash, expected_packet_count=33)
    monkeypatch.setenv("HF_TOKEN", "unit-test-token-not-a-real-credential")
    monkeypatch.setattr(worker, "load_bundle", lambda *a, **k: loaded)
    monkeypatch.setattr(worker, "preflight", lambda *_: {"hardware": "H200", "gpu_name": "unit-test GPU"})

    class FakeEngine(worker.HfNativeEngine):
        def __init__(self, *_):
            pass
        def load_role(self, role):
            self.role = role
        def release(self):
            pass
        def analyze(self, request, *, cold):
            return {"raw_text": "{}", "latency_ms": 1.0, "generation_ms": 1.0, "ttft_ms": 1.0,
                    "cold_start_ms": 0.0, "input_tokens": 6, "output_tokens": 1, "truncated": False,
                    "model_reloaded": cold, "reload_reason": None, "serving_variant": "unit-test",
                    "parameter_counts": {"base": 1, "adapter": 0}, "attention_backend": "sdpa",
                    "hardware": "H200", "gpu_name": "unit-test GPU"}

    args = worker.parse_args(["--bundle-repo", "andorlabs/babel-1-v5-job",
                              "--bundle-revision", "a" * 40, "--output-dir", str(tmp_path / "out"),
                              "--roles", "tuned,base", "--seeds", "42,43", "--packet-set", "challenge_v1"])
    result = worker.run(args, engine_factory=FakeEngine,
                        downloader=lambda *_: root, uploader=lambda *_: None)
    assert result["complete"] is True
    saved = json.loads((Path(result["run_dir"]) / "result.json").read_text())
    assert saved["benchmark"]["comparison_status"] == "fresh_challenge_v1_frozen_before_outputs"
    for model in saved["models"]:
        assert set(model["by_cohort"]) == {"observed", "controlled"}
        assert model["metrics"]["n"] == 66


def test_judge_mode_runs_without_token_or_upload(tmp_path, monkeypatch, capsys):
    root, adapter_hash = _bundle(tmp_path)
    challenge = Path(__file__).parent / "challenge_v1/packets.json"
    (root / "packets.json").write_bytes(challenge.read_bytes())
    loaded = worker.load_bundle(root, expected_adapter_sha256=adapter_hash, expected_packet_count=33)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(worker, "load_bundle", lambda *a, **k: loaded)
    monkeypatch.setattr(worker, "preflight", lambda *_: {"hardware": "H200", "gpu_name": "unit-test GPU"})

    def refuse_upload(*_args):
        raise AssertionError("judge mode must not upload")

    class FakeEngine(worker.HfNativeEngine):
        def __init__(self, *_):
            pass
        def load_role(self, role):
            self.role = role
        def release(self):
            pass
        def analyze(self, request, *, cold):
            return {"raw_text": "{}", "latency_ms": 1.0, "generation_ms": 1.0, "ttft_ms": 1.0,
                    "cold_start_ms": 0.0, "input_tokens": 6, "output_tokens": 1, "truncated": False,
                    "model_reloaded": cold, "reload_reason": None, "serving_variant": "unit-test",
                    "parameter_counts": {"base": 1, "adapter": 0}, "attention_backend": "sdpa",
                    "hardware": "H200", "gpu_name": "unit-test GPU"}

    args = worker.parse_args(["--bundle-repo", "andorlabs/babel-1-v5-job", "--bundle-revision", "a" * 40,
                              "--output-dir", str(tmp_path / "out"), "--roles", "tuned,base",
                              "--packet-set", "challenge_v1", "--no-upload"])
    result = worker.run(args, engine_factory=FakeEngine, downloader=lambda *_: root, uploader=refuse_upload)
    assert result["complete"] is True


if __name__ == "__main__":
    raise SystemExit(unittest.main())
