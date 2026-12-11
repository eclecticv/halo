import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import brev_runtime as runtime


def _adapter(root, path="recovery/candidate/adapter/checkpoint-200"):
    target = root / path
    target.mkdir(parents=True)
    (target / "adapter_model.safetensors").write_bytes(b"fixture")
    return "/" + path


def test_all_three_model_ids_are_pinned_to_expected_loader_families():
    assert runtime.MODEL_SPECS == {
        "Qwen/Qwen3.6-35B-A3B": ("345d467b117d1fd5eda9b879a5988de9ae5f47a7", "AutoModelForImageTextToText"),
        "Qwen/Qwen3.5-35B-A3B": ("2508b2437e382c605eb0fc52b83f5545960f6b4a", "AutoModelForImageTextToText"),
        "Qwen/Qwen3-30B-A3B-Instruct-2507": ("0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe", "AutoModelForCausalLM"),
    }


def test_adapter_path_maps_under_local_root_and_requires_actual_file(tmp_path):
    checkpoint = _adapter(tmp_path)
    config = {"model_id": runtime.BABEL_ID, "model_revision": runtime.MODEL_SPECS[runtime.BABEL_ID][0],
              "stage": "trained", "checkpoint": checkpoint, "merge_adapter": False}
    assert runtime.validate_identity(config, "base", tmp_path)[2] is None
    tuned = {**config, "merge_adapter": True}
    assert runtime.validate_identity(tuned, "tuned", tmp_path)[2] == tmp_path / checkpoint.lstrip("/")
    for unsafe in ("/../outside", "/safe//path", "relative/path"):
        try:
            runtime.resolve_adapter({"checkpoint": unsafe}, tmp_path)
        except ValueError:
            pass
        else:
            raise AssertionError(f"unsafe checkpoint accepted: {unsafe}")


def test_peer_model_identity_is_base_only_and_pinned():
    model_id = "Qwen/Qwen3.5-35B-A3B"
    config = {"model_id": model_id, "model_revision": runtime.MODEL_SPECS[model_id][0], "stage": "peer", "merge_adapter": False}
    assert runtime.validate_identity(config, "base", ".") == (model_id, config["model_revision"], None)
    for invalid in ({**config, "model_revision": "latest"}, {**config, "checkpoint": "/adapter"}):
        try:
            runtime.validate_identity(invalid, "base", ".")
        except ValueError:
            pass
        else:
            raise AssertionError("un-pinned peer identity must be rejected")
    try:
        runtime.validate_identity(config, "tuned", ".")
    except ValueError:
        pass
    else:
        raise AssertionError("peer tuned inference must be rejected")


def test_health_is_not_ready_until_model_loaded_and_reports_runtime_identity():
    engine = runtime.InferenceEngine(".")
    health = engine.health()
    assert health["ready"] is False
    assert health["runtime"]["provider"] == "local"
    assert health["runtime"]["hardware"] == "B200"
    assert "identity" not in health["runtime"]
    assert health["model_id"] == health["model_revision"] == health["checkpoint"] == ""

    engine._model = object()
    engine._identity = {"model_id": runtime.BABEL_ID, "model_revision": runtime.MODEL_SPECS[runtime.BABEL_ID][0],
                        "checkpoint": "/recovery/v5/checkpoint-200", "mode": "tuned"}
    loaded = engine.health()
    assert loaded["ready"] is True
    assert loaded["model_id"] == runtime.BABEL_ID
    assert loaded["model_revision"] == runtime.MODEL_SPECS[runtime.BABEL_ID][0]
    assert loaded["checkpoint"] == "/recovery/v5/checkpoint-200"


def test_hardware_check_matches_declared_b200_or_fails_loud():
    cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda _index: "NVIDIA B200")
    assert runtime._require_b200(types.SimpleNamespace(cuda=cuda)) == "NVIDIA B200"
    cuda.get_device_name = lambda _index: "NVIDIA H100"
    try:
        runtime._require_b200(types.SimpleNamespace(cuda=cuda))
    except RuntimeError as exc:
        assert "requires B200" in str(exc)
    else:
        raise AssertionError("non-B200 hardware must be refused")


def test_preload_holds_lock_and_sets_ready_only_after_load(monkeypatch, tmp_path):
    engine = runtime.InferenceEngine(tmp_path)
    checkpoint = _adapter(tmp_path, "recovery/v5/checkpoint-200")
    config = {"model_id": runtime.BABEL_ID, "model_revision": runtime.MODEL_SPECS[runtime.BABEL_ID][0],
              "stage": "trained", "checkpoint": checkpoint, "merge_adapter": True}
    calls = []
    def fake_load(selected, mode):
        calls.append((selected, mode))
        engine._identity = runtime.exact_identity(selected, mode, tmp_path)
        engine._model = object()
    monkeypatch.setattr(engine, "_load", fake_load)
    assert engine.health()["ready"] is False
    engine.preload(config, "tuned")
    assert calls == [(config, "tuned")]
    assert engine.health()["ready"] is True


def test_model_loader_uses_local_audited_tokenizer_for_both_modes(monkeypatch, tmp_path):
    checkpoint = _adapter(tmp_path)
    config = {"model_id": runtime.BABEL_ID, "model_revision": runtime.MODEL_SPECS[runtime.BABEL_ID][0],
              "stage": "trained", "checkpoint": checkpoint}
    tokenizer_sources, loaded_models, merge_calls = [], [], []

    class FakeTokenizer:
        eos_token_id = 1
        def get_chat_template(self): return "set enable_thinking = false"
    class TokenizerFactory:
        @staticmethod
        def from_pretrained(source, **kwargs):
            tokenizer_sources.append((source, kwargs))
            return FakeTokenizer()
    class FakeModel:
        def named_parameters(self): return []
        def eval(self): return self
    class ImageModelFactory:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            loaded_models.append((model_id, kwargs))
            return FakeModel()
    class PeftFactory:
        @staticmethod
        def from_pretrained(model, source, *, is_trainable):
            assert is_trainable is False
            class Adapted(FakeModel):
                def merge_and_unload(self, *, safe_merge):
                    merge_calls.append((source, safe_merge))
                    return FakeModel()
            return Adapted()

    cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda _i: "NVIDIA B200", empty_cache=lambda: None)
    fake_torch = types.SimpleNamespace(cuda=cuda, bfloat16=object())
    halo = types.ModuleType("halo"); halo.__path__ = []
    halo_loading = types.ModuleType("halo.model_loading"); halo_loading.__path__ = []
    finalization = types.ModuleType("halo.model_loading.finalization")
    finalization.finalize_loaded_model = lambda _model: None
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = TokenizerFactory
    transformers.AutoModelForImageTextToText = ImageModelFactory
    peft = types.ModuleType("peft"); peft.PeftModel = PeftFactory
    for name, module in {"torch": fake_torch, "halo": halo, "halo.model_loading": halo_loading,
                         "halo.model_loading.finalization": finalization, "transformers": transformers,
                         "peft": peft}.items():
        monkeypatch.setitem(sys.modules, name, module)

    base_engine = runtime.InferenceEngine(tmp_path)
    base_engine._load({**config, "merge_adapter": False}, "base")
    tuned_engine = runtime.InferenceEngine(tmp_path)
    tuned_engine._load({**config, "merge_adapter": True}, "tuned")
    expected = str(tmp_path / checkpoint.lstrip("/"))
    assert [source for source, _ in tokenizer_sources] == [expected, expected]
    assert len(loaded_models) == 2 and all(item[0] == runtime.BABEL_ID for item in loaded_models)
    assert all(item[1]["revision"] == runtime.MODEL_SPECS[runtime.BABEL_ID][0] for item in loaded_models)
    assert merge_calls == [(expected, True)]


def test_cli_preloads_runtime_identity_before_listening_and_defaults_to_tuned(monkeypatch, tmp_path):
    runtime_file = tmp_path / "runtime.json"
    runtime_file.write_text(json.dumps({"model_id": runtime.BABEL_ID,
        "model_revision": runtime.MODEL_SPECS[runtime.BABEL_ID][0], "checkpoint": "/recovery/v5/checkpoint-200",
        "stage": "trained"}))
    calls = []

    class FakeEngine:
        def __init__(self, adapter_root): calls.append(("engine", adapter_root))
        def preload(self, config, mode): calls.append(("preload", dict(config), mode))

    class FakeServer:
        def __init__(self, address, handler): calls.append(("server", address, handler))
        def serve_forever(self): calls.append(("serve",))
        def server_close(self): calls.append(("close",))

    monkeypatch.setattr(runtime, "InferenceEngine", FakeEngine)
    monkeypatch.setattr(runtime, "ThreadingHTTPServer", FakeServer)
    monkeypatch.setattr(sys, "argv", ["brev_runtime.py", "--runtime", str(runtime_file)])
    runtime.main()
    assert calls[0] == ("engine", "/mnt/halo")
    assert calls[1][0] == "preload" and calls[1][2] == "tuned"
    assert calls[1][1]["merge_adapter"] is True
    assert calls[2][0:2] == ("server", ("127.0.0.1", 8788))
    assert calls.index(("serve",)) > 2


def test_source_has_no_modal_dependency():
    assert "import modal" not in Path(runtime.__file__).read_text(encoding="utf-8")


def test_request_validation_rejects_invalid_identity_before_loading(tmp_path):
    engine = runtime.InferenceEngine(tmp_path)
    body = {"model_id": "other/model", "model_revision": "x", "stage": "peer"}
    request = {"messages": [{"role": "user", "content": "hi"}], "mode": "base"}
    try:
        engine.analyze(json.dumps(body), json.dumps(request))
    except ValueError as exc:
        assert "model_id" in str(exc)
    else:
        raise AssertionError("unsupported model reached model loader")
