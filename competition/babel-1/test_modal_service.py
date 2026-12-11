import importlib.util
import sys
import types
from pathlib import Path


class _Image:
    @classmethod
    def from_registry(cls, *_args, **_kwargs):
        return cls()

    def entrypoint(self, *_args, **_kwargs):
        return self

    def env(self, *_args, **_kwargs):
        return self


class _Volume:
    @classmethod
    def from_name(cls, *_args, **_kwargs):
        return cls()


class _App:
    def __init__(self, *_args, **_kwargs):
        pass

    def cls(self, **_kwargs):
        return lambda value: value

    def local_entrypoint(self, **_kwargs):
        return lambda value: value


def _decorator(*_args, **_kwargs):
    return lambda value: value


def load_service(monkeypatch):
    fake_modal = types.SimpleNamespace(
        App=_App, Image=_Image, Volume=_Volume,
        parameter=lambda **_kwargs: object(), enter=_decorator,
        method=_decorator, local_entrypoint=_decorator,
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    path = Path(__file__).parent / "modal_service.py"
    spec = importlib.util.spec_from_file_location("babel1_modal_service_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_registry_uses_each_model_family_loader(monkeypatch):
    service = load_service(monkeypatch)
    causal = type("Causal", (), {})
    image_text = type("ImageText", (), {})
    transformers = types.SimpleNamespace(AutoModelForCausalLM=causal, AutoModelForImageTextToText=image_text)
    assert service._model_class(transformers, "Qwen/Qwen3.6-35B-A3B") is image_text
    assert service._model_class(transformers, "Qwen/Qwen3.5-35B-A3B") is image_text
    assert service._model_class(transformers, "Qwen/Qwen3-30B-A3B-Instruct-2507") is causal


def test_unknown_model_cannot_fall_through_to_a_loader(monkeypatch):
    service = load_service(monkeypatch)
    try:
        service._model_class(types.SimpleNamespace(), "other/model")
    except ValueError as exc:
        assert "unsupported fixed model ID" in str(exc)
    else:
        raise AssertionError("unregistered models must fail before loading")


def test_merged_adapter_pool_is_tuned_only_and_base_pool_is_unmodified(monkeypatch):
    service = load_service(monkeypatch)
    service._validate_pool_mode(service.MODEL_ID, False, "base")
    service._validate_pool_mode(service.MODEL_ID, True, "tuned")
    for model_id, merge, mode in (
        (service.MODEL_ID, True, "base"),
        (service.MODEL_ID, False, "tuned"),
        ("Qwen/Qwen3.5-35B-A3B", True, "base"),
    ):
        try:
            service._validate_pool_mode(model_id, merge, mode)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid pool/mode combination accepted: {model_id} {merge} {mode}")


def test_adapter_merge_uses_peft_safe_merge_and_returns_unwrapped_model(monkeypatch):
    service = load_service(monkeypatch)
    calls = []
    class Parameter:
        def numel(self):
            return 7
    class Model:
        def named_parameters(self):
            return [("lora_A.weight", Parameter())]
        def merge_and_unload(self, *, safe_merge):
            calls.append(safe_merge)
            return "merged-model"
    class Peft:
        @staticmethod
        def from_pretrained(model, adapter_dir, *, is_trainable):
            assert model == "base-model" and adapter_dir == "/adapter" and is_trainable is False
            return Model()
    assert service._merge_adapter("base-model", Peft, "/adapter") == ("merged-model", 7)
    assert calls == [True]
