import sys
import types

import pytest

from backend.app.adapters.device import resolve_torch_device
from backend.app.adapters.embeddings import SentenceTransformerEmbedder


def _fake_torch(cuda_available: bool) -> types.ModuleType:
    module = types.ModuleType("torch")
    module.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)  # type: ignore[attr-defined]
    return module


@pytest.mark.parametrize("value", [None, "", "auto", "AUTO", " auto "])
def test_auto_lets_the_library_choose(value: str | None) -> None:
    assert resolve_torch_device(value) is None


def test_cpu_is_passed_through() -> None:
    assert resolve_torch_device("cpu") == "cpu"


def test_cuda_is_kept_when_a_gpu_is_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(True))
    assert resolve_torch_device("cuda") == "cuda"


def test_cuda_falls_back_to_cpu_without_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(False))
    monkeypatch.setattr(
        "backend.app.adapters.device.logger",
        types.SimpleNamespace(warning=lambda message, *args: warnings.append(message % args)),
    )
    assert resolve_torch_device("cuda") == "cpu"
    assert len(warnings) == 1 and "using cpu" in warnings[0]


def test_embedder_passes_configured_device_to_sentence_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    class FakeSentenceTransformer:
        def __init__(self, name: str, **kwargs: object) -> None:
            calls.append({"name": name, **kwargs})
            self.device = kwargs.get("device")

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    SentenceTransformerEmbedder(device="cpu")
    SentenceTransformerEmbedder(device="auto")

    assert calls == [
        {"name": "BAAI/bge-m3", "device": "cpu"},
        {"name": "BAAI/bge-m3", "device": None},
    ]
