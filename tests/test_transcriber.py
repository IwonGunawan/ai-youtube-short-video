"""P0-1/P0-2: no torch dependency; device/compute resolution without torch."""

import src.transcriber as transcriber
import src.config as config


def test_transcriber_source_has_no_torch_import():
    src = open(transcriber.__file__).read()
    assert "import torch" not in src
    assert "from torch" not in src


def test_resolve_device_explicit_passthrough():
    assert transcriber.resolve_device("cpu") == "cpu"
    assert transcriber.resolve_device("cuda") == "cuda"


def test_resolve_device_auto_uses_cuda_count(monkeypatch):
    monkeypatch.setattr(transcriber, "detect_cuda_device_count", lambda: 1)
    assert transcriber.resolve_device("auto") == "cuda"
    monkeypatch.setattr(transcriber, "detect_cuda_device_count", lambda: 0)
    assert transcriber.resolve_device("auto") == "cpu"


def test_resolve_compute_type_defaults():
    assert transcriber.resolve_compute_type("auto", "cuda") == "float16"
    assert transcriber.resolve_compute_type("auto", "cpu") == "int8"
    assert transcriber.resolve_compute_type("int8_float16", "cuda") == "int8_float16"
    assert transcriber.resolve_compute_type(None, "cpu") == "int8"


def test_auto_whisper_model_by_vram():
    # (device, vram_gb) -> model, per ROADMAP P0-2 heuristic
    assert config.resolve_whisper_model("auto", device="cuda", vram_gb=16) == "large-v3"
    assert config.resolve_whisper_model("auto", device="cuda", vram_gb=8) == "large-v3"
    assert config.resolve_whisper_model("auto", device="cuda", vram_gb=5) in ("medium", "small")
    assert config.resolve_whisper_model("auto", device="cpu", vram_gb=None) == "small"
    assert config.resolve_whisper_model("base", device="cpu", vram_gb=None) == "base"


def test_whisper_env_aliases(monkeypatch):
    monkeypatch.setenv("LOCAL_WHISPER_MODEL", "medium")
    assert config.get_whisper_model_setting() == "medium"
    monkeypatch.setenv("WHISPER_MODEL", "small")
    assert config.get_whisper_model_setting() == "small"  # new name wins
    monkeypatch.delenv("WHISPER_MODEL")
    monkeypatch.setenv("LOCAL_WHISPER_DEVICE", "cpu")
    assert config.get_whisper_device_setting() == "cpu"
