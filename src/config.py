"""Central config: load .env once, expose typed getters (ROADMAP P0-2).

Whisper settings (new names win, old LOCAL_WHISPER_* kept as aliases):
  WHISPER_MODEL=auto|tiny|base|small|medium|large-v3
  WHISPER_DEVICE=auto|cpu|cuda
  WHISPER_COMPUTE_TYPE=auto|float16|int8|int8_float16
"""

from __future__ import annotations

import os
import shutil
import subprocess

from dotenv import load_dotenv

load_dotenv()

# Bump whenever HIGHLIGHT_PROMPT / CONTENT_TYPE_PROMPT semantics change (P0-6).
PROMPT_VERSION = "highlights-v1"


def get_env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def get_whisper_model_setting() -> str:
    return get_env("WHISPER_MODEL") or get_env("LOCAL_WHISPER_MODEL", "auto")


def get_whisper_device_setting() -> str:
    return get_env("WHISPER_DEVICE") or get_env("LOCAL_WHISPER_DEVICE", "auto")


def get_whisper_compute_type_setting() -> str:
    return get_env("WHISPER_COMPUTE_TYPE", "auto")


def detect_vram_gb() -> float | None:
    """Total GPU VRAM in GB via nvidia-smi; None when unavailable."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        out = subprocess.run(
            [nvidia_smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    try:
        return int(out.stdout.strip().splitlines()[0]) / 1024
    except (ValueError, IndexError):
        return None


def resolve_whisper_model(
    setting: str,
    *,
    device: str = "cpu",
    vram_gb: float | None = None,
) -> str:
    """Resolve WHISPER_MODEL=auto to a concrete model (ROADMAP P0-2 heuristic)."""
    setting = (setting or "auto").strip().lower()
    if setting != "auto":
        return setting
    if device != "cuda":
        return "small"
    if vram_gb is None:
        vram_gb = detect_vram_gb()
    if vram_gb is None:
        return "small"
    if vram_gb >= 10:
        return "large-v3"
    if vram_gb >= 6:
        return "large-v3"
    if vram_gb >= 4:
        return "medium"
    return "small"


def get_whisper_model(device: str = "cpu", vram_gb: float | None = None) -> str:
    return resolve_whisper_model(
        get_whisper_model_setting(), device=device, vram_gb=vram_gb
    )
