"""Transcribe video with faster-whisper.

Device detection uses ctranslate2 (a faster-whisper dependency), never torch
(ROADMAP P0-1). Model/device/compute selection comes from src.config (P0-2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from faster_whisper import WhisperModel

from .config import (
    get_whisper_compute_type_setting,
    get_whisper_device_setting,
    get_whisper_model,
)


@dataclass
class Segment:
    start: float
    end: float
    text: str


def detect_cuda_device_count() -> int:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count()
    except Exception:
        return 0


def resolve_device(device: str | None = None) -> str:
    device = (device or get_whisper_device_setting()).strip().lower()
    if device in ("cpu", "cuda"):
        return device
    # "auto" (or anything unknown): cuda only when ctranslate2 sees a GPU
    return "cuda" if detect_cuda_device_count() > 0 else "cpu"


def resolve_compute_type(compute_type: str | None, device: str) -> str:
    setting = (compute_type or get_whisper_compute_type_setting()).strip().lower()
    if setting and setting != "auto":
        return setting
    return "float16" if device == "cuda" else "int8"


def resolve_model(model_size: str | None, device: str) -> str:
    if model_size:
        return model_size
    return get_whisper_model(device=device)


def _load_model(
    model_size: str, device: str, compute_type: str
) -> tuple[WhisperModel, str, str]:
    """Load the model; on CUDA failure fall back to CPU and report that."""
    try:
        return WhisperModel(model_size, device=device, compute_type=compute_type), device, compute_type
    except Exception as exc:
        if device != "cuda":
            raise
        # CUDA libraries (cuBLAS/cuDNN) missing or broken: fall back to CPU
        # instead of crashing a fresh install (ROADMAP P0-1 done criteria).
        print(
            f"  [whisper] CUDA model load failed ({exc}); "
            "falling back to CPU int8. Check CUDA/cuDNN libraries for GPU use."
        )
        return WhisperModel(model_size, device="cpu", compute_type="int8"), "cpu", "int8"


def transcribe(
    video_path: Path,
    model_size: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    language: str | None = None,
) -> list[Segment]:
    resolved_device = resolve_device(device)
    resolved_model = resolve_model(model_size, resolved_device)
    resolved_compute = resolve_compute_type(compute_type, resolved_device)

    model, resolved_device, resolved_compute = _load_model(
        resolved_model, resolved_device, resolved_compute
    )

    segments_iter, info = model.transcribe(
        str(video_path),
        language=language if language else None,
        beam_size=5,
        vad_filter=True,
    )

    detected = getattr(info, "language", None)
    prob = getattr(info, "language_probability", None)
    prob_str = f"{prob:.2f}" if isinstance(prob, (int, float)) else "?"
    print(
        f"  [whisper] model={resolved_model} device={resolved_device} "
        f"compute_type={resolved_compute} language={detected} prob={prob_str}"
    )

    segments: list[Segment] = []
    for seg in segments_iter:
        segments.append(Segment(start=seg.start, end=seg.end, text=seg.text.strip()))

    return segments
