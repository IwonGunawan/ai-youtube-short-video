"""Benchmark faster-whisper models: WER, RTF, peak VRAM (ROADMAP P0-7).

Usage:
    python -m scripts.bench_asr <audio_or_video> <reference.txt> \
        --models small medium large-v3 [--device auto|cpu|cuda]

The reference file holds the expected transcript (plain text). WER is
computed with jiwer on normalized (lowercased, punctuation-stripped) text.
Peak VRAM is sampled via nvidia-smi when available; otherwise shown as n/a.
The owner picks the default WHISPER_MODEL from this table.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Allow running as `python scripts/bench_asr.py ...` too.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.transcriber import resolve_compute_type, resolve_device, transcribe  # noqa: E402


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _audio_duration_sec(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def _peak_vram_mb() -> float | None:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    out = subprocess.run(
        [nvidia_smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    )
    if out.returncode != 0:
        return None
    try:
        return float(out.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark Whisper ASR models (WER/RTF/VRAM)")
    p.add_argument("audio", help="Audio or video file to transcribe")
    p.add_argument("reference", help="Reference transcript (.txt)")
    p.add_argument("--models", nargs="+", default=["small", "medium", "large-v3"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--language", default=None, help="Force language code, e.g. id")
    args = p.parse_args(argv)

    try:
        import jiwer
    except ImportError:
        print("jiwer is required: pip install -r requirements-dev.txt", file=sys.stderr)
        return 1

    audio = Path(args.audio)
    if not audio.exists():
        print(f"Audio not found: {audio}", file=sys.stderr)
        return 1
    reference = _normalize(Path(args.reference).read_text(encoding="utf-8"))
    duration = _audio_duration_sec(audio)
    device = resolve_device(args.device)
    compute = resolve_compute_type("auto", device)

    print(f"{'model':<12} {'device':<7} {'compute':<14} {'WER':>7} {'RTF':>7} {'peakVRAM':>10}")
    print("-" * 62)
    for model_size in args.models:
        before = _peak_vram_mb() or 0.0
        t0 = time.time()
        segments = transcribe(audio, model_size=model_size, device=device,
                              compute_type=compute, language=args.language)
        elapsed = time.time() - t0
        after = _peak_vram_mb()
        peak = (after - before) if after is not None else None

        hypothesis = _normalize(" ".join(s.text for s in segments))
        wer = jiwer.wer(reference, hypothesis) if reference else float("nan")
        rtf = elapsed / duration if duration > 0 else float("nan")
        peak_str = f"{peak:.0f} MB" if peak is not None else "n/a"
        print(f"{model_size:<12} {device:<7} {compute:<14} {wer:>7.3f} {rtf:>7.3f} {peak_str:>10}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
