"""Cache pipeline results to avoid reprocessing (ROADMAP P0-6).

Keys are stored inside the JSON and compared on load:
- segments:  hash(file size + mtime + whisper model + language)
- highlights: hash(segments key + provider + model + prompt version + n
                   + min/max seconds)
Changing the whisper model invalidates segments; changing provider/model/
prompt invalidates highlights but not segments.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .analyzer import Highlight
from .transcriber import Segment


def _hash(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def segments_cache_key(video_path: Path, model: str, language: str | None) -> str:
    try:
        st = video_path.stat()
        size, mtime = st.st_size, int(st.st_mtime)
    except OSError:
        size, mtime = 0, 0
    return _hash({
        "size": size,
        "mtime": mtime,
        "whisper_model": model,
        "language": language or "",
    })


def highlights_cache_key(
    video_path: Path,
    *,
    segments_key: str,
    provider: str,
    model: str,
    prompt_version: str,
    n: int,
    min_sec: int,
    max_sec: int,
) -> str:
    _ = video_path  # highlights live in the same per-video cache dir
    return _hash({
        "segments_key": segments_key,
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "n": n,
        "min_sec": min_sec,
        "max_sec": max_sec,
    })


def _cache_dir(video_path: Path, output_dir: Path) -> Path:
    stem = video_path.stem
    d = output_dir / f".cache_{stem}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_segments(
    video_path: Path,
    output_dir: Path,
    model: str,
    language: str | None = None,
) -> list[Segment] | None:
    p = _cache_dir(video_path, output_dir) / "segments.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    # Legacy format (bare list, no key) can no longer be verified -> miss.
    if not isinstance(data, dict) or data.get("cache_key") != segments_cache_key(
        video_path, model, language
    ):
        return None
    return [Segment(**s) for s in data["segments"]]


def save_segments(
    video_path: Path,
    output_dir: Path,
    segments: list[Segment],
    model: str,
    language: str | None = None,
) -> None:
    p = _cache_dir(video_path, output_dir) / "segments.json"
    p.write_text(json.dumps({
        "cache_key": segments_cache_key(video_path, model, language),
        "whisper_model": model,
        "language": language or "",
        "segments": [vars(s) for s in segments],
    }, indent=2))


def load_highlights(
    video_path: Path,
    output_dir: Path,
    max_clips: int,
    *,
    segments_key: str = "",
    provider: str = "",
    model: str = "",
    prompt_version: str = "",
    min_sec: int = 20,
    max_sec: int = 40,
) -> list[Highlight] | None:
    p = _cache_dir(video_path, output_dir) / "highlights.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    expected = highlights_cache_key(
        video_path, segments_key=segments_key, provider=provider, model=model,
        prompt_version=prompt_version, n=max_clips, min_sec=min_sec, max_sec=max_sec,
    )
    if data.get("cache_key") != expected:
        return None
    return [Highlight(**h) for h in data["highlights"]]


def save_highlights(
    video_path: Path,
    output_dir: Path,
    highlights: list[Highlight],
    max_clips: int,
    *,
    segments_key: str = "",
    provider: str = "",
    model: str = "",
    prompt_version: str = "",
    min_sec: int = 20,
    max_sec: int = 40,
) -> None:
    p = _cache_dir(video_path, output_dir) / "highlights.json"
    p.write_text(json.dumps({
        "cache_key": highlights_cache_key(
            video_path, segments_key=segments_key, provider=provider,
            model=model, prompt_version=prompt_version, n=max_clips,
            min_sec=min_sec, max_sec=max_sec,
        ),
        "max_clips": max_clips,
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "highlights": [vars(h) for h in highlights],
    }, indent=2))
