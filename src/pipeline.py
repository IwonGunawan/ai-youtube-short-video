"""Full pipeline: download → transcribe → analyze → render."""

from __future__ import annotations

import re
from pathlib import Path

from .downloader import download, is_youtube_url
from .transcriber import transcribe, resolve_device, resolve_model
from .analyzer import (
    HIGHLIGHT_MAX_SEC,
    HIGHLIGHT_MIN_SEC,
    detect_highlights,
    llm_model_name,
    llm_provider_name,
)
from .config import PROMPT_VERSION
from .face_detect import detect_face_centers, detect_all_faces, speaker_keyframes
from .diarization import diarize
from .renderer import render_clip
from .subtitles import build_srt
from .cache import (
    load_segments,
    save_segments,
    load_highlights,
    save_highlights,
    segments_cache_key,
)


def _sanitize_filename(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    name = re.sub(r"\s+", "_", name).strip("_")
    return name[:80]


def run_pipeline(
    target: str,
    n: int = 3,
    ratio: str = "9:16",
    resolution: int = 720,
    language: str | None = None,
    output_dir: Path | None = None,
    force: bool = False,
    subtitles: bool = True,
    face_tracking: str = "largest",
    diarize_speakers: int | None = None,
) -> list[Path]:
    output_dir = output_dir or Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Downloading video...")
    if is_youtube_url(target):
        video_path = download(target, resolution=resolution, out_dir=output_dir)
    else:
        video_path = Path(target)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {target}")

    whisper_model = resolve_model(None, resolve_device(None))
    seg_key = segments_cache_key(video_path, whisper_model, language)

    print(f"[2/4] Transcribing (whisper)...")
    cached_segments = None if force else load_segments(
        video_path, output_dir, model=whisper_model, language=language
    )
    if cached_segments is not None:
        segments = cached_segments
        print(f"  -> {len(segments)} segments (cached)")
    else:
        segments = transcribe(video_path, model_size=whisper_model, language=language)
        save_segments(video_path, output_dir, segments, model=whisper_model, language=language)
        print(f"  -> {len(segments)} segments")

    hl_kwargs = dict(
        segments_key=seg_key,
        provider=llm_provider_name(),
        model=llm_model_name(),
        prompt_version=PROMPT_VERSION,
        min_sec=HIGHLIGHT_MIN_SEC,
        max_sec=HIGHLIGHT_MAX_SEC,
    )
    print(f"[3/4] Analyzing highlights (LLM)...")
    cached_highlights = None if force else load_highlights(
        video_path, output_dir, max_clips=n, **hl_kwargs
    )
    if cached_highlights is not None:
        highlights = cached_highlights
        print(f"  -> {len(highlights)} highlights found (cached)")
    else:
        highlights = detect_highlights(segments, max_clips=n)
        save_highlights(video_path, output_dir, highlights, max_clips=n, **hl_kwargs)
        print(f"  -> {len(highlights)} highlights found")

    if not highlights:
        print("  No highlights found. Try different video or adjust settings.")
        return []

    print(f"[4/4] Rendering clips...")
    rendered: list[Path] = []
    for i, hl in enumerate(highlights, 1):
        title = _sanitize_filename(hl.title)
        out_file = output_dir / f"clip_{i:02d}_{title}.mp4"
        print(f"  [{i}/{len(highlights)}] {hl.title} ({hl.start:.1f}s - {hl.end:.1f}s) score={hl.score}")
        try:
            face_kfs = None
            if ratio == "9:16":
                face_kfs = _face_keyframes(video_path, hl.start, hl.end, face_tracking, diarize_speakers)
            srt_path = None
            if subtitles:
                srt_path = output_dir / f"clip_{i:02d}_{title}.srt"
                build_srt(segments, hl.start, hl.end, srt_path)
            render_clip(video_path, hl.start, hl.end, out_file, ratio=ratio, resolution=resolution, face_keyframes=face_kfs, subtitles_path=srt_path)
            rendered.append(out_file)
            print(f"    -> saved {out_file.name}")
        except Exception as e:
            print(f"    -> FAILED: {e}")

    print(f"\nDone. {len(rendered)}/{len(highlights)} clips saved to {output_dir}/")
    return rendered


def _face_keyframes(
    video_path: Path,
    start: float,
    end: float,
    strategy: str,
    diarize_speakers: int | None,
) -> list[tuple[float, float]]:
    if strategy == "speaker":
        turns = diarize(video_path, start, end, n_speakers=diarize_speakers)
        faces = detect_all_faces(video_path, start, end)
        return speaker_keyframes(faces, turns, clip_start=start)
    return detect_face_centers(video_path, start, end, strategy=strategy)
