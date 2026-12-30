"""P0-6: cache keys invalidate on model/provider/prompt changes, not otherwise."""

from pathlib import Path

from src.analyzer import Highlight
from src.cache import (
    load_highlights,
    load_segments,
    save_highlights,
    save_segments,
    segments_cache_key,
    highlights_cache_key,
)
from src.transcriber import Segment


def _video(tmp_path: Path) -> Path:
    p = tmp_path / "video.mp4"
    p.write_bytes(b"fake-video-bytes")
    return p


def test_segments_key_changes_with_model_and_language(tmp_path):
    v = _video(tmp_path)
    k1 = segments_cache_key(v, model="base", language=None)
    assert k1 == segments_cache_key(v, model="base", language=None)
    assert k1 != segments_cache_key(v, model="small", language=None)
    assert k1 != segments_cache_key(v, model="base", language="id")


def test_segments_roundtrip_and_invalidation(tmp_path):
    v = _video(tmp_path)
    segs = [Segment(start=0.0, end=1.0, text="hi")]
    save_segments(v, tmp_path, segs, model="base", language=None)
    assert load_segments(v, tmp_path, model="base", language=None) == segs
    # different whisper model must miss
    assert load_segments(v, tmp_path, model="large-v3", language=None) is None


def test_highlights_key_ignores_nothing_except_n(tmp_path):
    v = _video(tmp_path)
    base = dict(provider="gemini", model="m-x", prompt_version="v1",
                min_sec=20, max_sec=40)
    k1 = highlights_cache_key(v, n=3, segments_key="seg", **base)
    assert k1 == highlights_cache_key(v, n=3, segments_key="seg", **base)
    assert k1 != highlights_cache_key(v, n=5, segments_key="seg", **base)
    assert k1 != highlights_cache_key(
        v, n=3, segments_key="seg", **{**base, "provider": "openai"})
    assert k1 != highlights_cache_key(
        v, n=3, segments_key="seg", **{**base, "prompt_version": "v2"})


def test_highlights_roundtrip_and_invalidation(tmp_path):
    v = _video(tmp_path)
    hls = [Highlight(start=0, end=30, score=80, reason="r", title="t")]
    kw = dict(provider="gemini", model="m-x", prompt_version="v1",
              min_sec=20, max_sec=40)
    save_highlights(v, tmp_path, hls, max_clips=3, **kw)
    assert load_highlights(v, tmp_path, max_clips=3, **kw) == hls
    assert load_highlights(v, tmp_path, max_clips=3,
                           **{**kw, "model": "other"}) is None
    assert load_highlights(v, tmp_path, max_clips=4, **kw) is None
