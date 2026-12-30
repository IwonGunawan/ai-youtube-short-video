"""P0-7: SRT build/parse round-trip."""

from pathlib import Path

from src.transcriber import Segment
from src.subtitles import build_srt, _parse_srt


def test_build_srt_clips_to_window_and_roundtrips(tmp_path: Path):
    segments = [
        Segment(start=0.0, end=2.0, text="hello world"),
        Segment(start=2.5, end=4.0, text="second cue"),
        Segment(start=20.0, end=22.0, text="outside window"),
    ]
    out = tmp_path / "clip.srt"
    build_srt(segments, start=1.0, end=6.0, path=out)

    text = out.read_text()
    assert "outside window" not in text

    cues = _parse_srt(out)
    assert cues, "expected at least one cue"
    # cues are relative to clip start; first cue clipped to window start
    assert cues[0][0] == 0.0
    assert "hello world" in cues[0][2]
    assert all(e > s for s, e, _ in cues)


def test_find_font_prefers_bundled_font():
    # P0-4: bundled OFL font in fonts/ wins over OS fonts (works on Windows too)
    import src.subtitles as subs

    subs._font_path = None
    found = Path(subs._find_font())
    assert found.exists()
    assert found.parent.name == "fonts"


def test_parse_srt_empty(tmp_path: Path):
    p = tmp_path / "empty.srt"
    p.write_text("")
    assert _parse_srt(p) == []
