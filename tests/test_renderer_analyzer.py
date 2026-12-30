"""P0-7: face crop expression + highlight overlap dedupe."""

from src.renderer import _build_face_crop_expr
from src.analyzer import Highlight, _dedupe, _overlaps


def test_face_crop_expr_none_without_keyframes():
    assert _build_face_crop_expr([], duration=10.0) is None


def test_face_crop_expr_single_keyframe_is_constant():
    assert _build_face_crop_expr([(0.0, 0.5)], duration=10.0) == "0.5000"


def test_face_crop_expr_interpolates_between_close_keyframes():
    expr = _build_face_crop_expr([(0.0, 0.2), (1.0, 0.8)], duration=1.0)
    assert expr is not None
    assert "0.2000" in expr and "0.8000" in expr


def test_face_crop_expr_holds_over_long_gap():
    # gap >> HOLD_MAX_GAP (2.5s): piece is a constant hold, not a slope to 0.9
    expr = _build_face_crop_expr([(0.0, 0.2), (10.0, 0.9)], duration=10.0)
    assert expr is not None
    assert "(0.2000)" in expr


def test_overlap_dedupe_keeps_higher_score():
    a = Highlight(start=0, end=30, score=90, reason="", title="a")
    b = Highlight(start=10, end=40, score=50, reason="", title="b")
    c = Highlight(start=100, end=130, score=10, reason="", title="c")
    kept = _dedupe([b, c, a])
    assert [h.title for h in kept] == ["a", "c"]


def test_overlaps_threshold():
    a = Highlight(start=0, end=30, score=1, reason="", title="a")
    b = Highlight(start=28, end=50, score=1, reason="", title="b")  # 2s overlap
    assert _overlaps(a, b, 5.0) is False
    assert _overlaps(a, b, 1.0) is True
