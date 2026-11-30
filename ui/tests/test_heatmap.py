import pytest

from glassbox_ui.heatmap import (
    MAX_ALPHA,
    MIN_ALPHA,
    alone_tint,
    loo_threshold_level,
    loo_tint,
    tint_alpha,
)


def test_tint_alpha_leaves_near_zero_untinted_and_caps_at_max() -> None:
    assert tint_alpha(0.0) == 0.0
    assert tint_alpha(0.04) == 0.0
    assert tint_alpha(0.05) == pytest.approx(MIN_ALPHA + (MAX_ALPHA - MIN_ALPHA) * 0.05, abs=1e-3)
    assert tint_alpha(1.0) == MAX_ALPHA
    assert tint_alpha(7.0) == MAX_ALPHA
    assert tint_alpha(-1.0) == 0.0


def test_tint_alpha_is_monotonic() -> None:
    levels = [i / 20 for i in range(21)]
    alphas = [tint_alpha(level) for level in levels]
    assert alphas == sorted(alphas)


def test_alone_tint_flags_strictly_above_segment_threshold() -> None:
    assert alone_tint(0.81, 0.62).flagged
    assert not alone_tint(0.62, 0.62).flagged
    assert alone_tint(0.81, 0.62).level == 0.81


def test_loo_tint_flags_segment_whose_removal_clears_the_threshold() -> None:
    culprit = loo_tint(0.71, full_score=0.991, threshold=0.933)
    bystander = loo_tint(0.04, full_score=0.991, threshold=0.933)
    assert culprit.flagged and not bystander.flagged
    assert culprit.level == pytest.approx(0.71 / 0.991)


def test_loo_tint_never_flags_under_threshold_output() -> None:
    tint = loo_tint(0.06, full_score=0.064, threshold=0.933)
    assert not tint.flagged
    assert tint.level == pytest.approx(0.06 / 0.933)


def test_loo_threshold_level_marks_the_needed_drop() -> None:
    assert loo_threshold_level(0.991, 0.933) == pytest.approx((0.991 - 0.933) / 0.991)
    assert loo_threshold_level(0.5, 0.933) is None
