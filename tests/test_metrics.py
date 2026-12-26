import pytest

from benchsight.metrics import BUDGETS, brier_alc, brier_score, calibration_ece


def test_constant_half_has_quarter_brier_and_alc():
    assert brier_score([0, 1, 1, 0], [0.5] * 4) == pytest.approx(0.25)
    assert brier_alc({budget: 0.25 for budget in BUDGETS}) == pytest.approx(0.25)
    assert calibration_ece([0, 1], [0.5, 0.5]) == pytest.approx(0.0)


def test_alc_requires_exact_budget_grid():
    with pytest.raises(ValueError, match="Expected budgets"):
        brier_alc({0: 0.25})
