"""#10: honest metrics, the same for the shipped model and the new one.

Pure numpy, so these run in CI without the ML dependencies.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from ml.evaluate import mae, median_abs_pct_error, share_within, summary

ROOT = Path(__file__).resolve().parents[1]

Y = np.array([100.0, 200.0, 400.0, 1000.0])
PRED = np.array([110.0, 150.0, 400.0, 1300.0])
# Errors 10, 50, 0, 300 -> MAE 90. Percent errors 10, 25, 0, 30 -> median 17.5.
# Within 20%: 10 and 0 -> 2 of 4.


def test_mae_by_hand():
    assert mae(Y, PRED) == pytest.approx(90.0)


def test_median_abs_pct_error_by_hand():
    assert median_abs_pct_error(Y, PRED) == pytest.approx(17.5)


def test_share_within_20_pct_by_hand():
    assert share_within(Y, PRED, 20) == pytest.approx(0.5)
    assert share_within(Y, PRED, 25) == pytest.approx(0.75)  # 25% counts as within


def test_summary_rounds_and_counts():
    assert summary(Y, PRED) == {
        "n_rows": 4,
        "median_abs_pct_error": 17.5,
        "mae": 90.0,
        "share_within_20_pct": 0.5,
    }


def test_summary_refuses_non_positive_prices():
    with pytest.raises(ValueError):
        summary(np.array([100.0, 0.0]), np.array([90.0, 10.0]))


def test_summary_of_no_rows_is_none():
    assert summary(np.array([]), np.array([])) is None


NUMBERS = {"n_rows": int, "median_abs_pct_error": float, "mae": float, "share_within_20_pct": float}


def _check_summary(s):
    assert set(s) == set(NUMBERS)
    for key, kind in NUMBERS.items():
        assert isinstance(s[key], (int, float) if kind is float else int), key
    assert s["n_rows"] > 0
    assert 0 <= s["share_within_20_pct"] <= 1


def test_committed_metrics_match_the_schema():
    m = json.loads((ROOT / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assert set(m) - {"references"} == {"note", "currency", "n_train_rows", "test_set", "models", "experiments", "interval"}
    for ref in m.get("references", []):  # offline-only scores, like TabPFN (#11)
        assert {"name", "description", "overall"} <= set(ref)
        assert ref["overall"]["n_rows"] == m["test_set"]["n_rows"], ref["name"]
    assert m["currency"] == "EUR"
    assert set(m["test_set"]) == {"n_rows", "n_rows_outside_input_ranges", "rule"}
    assert set(m["models"]) == {"baseline", "candidate"}
    for name, model in m["models"].items():
        assert set(model) == {"description", "weights_sha256", "overall", "by_location"}, name
        assert len(model["weights_sha256"]) == 64
        _check_summary(model["overall"])
        assert model["overall"]["n_rows"] == m["test_set"]["n_rows"]
        assert 1 <= len(model["by_location"]) <= 20
        for s in model["by_location"].values():
            _check_summary(s)
    for e in m["experiments"]:
        assert set(e) == {"name", "description", "overall"}
        _check_summary(e["overall"])
    # #12: a new model ships only if its median error is no worse than the one it replaced.
    assert (m["models"]["candidate"]["overall"]["median_abs_pct_error"]
            <= m["models"]["baseline"]["overall"]["median_abs_pct_error"])
    # Same test rows for both models.
    assert m["models"]["baseline"]["by_location"].keys() == m["models"]["candidate"]["by_location"].keys()
    for loc, s in m["models"]["baseline"]["by_location"].items():
        assert s["n_rows"] == m["models"]["candidate"]["by_location"][loc]["n_rows"]
