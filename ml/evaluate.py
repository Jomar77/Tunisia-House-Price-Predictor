"""Honest error measures for a price model (#10). numpy only.

R² is dominated by a few very large listings, so these are the numbers to read:
the median percentage error, the mean absolute error and the share of estimates
within 20% of the real price.
"""

from __future__ import annotations

import numpy as np

WITHIN_PCT = 20


def _pct_errors(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.abs(pred - y) / y * 100


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - y)))


def median_abs_pct_error(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.median(_pct_errors(y, pred)))


def share_within(y: np.ndarray, pred: np.ndarray, pct: float = WITHIN_PCT) -> float:
    return float(np.mean(_pct_errors(y, pred) <= pct))


def summary(y: np.ndarray, pred: np.ndarray) -> dict | None:
    """The numbers metrics.json reports for one model on one set of rows, or None for no rows."""
    if len(y) == 0:
        return None
    if not (y > 0).all():
        raise ValueError("Every real price must be positive to compute percentage errors.")
    return {
        "n_rows": int(len(y)),
        "median_abs_pct_error": round(median_abs_pct_error(y, pred), 4),
        "mae": round(mae(y, pred), 2),
        "share_within_20_pct": round(share_within(y, pred), 4),
    }
