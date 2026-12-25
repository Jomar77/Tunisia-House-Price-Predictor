"""Model gate (#15): refuse artifacts that are broken or worse than the model they replace.

Needs only the API's runtime packages (CI's model job runs it):

    python -m ml.gate                      # checks artifacts/
    python -m ml.gate artifacts BASE_DIR [FRESH_DIR]
        # BASE_DIR: the base branch's artifacts; FRESH_DIR: the output of
        # python -m ml.train --baseline BASE_DIR, to check the baseline figures

Exits 1 and prints one line per failure. The scikit-learn parity, and the check
that metrics.json matches a fresh run, live in tests/test_train.py, which CI's
model job runs with the ML packages.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from backend.adapters.inference.safetensors_model import SafetensorsLinearModel
from backend.domain.vectorizer import FeatureVectorizer

WEIGHTS = "tunisia_home_prices_model.safetensors"
AREA_STEPS = 12


def _read(folder: Path, name: str) -> dict:
    return json.loads((folder / name).read_text(encoding="utf-8"))


def run_gates(folder: Path, base: Path | None = None, fresh: Path | None = None) -> list[str]:
    folder = Path(folder)
    columns = _read(folder, "columns.json")
    metadata = _read(folder, "model_metadata.json")
    metrics = _read(folder, "metrics.json")
    features, numeric = columns["data_columns"], columns["numeric_features"]
    tensors = load_file(str(folder / WEIGHTS))
    coef = np.asarray(tensors.get("coef", [])).reshape(-1)
    intercept = np.asarray(tensors.get("intercept", [])).reshape(-1)

    # Parity: the API's loader and vectorizer give the same number as the raw file.
    if coef.size != len(features) or intercept.size != 1 or not np.isfinite(coef).all() or not np.isfinite(intercept).all():
        return [f"parity: weights have {coef.size} coefficients and {intercept.size} intercepts for {len(features)} columns, or hold NaN/inf"]
    failures: list[str] = []
    model = SafetensorsLinearModel(target_transform=metadata.get("target_transform"))
    model.load(folder / WEIGHTS)
    vectorizer = FeatureVectorizer(features, numeric)
    locations = vectorizer.get_supported_locations()
    if not locations:
        return failures + ["parity: columns.json lists no locations"]
    ranges = metadata["input_ranges"]
    lo = {k: ranges[k]["min"] for k in ("area", "rooms", "bathrooms", "age")}
    hi = {k: ranges[k]["max"] for k in ("area", "rooms", "bathrooms", "age")}

    def price(location: str, **v: float) -> float:
        return model.predict(vectorizer.vectorize(location=location, **v))

    raw = float(np.dot(vectorizer.vectorize(location=locations[0], **lo), coef) + intercept[0])
    with np.errstate(over="ignore"):
        expected = float(np.exp(raw)) if metadata.get("target_transform") == "log" else raw
    got = price(locations[0], **lo)
    if not (got == expected or math.isclose(got, expected, rel_tol=1e-6)):
        failures.append("parity: the API's prediction differs from the raw weights")

    # Positive: every corner of the accepted inputs, in every location, gives a finite price above zero.
    for location in locations:
        for corner in itertools.product(*((lo[k], hi[k]) for k in lo)):
            p = price(location, **dict(zip(lo, corner)))
            if not (math.isfinite(p) and p > 0):
                failures.append(f"positive: {location} {dict(zip(lo, corner))} gives {p}")
                break

    # Monotonic: with the rest at their minimum, price never falls as area grows.
    areas = np.linspace(lo["area"], hi["area"], AREA_STEPS)
    for location in locations:
        prices = [price(location, **{**lo, "area": float(a)}) for a in areas]
        if any(b < a for a, b in zip(prices, prices[1:])):
            failures.append(f"monotonic: price falls as area grows in {location}")

    # Error: metrics.json describes these weights, and they are no worse than the
    # model they replace. With BASE that is the base branch's shipped model, scored
    # by the base branch's own metrics; without it, the baseline in metrics.json.
    models = metrics["models"]
    sha = hashlib.sha256((folder / WEIGHTS).read_bytes()).hexdigest()
    new = models["candidate"]["overall"]["median_abs_pct_error"]
    if models["candidate"]["weights_sha256"] != sha:
        failures.append("error: metrics.json scores other weights; rerun python -m ml.train")
    elif base is not None:
        base = Path(base)
        base_sha = hashlib.sha256((base / WEIGHTS).read_bytes()).hexdigest()
        if base_sha != sha:
            if models["baseline"]["weights_sha256"] != base_sha:
                failures.append("error: metrics.json's baseline is not the base branch's model; retrain from the base branch")
            old = _read(base, "metrics.json")["models"]["candidate"]["overall"]["median_abs_pct_error"]
            if new > old:
                failures.append(f"error: median error {new}% is worse than the base branch's {old}%")
            # The base model scored on this PR's test rows, which new data can move.
            same_rows = models["baseline"]["overall"]["median_abs_pct_error"]
            if new > same_rows:
                failures.append(f"error: median error {new}% is worse than the base model's {same_rows}% on the same rows")
            # FRESH is `python -m ml.train --baseline BASE` run by CI: the baseline figures must be real.
            if fresh is not None:
                real = _read(Path(fresh), "metrics.json")["models"]["baseline"]["overall"]
                claimed = models["baseline"]["overall"]
                if any(not math.isclose(claimed[k], real[k], rel_tol=1e-6) for k in real):
                    failures.append("error: metrics.json's baseline figures differ from a fresh scoring of the base model")
    else:
        old = models["baseline"]["overall"]["median_abs_pct_error"]
        if new > old:
            failures.append(f"error: median error {new}% is worse than the baseline's {old}%")
    return failures


def main(argv: list[str]) -> int:
    folder = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1] / "artifacts"
    base = Path(argv[2]) if len(argv) > 2 else None
    fresh = Path(argv[3]) if len(argv) > 3 else None
    failures = run_gates(folder, base, fresh)
    for line in failures:
        print(line)
    print("model gate:", "FAIL" if failures else "pass")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
