"""TabPFN v2 as an offline best-case score (#11). Never served.

    pip install -r ml/requirements-tabpfn.txt   # brings PyTorch; laptop only
    python -m ml.tabpfn_reference               # adds a "tabpfn_v2" row to artifacts/metrics.json

Scores TabPFN on the same rows as metrics.json (split before any price filter,
only rows the API would accept), with the same features and log target as the
experiments in ml/train.py. Uses the v2 regressor weights (Prior Labs License:
Apache 2.0 plus attribution), never the non-commercial v2.5+ weights.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from ml.evaluate import summary
from ml.train import ARTIFACTS, RANDOM_STATE, TARGET, features, in_range, input_ranges, load_split

NAME = "tabpfn_v2"


def with_reference(metrics: dict, row: dict) -> dict:
    """metrics with row added to "references", replacing an older row of the same name."""
    others = [r for r in metrics.get("references", []) if r.get("name") != row["name"]]
    return {**metrics, "references": [*others, row]}


def main(argv: list[str]) -> int:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    metrics_path = Path(argv[1]) if len(argv) > 1 else ARTIFACTS / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    split = load_split()
    x_train, y_train = features(split.train)
    columns = [str(c) for c in x_train.columns]
    x_test, _ = features(split.test, columns)
    keep = in_range(split.test, input_ranges(split.train)).values
    x_test = x_test[keep].values.astype(float)
    y_test = split.test[TARGET].values[keep].astype(float)
    if int(keep.sum()) != metrics["test_set"]["n_rows"]:
        raise SystemExit("metrics.json was scored on other test rows; rerun python -m ml.train first")

    # v2 is pretrained for up to 1,000 rows on CPU; training has more, so the limit is lifted.
    model = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, device="cpu", random_state=RANDOM_STATE, ignore_pretraining_limits=True,
    )
    started = time.perf_counter()
    model.fit(x_train.values.astype(float), np.log(y_train.values.astype(float)))
    fit_s = time.perf_counter() - started
    started = time.perf_counter()
    pred = np.exp(model.predict(x_test))
    batch_s = time.perf_counter() - started
    started = time.perf_counter()
    for row in x_test[:5]:
        model.predict(row.reshape(1, -1))
    single_s = (time.perf_counter() - started) / 5

    import tabpfn
    import torch

    row = {
        "name": NAME,
        "description": "TabPFN v2 regressor (Prior Labs License, Apache 2.0 plus attribution), offline only, "
                       "on log price with the same one-hot features and rows. Not served: it needs PyTorch. "
                       f"All {len(x_train)} training rows, with ignore_pretraining_limits (v2's CPU default is 1,000).",
        "overall": summary(y_test, pred),
        "seconds": {
            "fit": round(fit_s, 2),
            "per_row_in_one_batch": round(batch_s / len(x_test), 4),
            "per_single_prediction": round(single_s, 3),
        },
        "package_versions": {"tabpfn": tabpfn.__version__, "torch": torch.__version__.split("+")[0]},
        "device": "cpu",
    }
    metrics_path.write_text(json.dumps(with_reference(metrics, row), ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(row, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
