"""Rebuild every model artifact from ml/data/data.csv.

Usage (repo root): python -m ml.train [--data PATH] [--out DIR]

Writes columns.json, model_metadata.json, tunisia_home_prices_model.safetensors
and metrics.json into --out (default artifacts/). The cleaning steps are the ones
ml/notebooks/main.ipynb used for the shipped model, unchanged; #9 fixes their
train/test leakage. Seeds are fixed, so two runs give byte-identical weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import safetensors
import sklearn
from safetensors.numpy import save_file
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ml" / "data" / "data.csv"
ARTIFACTS = ROOT / "artifacts"
MODEL_FILE = "tunisia_home_prices_model.safetensors"

SCHEMA_VERSION = 1
NUMERIC_FEATURES = ["area", "rooms", "bathrooms", "age"]
TARGET = "price_eur"
CURRENCY = "EUR"
RARE_LOCATION_THRESHOLD = 10
TOP_N_LOCATIONS = 20
AVG_ROOM_SIZE = 29.33  # m² per room; smaller listings are treated as data errors
TEST_SIZE = 0.2
RANDOM_STATE = 10

# Columns the notebook kept. NA is dropped across all of them, not only the features.
KEPT_COLUMNS = [
    "price_eur", "location", "Area", "room", "bathroom", "age", "state",
    "distance_to_capital", "garage", "beach_view", "mountain_view", "central_heating",
]


def _age_to_number(a: str) -> float | None:
    tokens = a.split("-")
    if len(tokens) == 2:
        return (float(tokens[0]) + float(tokens[1])) / 2
    try:
        return float(a)
    except ValueError:
        return None


def location_counts(df: pd.DataFrame) -> pd.Series:
    """Listings per location after NA removal, before bucketing (most first)."""
    return df.groupby("location")["location"].agg("count").sort_values(ascending=False)


def _drop_na(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[KEPT_COLUMNS].dropna()
    df = df.rename(columns={"Area": "area", "room": "rooms", "bathroom": "bathrooms"})
    df["location"] = df["location"].str.strip()
    return df


def _bucket_rare_locations(df: pd.DataFrame) -> pd.DataFrame:
    counts = location_counts(df)
    rare = counts[counts <= RARE_LOCATION_THRESHOLD]
    df = df.copy()
    df["location"] = df["location"].apply(lambda x: "other" if x in rare else x)
    return df


def _remove_price_per_m2_outliers(df: pd.DataFrame) -> pd.DataFrame:
    kept = []
    for _, sub in df.groupby("location"):
        m, st = np.mean(sub.price_per_m2), np.std(sub.price_per_m2)
        kept.append(sub[(sub.price_per_m2 > (m - st)) & (sub.price_per_m2 <= (m + st))])
    return pd.concat(kept, ignore_index=True)


def _remove_room_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop listings priced per m² below the mean of the same location with one room fewer."""
    exclude = np.array([])
    for _, loc_df in df.groupby("location"):
        stats = {room: (np.mean(r.price_per_m2), r.shape[0]) for room, r in loc_df.groupby("rooms")}
        for room, room_df in loc_df.groupby("rooms"):
            prev = stats.get(room - 1)
            if prev and prev[1] > 5:
                exclude = np.append(exclude, room_df[room_df.price_per_m2 < prev[0]].index.values)
    return df.drop(exclude, axis="index")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """The notebook's cleaned rows (its df11), before one-hot encoding."""
    df = _bucket_rare_locations(_drop_na(raw))
    df["price_per_m2"] = df[TARGET] / df["area"]
    df = df[~(df.area / df.rooms < AVG_ROOM_SIZE)]
    df = _remove_price_per_m2_outliers(df)
    df = _remove_room_outliers(df)
    df = df[df.bathrooms < df.rooms + 2].copy()
    df["age"] = df["age"].astype(str).apply(_age_to_number)
    return df.dropna(subset=["age"])


def load_rows(path: Path = DATA) -> pd.DataFrame:
    return clean(pd.read_csv(path))


def features(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Numeric features first, then one column per location in sorted order."""
    dummies = pd.get_dummies(rows["location"])
    x = pd.concat([rows[NUMERIC_FEATURES], dummies], axis="columns")
    return x, rows[TARGET]


def fit(rows: pd.DataFrame):
    """Return (model, x_test, y_test, x_train, y_train, columns), arrays as float64."""
    x, y = features(rows)
    x_train, x_test, y_train, y_test = train_test_split(
        x.values.astype(float), y.values.astype(float), test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    model = LinearRegression().fit(x_train, y_train)
    return model, x_test, y_test, x_train, y_train, [str(c) for c in x.columns]


def input_ranges(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """1st to 99th percentile of each feature, as observed values. The API refuses inputs outside (#4)."""
    return {
        f: {
            "min": float(np.percentile(rows[f], 1, method="lower")),
            "max": float(np.percentile(rows[f], 99, method="higher")),
        }
        for f in NUMERIC_FEATURES
    }


def metrics(model: LinearRegression, x_test, y_test, n_train: int) -> dict:
    pred = model.predict(x_test)
    pct = np.abs(pred - y_test) / y_test * 100
    return {
        "note": "Test rows still shaped the cleaning filters (#9), so these overstate real accuracy.",
        "currency": CURRENCY,
        "n_train_rows": n_train,
        "n_test_rows": int(len(y_test)),
        "r2_test": round(float(model.score(x_test, y_test)), 6),
        "mae_test": round(float(np.mean(np.abs(pred - y_test))), 2),
        "median_abs_pct_error_test": round(float(np.median(pct)), 4),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    args = parser.parse_args(argv)

    raw = pd.read_csv(args.data)
    counts = location_counts(_drop_na(raw))
    rows = clean(raw)
    model, x_test, y_test, x_train, _, columns = fit(rows)

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(
        {"coef": model.coef_, "intercept": np.array([model.intercept_])},
        str(args.out / MODEL_FILE),
    )

    _write_json(args.out / "columns.json", {
        "schema_version": SCHEMA_VERSION,
        "numeric_features": NUMERIC_FEATURES,
        "data_columns": columns,
    })

    rare = counts[counts <= RARE_LOCATION_THRESHOLD]
    _write_json(args.out / "model_metadata.json", {
        "schema_version": SCHEMA_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "currency": CURRENCY,
        "top_n_locations": TOP_N_LOCATIONS,
        "rare_location_threshold": RARE_LOCATION_THRESHOLD,
        "numeric_features": NUMERIC_FEATURES,
        "n_training_rows": int(len(rows)),
        "n_features": len(columns),
        "location_summary": {
            "top_locations": [
                {"location": str(loc), "count": int(n)} for loc, n in counts.head(TOP_N_LOCATIONS).items()
            ],
            "bucketed_locations_count": int(rare.shape[0]),
            "bucketed_total_rows_count": int(rare.sum()),
            "distinct_locations_pre_bucket": int(counts.shape[0]),
            "distinct_locations_post_bucket": int(_bucket_rare_locations(_drop_na(raw)).location.nunique()),
        },
        "input_ranges": input_ranges(rows),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "data_sha256": _sha256(args.data),
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "safetensors": safetensors.__version__,
        },
    })

    _write_json(args.out / "metrics.json", metrics(model, x_test, y_test, n_train=len(x_train)))
    print(f"Wrote {MODEL_FILE}, columns.json, model_metadata.json and metrics.json to {args.out}")
    return 0


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
