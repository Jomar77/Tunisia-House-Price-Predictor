"""Write the input ranges the model was trained on into artifacts/model_metadata.json.

The API refuses inputs outside these ranges (#4), because a linear model
extrapolates without limit. Each range is the 1st to 99th percentile of the
rows the notebook (ml/notebooks/main.ipynb) trained on, taken as observed
values so whole-number features stay whole.

This repeats the notebook's cleaning steps. When training moves into
ml/train.py (#8), compute the ranges there and delete this script.

Usage (repo root): python ml/scripts/input_ranges.py [--check]
--check exits 1 if the stored ranges differ from a fresh computation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ml" / "data" / "data.csv"
METADATA = ROOT / "artifacts" / "model_metadata.json"
NUMERIC_FEATURES = ["area", "rooms", "bathrooms", "age"]
AVG_ROOM_SIZE = 29.33  # notebook cell 17
RARE_LOCATION_THRESHOLD = 10  # notebook cell 12


def _age_to_number(a: str) -> float | None:
    tokens = a.split("-")
    if len(tokens) == 2:
        return (float(tokens[0]) + float(tokens[1])) / 2
    try:
        return float(a)
    except ValueError:
        return None


def training_rows() -> pd.DataFrame:
    """The notebook's cleaned rows (df11), before one-hot encoding."""
    df = pd.read_csv(DATA)
    # The notebook drops NA across every column it keeps, not only the features.
    kept_columns = [
        "price_eur", "location", "Area", "room", "bathroom", "age", "state",
        "distance_to_capital", "garage", "beach_view", "mountain_view", "central_heating",
    ]
    df = df[kept_columns].dropna()
    df = df.rename(columns={"Area": "area", "room": "rooms", "bathroom": "bathrooms"})
    df["price_per_m2"] = df["price_eur"] / df["area"]

    df["location"] = df["location"].str.strip()
    counts = df.groupby("location")["location"].agg("count")
    rare = counts[counts <= RARE_LOCATION_THRESHOLD]
    df["location"] = df["location"].apply(lambda x: "other" if x in rare else x)

    df = df[~(df.area / df.rooms < AVG_ROOM_SIZE)]

    kept = []
    for _, sub in df.groupby("location"):
        m, st = np.mean(sub.price_per_m2), np.std(sub.price_per_m2)
        kept.append(sub[(sub.price_per_m2 > (m - st)) & (sub.price_per_m2 <= (m + st))])
    df = pd.concat(kept, ignore_index=True)

    exclude = np.array([])
    for _, loc_df in df.groupby("location"):
        stats = {
            room: (np.mean(r.price_per_m2), r.shape[0]) for room, r in loc_df.groupby("rooms")
        }
        for room, room_df in loc_df.groupby("rooms"):
            prev = stats.get(room - 1)
            if prev and prev[1] > 5:
                exclude = np.append(exclude, room_df[room_df.price_per_m2 < prev[0]].index.values)
    df = df.drop(exclude, axis="index")

    df = df[df.bathrooms < df.rooms + 2]
    df = df.copy()
    df["age"] = df["age"].astype(str).apply(_age_to_number)
    return df.dropna(subset=["age"])


def input_ranges(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        f: {
            "min": float(np.percentile(df[f], 1, method="lower")),
            "max": float(np.percentile(df[f], 99, method="higher")),
        }
        for f in NUMERIC_FEATURES
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    df = training_rows()
    if len(df) != metadata["n_training_rows"]:
        print(f"Cleaning gave {len(df)} rows, metadata says {metadata['n_training_rows']}", file=sys.stderr)
        return 1
    ranges = input_ranges(df)

    if args.check:
        return 0 if metadata.get("input_ranges") == ranges else 1

    metadata["input_ranges"] = ranges
    METADATA.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ranges, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
