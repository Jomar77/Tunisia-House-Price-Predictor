"""Rebuild every model artifact from ml/data/data.csv.

Usage (repo root): python -m ml.train [--data PATH] [--out DIR]

Writes columns.json, model_metadata.json, tunisia_home_prices_model.safetensors
and metrics.json into --out (default artifacts/). The cleaning steps are the ones
the notebook used, reordered so the train/test split comes before any rule that
learns from prices (#9); only fixed rules run before it. Seeds are fixed, so two runs give byte-identical weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import safetensors
import sklearn
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split

from ml.evaluate import summary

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
EUR_PER_TND = 0.31  # the fixed rate the dataset was built with
RATE_TOLERANCE = 0.01
DUPLICATE_KEY = ["price_eur", "location", "area", "rooms"]
# Ridge on log(price) (#12): no negative estimates, and multiplicative effects per feature.
# The penalty is picked from these by leave-one-out on the training rows only.
TARGET_TRANSFORM = "log"
RIDGE_ALPHAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
INTERVAL_COVERAGE = 0.9  # the price range the API returns (#13)
CONFORMAL_FOLDS = 5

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
    """Listings per location, most first; ties by name (stable sort over the sorted groupby)."""
    return df.groupby("location")["location"].agg("count").sort_values(ascending=False, kind="stable")


def _drop_na(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[KEPT_COLUMNS + ["price_tnd"]].dropna(subset=KEPT_COLUMNS)
    df = df.rename(columns={"Area": "area", "room": "rooms", "bathroom": "bathrooms"})
    df["location"] = df["location"].str.strip()
    return df


def basic_clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Steps that never look at the price apart from the currency check. Keeps raw's index."""
    df = _drop_na(raw)
    rate = df["price_eur"] / df["price_tnd"]
    wrong_rate = df["price_tnd"].notna() & ((rate / EUR_PER_TND - 1).abs() > RATE_TOLERANCE)
    df = df[~wrong_rate].drop(columns="price_tnd")
    df = df[~(df.area / df.rooms < AVG_ROOM_SIZE)]
    df = df[df.bathrooms < df.rooms + 2].copy()
    df["age"] = df["age"].astype(str).apply(_age_to_number)
    return df.dropna(subset=["age"])


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """The same listing posted twice could otherwise sit on both sides of the split."""
    return df.drop_duplicates(subset=DUPLICATE_KEY, keep="first")


def split_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return tuple(train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE))


def _bucket(df: pd.DataFrame, known: set[str]) -> pd.DataFrame:
    df = df.copy()
    df["location"] = df["location"].where(df["location"].isin(known), "other")
    return df


def _remove_price_per_m2_outliers(df: pd.DataFrame) -> pd.DataFrame:
    kept = []
    for _, sub in df.groupby("location"):
        m, st = np.mean(sub.price_per_m2), np.std(sub.price_per_m2)
        kept.append(sub[(sub.price_per_m2 > (m - st)) & (sub.price_per_m2 <= (m + st))])
    return pd.concat(kept)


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


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame  # bucketed and outlier-filtered, ready to fit
    test: pd.DataFrame  # bucketed with the training list only; never filtered on price
    test_raw: pd.DataFrame  # the same test rows with their original locations, as a user would send them
    train_before_filters: pd.DataFrame  # training rows before bucketing and outlier filters
    rare_locations: set[str]


def _filter_training(rows: pd.DataFrame, known: set[str]) -> pd.DataFrame:
    """Bucket rare locations, then drop price outliers using these rows' prices only."""
    rows = _bucket(rows, known)
    rows["price_per_m2"] = rows[TARGET] / rows["area"]
    return _remove_room_outliers(_remove_price_per_m2_outliers(rows)).drop(columns="price_per_m2")


def prepare(raw: pd.DataFrame) -> Split:
    """Split first, then fit every price-based rule on the training rows only."""
    tr, te = split_rows(deduplicate(basic_clean(raw)))
    counts = location_counts(tr)
    rare = set(counts[counts <= RARE_LOCATION_THRESHOLD].index)
    known = set(counts.index) - rare

    train = _filter_training(tr, known)
    test = _bucket(te, set(train["location"]) - {"other"})
    return Split(train=train.sort_index(), test=test.sort_index(), test_raw=te.sort_index(),
                 train_before_filters=tr, rare_locations=rare)


def load_split(path: Path = DATA) -> Split:
    return prepare(pd.read_csv(path))


def features(rows: pd.DataFrame, columns: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Numeric features first, then one column per location in sorted order (or the given columns)."""
    x = pd.concat([rows[NUMERIC_FEATURES], pd.get_dummies(rows["location"])], axis="columns")
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0)
    return x, rows[TARGET]


def fit(split: Split):
    """Return (model, x_test, y_test, n_train, columns), arrays as float64.

    The model predicts log(price); y_test stays in euros.
    """
    x_train, y_train = features(split.train)
    columns = [str(c) for c in x_train.columns]
    x_test, y_test = features(split.test, columns)
    model = RidgeCV(alphas=RIDGE_ALPHAS).fit(x_train.values.astype(float), np.log(y_train.values.astype(float)))
    return model, x_test.values.astype(float), y_test.values.astype(float), len(x_train), columns


def input_ranges(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """1st to 99th percentile of each feature, as observed values. The API refuses inputs outside (#4)."""
    return {
        f: {
            "min": float(np.percentile(rows[f], 1, method="lower")),
            "max": float(np.percentile(rows[f], 99, method="higher")),
        }
        for f in NUMERIC_FEATURES
    }


def in_range(rows: pd.DataFrame, ranges: dict[str, dict[str, float]]) -> pd.Series:
    """Rows the API would price: every feature inside the training ranges (#4). Uses no price."""
    ok = pd.Series(True, index=rows.index)
    for f, r in ranges.items():
        ok &= rows[f].between(r["min"], r["max"])
    return ok


def predict_with(weights: Path, columns_file: Path, rows: pd.DataFrame) -> np.ndarray:
    """Price rows exactly as the API would, with its own vectorizer and model adapter.

    rows carry their original locations; a model that doesn't know one prices it as
    "other", as the API does. Comparing models this way keeps it fair when their
    location lists differ.
    """
    from backend.adapters.inference.safetensors_model import SafetensorsLinearModel
    from backend.domain.vectorizer import FeatureVectorizer

    contract = json.loads(columns_file.read_text(encoding="utf-8"))
    vectorizer = FeatureVectorizer(contract["data_columns"], contract["numeric_features"])
    metadata_file = weights.parent / "model_metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
    model = SafetensorsLinearModel(target_transform=metadata.get("target_transform"))
    model.load(weights)
    return np.array([
        model.predict(vectorizer.vectorize(r.area, r.rooms, r.bathrooms, r.age, r.location))
        for r in rows.itertuples()
    ])


def price_interval(split: Split, columns: list[str], ranges: dict) -> dict:
    """Split-conformal 90% range on the log scale (#13), from out-of-fold residuals.

    Residuals come from training rows *before* the price filters, because the API
    prices unfiltered listings. Each fold's rows are scored by a model fitted on the
    other training rows, with the price filters refitted on those rows alone, so no
    calibration price shapes its model (#9). One global interval: few locations have
    enough rows for their own. Quantiles use the finite-sample conformal correction.
    """
    known = set(split.train_before_filters["location"]) - split.rare_locations  # as prepare() buckets
    rows = _bucket(split.train_before_filters, known)
    rows = rows[in_range(rows, ranges)]
    residuals = []
    folds = KFold(CONFORMAL_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for _, held_out in folds.split(rows):
        cal = rows.iloc[held_out]
        fit_rows = _filter_training(split.train_before_filters.drop(index=cal.index), known)
        x_fit, y_fit = features(fit_rows, columns)
        model = RidgeCV(alphas=RIDGE_ALPHAS).fit(x_fit.values.astype(float), np.log(y_fit.values.astype(float)))
        x_cal, y_cal = features(cal, columns)
        residuals.append(np.log(y_cal.values.astype(float)) - model.predict(x_cal.values.astype(float)))
    r = np.sort(np.concatenate(residuals))
    n, tail = len(r), (1 - INTERVAL_COVERAGE) / 2
    # The k-th smallest residual, with k from the finite-sample conformal correction.
    k_low = int(np.floor((n + 1) * tail))
    k_high = int(np.ceil((n + 1) * (1 - tail)))
    low = r[max(k_low, 1) - 1]
    high = r[min(k_high, n) - 1]
    return {
        "coverage": INTERVAL_COVERAGE,
        "log_residual_low": round(float(low), 6),
        "log_residual_high": round(float(high), 6),
        "method": f"{CONFORMAL_FOLDS}-fold out-of-fold log residuals on unfiltered training rows",
    }


def interval_report(rows: pd.DataFrame, pred: np.ndarray, interval: dict, top_locations: list[str]) -> dict:
    """Share of real prices inside the range, overall and per top location."""
    y = rows[TARGET].values.astype(float)
    inside = (y >= pred * np.exp(interval["log_residual_low"])) & (y <= pred * np.exp(interval["log_residual_high"]))

    def cover(mask: np.ndarray) -> dict:
        return {"n_rows": int(mask.sum()), "coverage": round(float(inside[mask].mean()), 4)}

    return {
        "target_coverage": interval["coverage"],
        "overall": cover(np.ones(len(y), dtype=bool)),
        "by_location": {
            loc: cover((rows["location"] == loc).values)
            for loc in top_locations if (rows["location"] == loc).any()
        },
    }


def experiments(split: Split, keep: np.ndarray) -> list[dict]:
    """Offline comparisons for #12 and decisions D2 and D3 in #2. Same training and test rows."""
    x_train, y_train = features(split.train)
    columns = [str(c) for c in x_train.columns]
    x_test, _ = features(split.test, columns)
    x_test = x_test[keep]
    y_test = split.test[TARGET].values[keep].astype(float)
    log_y = np.log(y_train.values.astype(float))
    no_age = [c for c in columns if c != "age"]

    ridge_no_age = RidgeCV(alphas=RIDGE_ALPHAS).fit(x_train[no_age].values.astype(float), log_y)
    trees = HistGradientBoostingRegressor(random_state=RANDOM_STATE).fit(x_train.values.astype(float), log_y)
    return [
        {
            "name": "ridge_log_without_age",
            "description": "The shipped model with age left out, on the same rows (D3). "
                           "Dropping age would also let training keep the rows that lack it; not measured here.",
            "overall": summary(y_test, np.exp(ridge_no_age.predict(x_test[no_age].values.astype(float)))),
        },
        {
            "name": "boosted_trees_log",
            "description": "scikit-learn HistGradientBoostingRegressor on log price, default settings (D2).",
            "overall": summary(y_test, np.exp(trees.predict(x_test.values.astype(float)))),
        },
    ]


def model_report(description: str, weights_sha256: str, rows: pd.DataFrame, pred: np.ndarray,
                 top_locations: list[str]) -> dict:
    y = rows[TARGET].values.astype(float)
    by_location = {}
    for loc in top_locations:
        mask = (rows["location"] == loc).values
        s = summary(y[mask], pred[mask])
        if s is not None:
            by_location[loc] = s
    return {
        "description": description,
        "weights_sha256": weights_sha256,
        "overall": summary(y, pred),
        "by_location": by_location,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    parser.add_argument("--baseline", type=Path, default=ARTIFACTS,
                        help="artifacts of the model to compare against (default: the committed ones)")
    args = parser.parse_args(argv)

    raw = pd.read_csv(args.data)
    split = prepare(raw)
    counts = location_counts(split.train_before_filters)
    model, x_test, y_test, n_train, columns = fit(split)
    rows = split.train
    ranges = input_ranges(rows)
    # The API refuses inputs outside these ranges (#4), so score only the rows it would price.
    keep = in_range(split.test, ranges).values
    scored = split.test_raw[keep]
    top_locations = [str(loc) for loc in counts.head(TOP_N_LOCATIONS).index]

    # Price the test rows with the baseline before --out (often the same folder) is overwritten.
    baseline_weights = args.baseline / MODEL_FILE
    if not baseline_weights.exists():
        raise SystemExit(f"No baseline model at {baseline_weights}. Pass --baseline DIR with saved artifacts.")
    baseline_sha = _sha256(baseline_weights)
    baseline_pred = predict_with(baseline_weights, args.baseline / "columns.json", scored)

    interval = price_interval(split, columns, ranges)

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

    rare = counts[counts.index.isin(split.rare_locations)]
    _write_json(args.out / "model_metadata.json", {
        "schema_version": SCHEMA_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_transform": TARGET_TRANSFORM,
        "model": {"type": "ridge", "alpha": float(model.alpha_)},
        "price_interval": interval,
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
            "distinct_locations_post_bucket": int(rows.location.nunique()),
        },
        "input_ranges": ranges,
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

    candidate_pred = predict_with(args.out / MODEL_FILE, args.out / "columns.json", scored)
    test_set = {
        "n_rows": int(keep.sum()),
        "n_rows_outside_input_ranges": int((~keep).sum()),
        "rule": f"{TEST_SIZE:.0%} split with random_state {RANDOM_STATE}, after deduplication",
    }
    metrics = {
        "note": "Both models scored on the same held-out rows: split before any price-based filter (#9), "
                "never filtered on price, only rows the API would accept (#4). "
                "Ship a new model only if its median error beats the baseline (#12).",
        "currency": CURRENCY,
        "n_train_rows": n_train,
        "test_set": test_set,
        "experiments": experiments(split, keep),
        "models": {
            "baseline": model_report(
                "The model in the baseline folder before this run (by default the committed one).",
                baseline_sha, scored, baseline_pred, top_locations,
            ),
            "candidate": model_report(
                "The model this run trained and wrote to --out: ridge on log price (#12).",
                _sha256(args.out / MODEL_FILE), scored, candidate_pred, top_locations,
            ),
        },
        "interval": interval_report(scored, candidate_pred, interval, top_locations),
    }
    # Offline reference rows (TabPFN, #11) are measured by hand on the same test rows;
    # keep them while the test set is the same one, drop them when it moved.
    references = _baseline_references(args.baseline, test_set, n_train)
    if references:
        metrics["references"] = references
    _write_json(args.out / "metrics.json", metrics)
    print(f"Wrote {MODEL_FILE}, columns.json, model_metadata.json and metrics.json to {args.out}")
    return 0


def _baseline_references(baseline: Path, test_set: dict, n_train: int) -> list[dict]:
    """The baseline's reference rows, if they were scored with the same training and test rows."""
    try:
        old = json.loads((baseline / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    same = old.get("test_set") == test_set and old.get("n_train_rows") == n_train
    return old.get("references", []) if same else []


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
