"""#9: the train/test split happens before any step that looks at the price."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import train  # noqa: E402


def _raw(n_per_loc: int = 30, seed: int = 0) -> pd.DataFrame:
    """A small listing table in data.csv's shape: two common locations and one rare one."""
    rng = np.random.default_rng(seed)
    rows = []
    for loc, count, eur_m2 in [("Hammamet", n_per_loc, 1500), ("La Marsa", n_per_loc, 2500), ("Tiny Town", 3, 900)]:
        for _ in range(count):
            area = float(rng.integers(80, 300))
            rooms = float(rng.integers(2, 5))
            eur = round(area * eur_m2 * rng.uniform(0.8, 1.2), 0)
            rows.append({
                "price_tnd": round(eur / train.EUR_PER_TND, 0), "price_eur": eur, "location": f" {loc} ",
                "Area": area, "room": rooms, "bathroom": 1.0, "age": "5-10",
                "state": 1.0, "distance_to_capital": 10.0, "garage": 0, "beach_view": 0,
                "mountain_view": 0, "central_heating": 0,
            })
    return pd.DataFrame(rows)


def test_exact_duplicate_listings_are_dropped_before_the_split():
    raw = _raw()
    doubled = pd.concat([raw, raw.iloc[:10]], ignore_index=True)
    assert len(train.deduplicate(train.basic_clean(doubled))) == len(train.basic_clean(raw))


def test_rows_whose_euro_and_dinar_prices_disagree_are_dropped():
    raw = _raw()
    raw.loc[0, "price_eur"] = raw.loc[0, "price_tnd"] * 3.1  # rate typed the wrong way round
    raw.loc[1, "price_tnd"] = np.nan  # missing dinar price is not a disagreement
    cleaned = train.basic_clean(raw)
    assert 0 not in cleaned.index
    assert 1 in cleaned.index


def test_no_test_row_changes_what_the_training_filters_keep():
    raw = _raw()
    split = train.prepare(raw)
    test_id = split.test.index[0]
    tweaked = raw.copy()
    tweaked.loc[test_id, ["price_eur", "price_tnd"]] *= 50  # an absurd test price
    again = train.prepare(tweaked)
    pd.testing.assert_frame_equal(split.train, again.train)
    assert again.test.index.equals(split.test.index)


def test_test_rows_are_never_dropped_by_price_based_filters():
    split = train.prepare(_raw())
    raw_test_ids = set(split.test.index)
    assert raw_test_ids == set(train.split_rows(train.deduplicate(train.basic_clean(_raw())))[1].index)


def test_rare_location_bucket_comes_from_training_rows_only():
    raw = _raw()
    split = train.prepare(raw)
    train_counts = train.location_counts(split.train_before_filters)
    rare = set(train_counts[train_counts <= train.RARE_LOCATION_THRESHOLD].index)
    assert split.rare_locations == rare
    assert set(split.test["location"]) <= set(split.train["location"]) | {"other"}


def test_test_rows_reindex_to_training_columns():
    split = train.prepare(_raw())
    _, x_test, _, _, columns = train.fit(split)
    assert x_test.shape[1] == len(columns)
    unseen = split.test.iloc[:1].assign(location="Nowhere")
    x, _ = train.features(unseen, columns)
    assert list(x.columns) == columns and x.iloc[0, 4:].sum() == 0


def test_in_range_uses_only_the_features():
    rows = pd.DataFrame({"area": [50.0, 100.0], "rooms": [2.0, 2.0], "bathrooms": [1.0, 1.0],
                         "age": [5.0, 5.0], "price_eur": [1.0, 1e9]})
    ranges = {"area": {"min": 60, "max": 200}, "rooms": {"min": 1, "max": 5},
              "bathrooms": {"min": 1, "max": 3}, "age": {"min": 0, "max": 40}}
    assert train.in_range(rows, ranges).tolist() == [False, True]


def test_scored_test_rows_do_not_depend_on_test_prices():
    raw = _raw()
    split = train.prepare(raw)
    mask = train.in_range(split.test, train.input_ranges(split.train))
    tweaked = raw.copy()
    tweaked.loc[split.test.index, ["price_eur", "price_tnd"]] *= 37
    again = train.prepare(tweaked)
    assert train.in_range(again.test, train.input_ranges(again.train)).equals(mask)
