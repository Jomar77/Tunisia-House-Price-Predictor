"""#14: the model card's numbers match artifacts/metrics.json, so a retrain can't leave it stale."""
import json
import math
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARD = (ROOT / "ml" / "MODEL_CARD.md").read_text(encoding="utf-8")
METRICS = json.loads((ROOT / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
META = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
SHIPPED = METRICS["models"]["candidate"]


def pct(share):
    return f"{share * 100:.1f}%"


def eur(value):
    return f"€{value:,.0f}"


def test_headline_scores_match():
    o = SHIPPED["overall"]
    assert f"| Median error | {o['median_abs_pct_error']:.1f}% |" in CARD
    assert f"| Mean absolute error | {eur(o['mae'])} |" in CARD
    assert f"| Within 20% of the listed price | {pct(o['share_within_20_pct'])} |" in CARD
    assert f"| 90% range contains the listed price | {pct(METRICS['interval']['overall']['coverage'])} |" in CARD
    assert f"Scored on {o['n_rows']} held-out listings, leaving out {METRICS['test_set']['n_rows_outside_input_ranges']}" in CARD


def test_every_location_row_matches():
    rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| ([^|]+?) \| \d+ \| [\d.]+% \|.*\|$", CARD, re.M)}
    coverage = METRICS["interval"]["by_location"]
    for loc, s in SHIPPED["by_location"].items():
        expected = (f"| {loc} | {s['n_rows']} | {s['median_abs_pct_error']:.1f}% | {eur(s['mae'])} | "
                    f"{pct(s['share_within_20_pct'])} | {pct(coverage[loc]['coverage'])} |")
        assert rows.get(loc) == expected
    assert set(rows) == set(SHIPPED["by_location"])


def test_training_facts_match():
    assert f"{META['n_training_rows']:,} training rows" in CARD
    assert re.search(rf"\b{META['n_features']} features", CARD)
    assert f"alpha {META['model']['alpha']}" in CARD
    for name, r in META["input_ranges"].items():
        assert re.search(rf"\| {name}[^|]* \| {r['min']:g} \| {r['max']:g} \|", CARD), name


def test_listed_files_exist():
    for name in re.findall(r"^\| `([\w.]+)` \|", CARD, re.M):
        assert (ROOT / "artifacts" / name).exists(), name


def test_reference_model_rows_match():
    names = {"ridge_log_without_age": "Ridge without age", "boosted_trees_log": "Boosted trees (scikit-learn defaults)"}
    for e in METRICS["experiments"]:
        o = e["overall"]
        assert f"| {names[e['name']]} | {o['median_abs_pct_error']:.1f}% | {eur(o['mae'])} | {pct(o['share_within_20_pct'])} |" in CARD
    (t,) = METRICS["references"]
    o = t["overall"]
    label = f"TabPFN v2 (offline, about {t['seconds']['per_single_prediction']:.0f} s per prediction on CPU)"
    assert f"| {label} | {o['median_abs_pct_error']:.1f}% | {eur(o['mae'])} | {pct(o['share_within_20_pct'])} |" in CARD


def test_counts_match():
    t = METRICS["test_set"]
    cols = json.loads((ROOT / "artifacts" / "columns.json").read_text(encoding="utf-8"))["data_columns"]
    assert re.search(rf"\b{t['n_rows'] + t['n_rows_outside_input_ranges']} held-out test rows", CARD)
    assert re.search(rf"\b{META['n_features'] + 1} numbers", CARD)
    assert f"Only {len(cols) - len(META['numeric_features']) - 1} named locations" in CARD


def _weights():
    """Parse the safetensors file by hand: 8-byte header length, JSON header, little-endian float64 data."""
    raw = (ROOT / "artifacts" / "tunisia_home_prices_model.safetensors").read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header, data = json.loads(raw[8:8 + n]), raw[8 + n:]
    return {k: struct.unpack(f"<{v['shape'][0]}d", data[slice(*v["data_offsets"])])
            for k, v in header.items() if k != "__metadata__"}


def test_usage_example_output_matches():
    w = _weights()
    cols = json.loads((ROOT / "artifacts" / "columns.json").read_text(encoding="utf-8"))["data_columns"]
    x = [0.0] * len(cols)
    for name, value in {"area": 150, "rooms": 4, "bathrooms": 2, "age": 10, "La Marsa": 1}.items():
        x[cols.index(name)] = value
    price = math.exp(sum(a * b for a, b in zip(x, w["coef"])) + w["intercept"][0])
    r = META["price_interval"]
    expected = (round(price), round(price * math.exp(r["log_residual_low"])), round(price * math.exp(r["log_residual_high"])))
    assert 'print(estimate(150, 4, 2, 10, "La Marsa"))' in CARD
    assert f"# {expected} EUR" in CARD
