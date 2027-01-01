"""#14: the model card's numbers match artifacts/metrics.json, so a retrain can't leave it stale."""
import json
import re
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


def test_training_facts_match():
    assert f"{META['n_training_rows']:,} training rows" in CARD
    assert f"{META['n_features']} features" in CARD
    assert f"alpha {META['model']['alpha']}" in CARD
    for name, r in META["input_ranges"].items():
        assert re.search(rf"\| {name}[^|]* \| {r['min']:g} \| {r['max']:g} \|", CARD), name


def test_listed_files_exist():
    for name in re.findall(r"^\| `([\w.]+)` \|", CARD, re.M):
        assert (ROOT / "artifacts" / name).exists(), name
