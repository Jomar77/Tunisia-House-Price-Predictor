"""Behaviour of the Christchurch rating unit pull, against a fake ArcGIS service."""
import csv
import json
from pathlib import Path

import pytest

from ml.scripts import pull_rating_units as pull

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "ccc_revaluation_page.json").read_text())


class FakeService:
    """Answers the three query shapes the script sends, from the fixture's features."""

    def __init__(self, features, count=None):
        self.features = {f["attributes"]["drvRevaluationRatingUnitID"]: f for f in features}
        self.count = len(features) if count is None else count
        self.id_requests = []

    def __call__(self, params: dict) -> dict:
        if params.get("returnCountOnly") == "true":
            return {"count": self.count}
        if params.get("returnIdsOnly") == "true":
            return {"objectIdFieldName": "drvRevaluationRatingUnitID", "objectIds": list(self.features)}
        ids = [int(i) for i in params["objectIds"].split(",")]
        self.id_requests.append(ids)
        return {"features": [self.features[i] for i in ids]}


def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_writes_one_row_per_rating_unit_with_values_location_and_land_area(tmp_path):
    out = tmp_path / "units.csv"
    summary = pull.run(FakeService(FIXTURE["features"]), out, cache_dir=tmp_path / "pages", chunk=2)

    rows = _rows(out)
    assert summary["rows"] == len(rows) == len(FIXTURE["features"])
    first = rows[0]
    assert first["street_address"] == "28 Elmslie Grove"
    assert first["locality"] == "Halswell"
    assert int(first["capital_value"]) == 950000
    assert int(first["land_value"]) == 530000
    assert first["land_use"] == "Residential, single unit"
    assert first["valuation_date"] == "2025-08-01"  # 31 Jul 12:00 UTC is 1 Aug in NZ
    # Fixture parcel is a 20 m x 30 m rectangle in NZTM.
    assert float(first["land_area_m2"]) == pytest.approx(600.0)
    assert float(first["x_nztm"]) == pytest.approx(1565010.0)
    assert float(first["y_nztm"]) == pytest.approx(5176015.0)


def test_rerun_reads_cached_pages_and_gives_the_same_file(tmp_path):
    out = tmp_path / "units.csv"
    service = FakeService(FIXTURE["features"])
    pull.run(service, out, cache_dir=tmp_path / "pages", chunk=2)
    first = out.read_bytes()
    fetched = len(service.id_requests)

    pull.run(service, out, cache_dir=tmp_path / "pages", chunk=2)

    assert out.read_bytes() == first
    assert len(service.id_requests) == fetched  # nothing fetched twice


def test_refuses_to_write_when_rows_do_not_match_the_service_count(tmp_path):
    out = tmp_path / "units.csv"
    with pytest.raises(pull.IncompletePull):
        pull.run(FakeService(FIXTURE["features"], count=999), out, cache_dir=tmp_path / "pages", chunk=2)
    assert not out.exists()


def test_unit_without_geometry_keeps_values_but_blank_location(tmp_path):
    features = [dict(FIXTURE["features"][1])]
    features[0].pop("geometry", None)
    out = tmp_path / "units.csv"
    pull.run(FakeService(features), out, cache_dir=tmp_path / "pages", chunk=2)
    row = _rows(out)[0]
    assert int(row["capital_value"]) == 590000
    assert row["x_nztm"] == row["land_area_m2"] == ""
