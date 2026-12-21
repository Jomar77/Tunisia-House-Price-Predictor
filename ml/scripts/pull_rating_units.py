"""Pull every Christchurch rating unit with its council valuation into one CSV.

Usage (repo root): python -m ml.scripts.pull_rating_units [--out PATH] [--cache DIR]

Source: Christchurch City Council open data, CorporateData/Rating MapServer layer 2
("Revaluation Rating Unit (OpenData)"): one polygon per rating unit with current and
pending capital, land and improvement values, the valuation date, address and land use.

Pages are cached in --cache, so a rerun after a network failure fetches only what is
missing, and a rerun with a full cache gives a byte-identical CSV. The CSV is written
only when its row count matches the service's own count. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
LAYER_URL = "https://gis.ccc.govt.nz/arcgis/rest/services/CorporateData/Rating/MapServer/2/query"
OUT = ROOT / "ml" / "data" / "chch_rating_units.csv"
CACHE = ROOT / "ml" / "data" / "raw" / "chch_rating_units"
NZTM = 2193
CHUNK = 500
NZ = ZoneInfo("Pacific/Auckland")

# CSV column -> service field. Order here is column order in the CSV.
ATTRIBUTES = {
    "unit_id": "drvRevaluationRatingUnitID",
    "rating_unit_id": "RatingUnitID",
    "parcel_id": "ParcelOfLandId",
    "valuation_roll": "ValuationRollNumber",
    "street_address": "StreetAddress",
    "locality": "LocalityName",
    "valuation_date": "CurrentRevisionDate",
    "capital_value": "CurrentCapitalValue",
    "land_value": "CurrentLandValue",
    "improvements_value": "CurrentImprovementValue",
    "pending_valuation_date": "PendingRevisionDate",
    "pending_capital_value": "PendingCapitalValue",
    "land_use": "LandUseDescription",
    "rating_category": "PropertyDifferentialCategory",
}
DATE_COLUMNS = {"valuation_date", "pending_valuation_date"}
COLUMNS = list(ATTRIBUTES) + ["land_area_m2", "x_nztm", "y_nztm"]

Service = Callable[[dict], dict]


class IncompletePull(RuntimeError):
    """The rows fetched do not match the number of rating units the service reports."""


def http_service(url: str = LAYER_URL, retries: int = 4) -> Service:
    """POST each query (object id lists are too long for a URL), retrying with backoff."""

    def call(params: dict) -> dict:
        body = urllib.parse.urlencode({**params, "f": "json"}).encode()
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=120) as resp:
                    payload = json.load(resp)
                if "error" in payload:
                    raise RuntimeError(f"service error: {payload['error']}")
                return payload
            except (OSError, RuntimeError):
                if attempt == retries - 1:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    return call


def _nz_date(ms: int | None) -> str:
    if ms is None:
        return ""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).astimezone(NZ).date().isoformat()


def _ring_area_centroid(ring: list[list[float]]) -> tuple[float, float, float]:
    """Signed area and centroid of one ring (shoelace)."""
    a = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
        cross = x0 * y1 - x1 * y0
        a += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    a /= 2
    if a == 0:
        return 0.0, ring[0][0], ring[0][1]
    return a, cx / (6 * a), cy / (6 * a)


def polygon_area_centroid(rings: list[list[list[float]]]) -> tuple[float, float, float]:
    """Area (m²) and area-weighted centroid of an ArcGIS polygon. Holes have the opposite sign."""
    parts = [_ring_area_centroid(r) for r in rings if len(r) >= 4]
    total = sum(a for a, _, _ in parts)
    if not parts or total == 0:
        return 0.0, float("nan"), float("nan")
    x = sum(a * cx for a, cx, _ in parts) / total
    y = sum(a * cy for a, _, cy in parts) / total
    return abs(total), x, y


def to_row(feature: dict) -> dict:
    attrs = feature["attributes"]
    row = {col: attrs.get(field) for col, field in ATTRIBUTES.items()}
    for col in DATE_COLUMNS:
        row[col] = _nz_date(row[col])
    rings = (feature.get("geometry") or {}).get("rings")
    if rings:
        area, x, y = polygon_area_centroid(rings)
        row.update(land_area_m2=round(area, 1), x_nztm=round(x, 1), y_nztm=round(y, 1))
    else:
        row.update(land_area_m2="", x_nztm="", y_nztm="")
    return {k: "" if v is None else v for k, v in row.items()}


def _fetch_chunk(service: Service, ids: list[int], cache_dir: Path) -> list[dict]:
    path = cache_dir / f"{ids[0]:09d}-{ids[-1]:09d}-{len(ids)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    features = service({
        "objectIds": ",".join(map(str, ids)),
        "outFields": ",".join(ATTRIBUTES.values()),
        "returnGeometry": "true",
        "outSR": str(NZTM),
    })["features"]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(features), encoding="utf-8")
    os.replace(tmp, path)
    return features


def run(service: Service, out: Path = OUT, cache_dir: Path = CACHE, chunk: int = CHUNK) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected = service({"where": "1=1", "returnCountOnly": "true"})["count"]
    ids = sorted(service({"where": "1=1", "returnIdsOnly": "true"})["objectIds"])

    rows = []
    for start in range(0, len(ids), chunk):
        rows.extend(to_row(f) for f in _fetch_chunk(service, ids[start:start + chunk], cache_dir))
    rows.sort(key=lambda r: r["unit_id"])

    if len(rows) != expected or len({r["unit_id"] for r in rows}) != len(rows):
        raise IncompletePull(f"fetched {len(rows)} rating units, service reports {expected}")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, out)
    return summarise(rows)


def summarise(rows: list[dict]) -> dict:
    by_use: dict[str, list[int]] = {}
    for r in rows:
        if r["capital_value"] != "":
            by_use.setdefault(r["land_use"] or "(blank)", []).append(int(r["capital_value"]))

    def median(values: list[int]) -> int:
        s = sorted(values)
        return s[len(s) // 2]

    return {
        "rows": len(rows),
        "valuation_dates": sorted({r["valuation_date"] for r in rows if r["valuation_date"]}),
        "without_geometry": sum(1 for r in rows if r["x_nztm"] == ""),
        "land_use_top": [
            {"land_use": use, "count": len(v), "median_capital_value": median(v)}
            for use, v in sorted(by_use.items(), key=lambda kv: -len(kv[1]))[:8]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args(argv)
    summary = run(http_service(), args.out, args.cache)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
