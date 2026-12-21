# NZ house price predictor: plan (20 Dec 2026)

Goal (Jom): an NZ version of the Tunisia predictor. Estimate a home's current price from its features,
plus hazard risk (flood, earthquake/liquefaction, others) and a news sentiment signal per neighbourhood.

Smallest version that meets it: Christchurch only, reuse the Tunisia stack (FastAPI hexagonal backend,
React/Vite frontend, homelab API + Vercel), open public data only.

21 Dec NZ: Jom said yes and created Jomar77/nz-house-price-predictor as a copy of the Tunisia repo, so the
backend, frontend, ml/train.py and CI are already here to adapt. Step 1 is on branch feat/1-pull-rating-units.

## What the Tunisia project actually is (read 20 Dec, main @ b902f04)
- Linear regression, safetensors weights, 4 numeric inputs (area, rooms, bathrooms, age) + one-hot location (60 buckets).
- 1,431 training rows of scraped listing (asking) prices, EUR. Refuses inputs outside the trained range (#38).
- Reusable as-is: backend/domain (predictor, vectorizer), adapters/api, frontend, CI, CLAUDE.md rules.

## Decision 1: the price label (the hard part)
NZ has no open per-property sale price data.

| Option | What it is | Verdict |
|---|---|---|
| Council rating capital value (CV) | Per-property CV, land value, improvements, land use, category code, coordinates. Open via council/ECan ArcGIS services. | **Recommended.** Open and complete. It is QV's mass appraisal at the valuation date, not a sale price. |
| CV indexed to today | CV x (area's current median / median at valuation date), using HUD's monthly sales dashboard (District Valuation Roll sales, XLSX download). | **Recommended on top of CV** for "current price". |
| Listing asking prices | Scrape Trade Me / realestate.co.nz like Tunisia did. | Not recommended. Trade Me's API is only for in-trade sellers listing goods; scraping risks their terms. |
| Sale prices from work (QV/Cotality licence) | | No. Keep employer data and licences out so the project stays yours. |

Checked 20 Dec: ECan layer `gis.ecan.govt.nz/arcgis/rest/services/Beta/PropertySearchData/MapServer/14`
returns per-property CapitalValue, LandValue, ImprovementsValue, Improvements (e.g. "DWG OBS OI"), LandUse,
Category (e.g. RD197B), lat/long for Christchurch (TLA 060) and other Canterbury councils. Its PublishDate is
June 2018, so values are stale. Use CCC's own service instead (found 21 Dec NZ):
`gis.ccc.govt.nz/arcgis/rest/services/CorporateData/Rating/MapServer/2` (Revaluation Rating Unit, OpenData):
187,522 rating units, current CV/land/improvements, valuation date 1 Aug 2025, address, locality, land use,
rating category, parcel polygon. ECan's same service has layer 8 MBIE Technical Classes (TC zones) and layer 7
school zones, useful for steps 2-3. Licences unconfirmed (usually CC BY 4.0).

## Decision 2: hazards and news, learned not hand-set
- Hazards go in as model features, and the model learns their effect. Fixed "points" would be wrong:
  Mendoza, Dunker and Reale (UC, arXiv 2307.13232) found Christchurch TC3 land sold ~21.9% lower in 2014-16,
  with the gap mostly gone by 2020-21. The effect moves over time.
- Caveat: CV valuers already price hazards in, so the learned effect is the valuer's view, not the market's.
- News sentiment: shown beside the estimate as its own signal, not added to the price, until it is tested.
  Reason: CV labels change only at revaluations (every ~3 years), so there is no monthly price to test a
  sentiment effect against. Suburb-level news is sparse and place-name matching is noisy.
  Decision rule written now: sentiment enters the price only if it lowers held-out error on a time split.

## Data sources (Christchurch first)
| Layer | Source | Checked today |
|---|---|---|
| Rating units, CV | CCC open data / ECan PropertySearchData layer 14 | ECan layer yes (2018 values) |
| Liquefaction vulnerability, TC zones | CCC "Liquefaction Vulnerability (OpenData)", ECan liquefaction services | Listed on data.govt.nz, not opened |
| Flood | CCC flood management areas (district plan), ECan | Not checked |
| Tsunami, coastal inundation, sea level rise | ECan tsunami zones, NZ SeaRise | Not checked |
| Active faults, shaking | Earth Sciences NZ active faults; Natural Hazards Portal (Bay of Plenty pilot only) | Portal sources page read |
| Neighbourhood | Stats NZ SA2 2025, NZDep2023, school zones, LINZ addresses/building outlines, Police victimisations | Not checked |
| Current-price index | HUD property sales dashboard XLSX | Page read |
| News | GDELT (geocoded, tone) + RNZ/Stuff RSS, matched to SA2 names | Not checked |

## PRs in landing order
Dependency graph: 1 -> 2 -> 3 -> 4 -> 5 -> 6. 7 branches from 1 and is independent of 2-6.

1. **Data spine.** Script pulls Christchurch rating units to CSV with land area and NZTM centroid (reruns from a page cache, 500 ids a page). Built 21 Dec: ml/scripts/pull_rating_units.py, 4 tests pass; the live pull has not run (this sandbox can't reach gis.ccc.govt.nz).
   Verify: row count matches the service's count; residential share; CV histogram sane.
2. **Hazard join.** Point-in-polygon per property: liquefaction/TC, flood area, tsunami zone, coastal, fault distance.
   Verify: share of properties per hazard class vs council-published figures; spot-check 10 addresses on Canterbury Maps.
3. **Neighbourhood features.** SA2, NZDep, distance to CBD, school zone, category code parsed (era, quality).
4. **Models.** Tunisia-style linear baseline, then LightGBM. Spatial cross-validation by SA2 blocks (no leaking neighbours).
   Verify: median absolute % error on held-out SA2s, baseline vs LightGBM, spread across folds kept with the number.
5. **Index to today.** HUD monthly medians move CV-date estimates to the current month. Verify against HUD's own medians.
6. **API + frontend.** Reuse Tunisia backend/frontend: inputs -> estimate + per-feature contributions ("liquefaction -4%").
   Verify: live call on 3 real addresses at 390px and 1280px.
7. **News signal (display only).** Suburb sentiment score + article list, separate panel.

## Still unproven
- Whether CCC's current CV dataset is open with the fields above (catalogue blocked).
- Data licences.
- Model accuracy (no run yet).
