---
license: mit
language:
  - en
library_name: safetensors
pipeline_tag: tabular-regression
tags:
  - tabular-regression
  - real-estate
  - house-prices
  - tunisia
  - ridge-regression
---

# Tunisia house price predictor

A ridge regression that estimates the asking price of a house in Tunisia, in euros, from its area, rooms, bathrooms, age and location, with a 90% price range. It is the model behind [tunisian.jncrd.dev](https://tunisian.jncrd.dev/). Code, data and training: [github.com/Jomar77/Tunisia-House-Price-Predictor](https://github.com/Jomar77/Tunisia-House-Price-Predictor).

Treat an estimate as a rough guide, not a valuation: the scores below show how far off it tends to be.

## Model details

- **Type:** ridge regression on log(price), penalty picked by leave-one-out from a fixed list (alpha 0.3 in this build).
- **Inputs:** 45 features. Four numbers (`area` in m², `rooms`, `bathrooms`, `age` in years), then one column per location. Locations with more than 10 training listings get their own column; the rest share `other`.
- **Output:** log(price in EUR). Take `exp()` for the estimate.
- **Weights:** 46 numbers (`coef`, shape 45, and `intercept`, shape 1) in float64 safetensors. No pickle and no ML framework: numpy and `safetensors` load it.
- **Price range:** the estimate times `exp(log_residual_low)` and `exp(log_residual_high)` from `model_metadata.json`, conformal quantiles (roughly the 5th and 95th percentiles, with the finite-sample correction) of 5-fold out-of-fold log residuals, from training rows inside the input ranges and before the price filters. One range for every location.
- **Training is reproducible:** `python -m ml.train` with fixed seeds rebuilds byte-identical weights.

## Intended use

- A demo of an honest, small, reproducible pricing model.
- A rough first look at what a listing in one of the covered areas might ask.

Out of scope: valuations, lending, tax, insurance or any decision about a real sale. Areas outside the covered list, and houses outside the input ranges below.

## Training data

- **File:** `ml/data/data.csv` in the GitHub repo, 8,129 Tunisian property listings, added to the repo in February 2023.
- **Source:** the Kaggle community competition [Tunisian House prices prediction](https://www.kaggle.com/competitions/tunisian-house-prices-prediction/data).
- **Data licence:** Kaggle lists it as "Subject to Competition Rules", and the competition's rules page holds only Kaggle's placeholder text, so no rule grants or forbids reuse of the data or of models trained on it. Kaggle's own terms of use still apply. The MIT licence on this card is the repo's and grants no rights to the listings themselves.
- **Prices:** listing (asking) prices, not sale prices. Converted to EUR at the fixed rate the dataset was built with, 0.31 EUR per TND.
- **After cleaning:** 1,066 training rows and 537 held-out test rows.

Cleaning, in order (`ml/train.py`):

1. Drop rows missing any kept column, and rows whose EUR and TND prices disagree with the fixed rate.
2. Drop implausible rows: under 29.33 m² per room, or at least two more bathrooms than rooms. Turn age ranges such as `10-20` into their midpoint, and drop rows whose age can't be read as a number.
3. Drop duplicate listings (same price, location, area and rooms).
4. Split 80/20 with `random_state=10`, before any rule that learns from prices. Steps 1 to 3 are fixed rules, so no threshold comes from the test rows.
5. On the training rows only: bucket rare locations into `other`, drop price-per-m² outliers (outside the mean ± 1 standard deviation) per location, and drop listings priced per m² below the mean for the same location with one room fewer, where that group has more than 5 listings.

The test rows are never filtered on price.

## Input ranges

The live API refuses inputs outside the 1st to 99th percentile of the training rows:

| Feature | Min | Max |
|---|---|---|
| area (m²) | 51 | 1120 |
| rooms | 1 | 12 |
| bathrooms | 1 | 6 |
| age (years) | 0 | 40 |

## Evaluation

Scored on 511 held-out listings, leaving out 26 test listings outside the input ranges above. Figures come from `artifacts/metrics.json`.

| Metric | Value |
|---|---|
| Median error | 24.7% |
| Mean absolute error | €65,872 |
| Within 20% of the listed price | 42.3% |
| 90% range contains the listed price | 90.0% |

Other models on the same rows, for reference (not served):

| Model | Median error | Mean absolute error | Within 20% |
|---|---|---|---|
| Ridge without age | 24.5% | €65,613 | 42.5% |
| Boosted trees (scikit-learn defaults) | 25.9% | €72,423 | 40.7% |
| TabPFN v2 (offline, about 13 s per prediction on CPU) | 23.3% | €68,631 | 46.2% |

By location:

| Location | Test rows | Median error | Mean absolute error | Within 20% | Range coverage |
|---|---|---|---|---|---|
| Hammamet | 22 | 22.7% | €46,023 | 45.5% | 95.5% |
| Djerba | 13 | 15.6% | €32,577 | 61.5% | 92.3% |
| Hammamet Nord | 18 | 14.0% | €61,542 | 66.7% | 94.4% |
| Cité Ennasr 2 | 27 | 22.4% | €36,420 | 44.4% | 100.0% |
| La Soukra | 24 | 27.7% | €49,803 | 37.5% | 100.0% |
| Cité El Wafa | 14 | 11.4% | €11,873 | 85.7% | 100.0% |
| Les Jardins de Carthage | 19 | 19.5% | €41,989 | 52.6% | 100.0% |
| Aouina | 14 | 14.2% | €17,517 | 57.1% | 92.9% |
| Kélibia | 16 | 33.5% | €29,310 | 6.2% | 87.5% |
| Ain Zaghouan Nord | 15 | 27.3% | €35,451 | 20.0% | 100.0% |
| Chotrana 1 | 8 | 35.5% | €87,558 | 37.5% | 87.5% |
| La Marsa | 13 | 33.6% | €228,920 | 38.5% | 76.9% |
| Hammamet Sud | 14 | 13.8% | €75,077 | 57.1% | 85.7% |
| Sahloul | 7 | 13.5% | €16,499 | 57.1% | 100.0% |
| El Menzah 9 | 4 | 33.9% | €616,061 | 25.0% | 75.0% |
| Les Berges Du Lac 2 | 10 | 29.8% | €65,340 | 40.0% | 100.0% |
| Yasmine Hammamet | 5 | 18.5% | €48,759 | 60.0% | 80.0% |
| Nabeul | 14 | 34.1% | €61,250 | 42.9% | 78.6% |
| Gammarth | 8 | 41.1% | €369,146 | 37.5% | 50.0% |
| Le Bardo | 4 | 53.3% | €98,176 | 0.0% | 75.0% |

Many locations have under 15 test rows, so their figures are noisy.

## Limits

- **Asking prices, not sales.** Listings can sit well above what a house sells for.
- **Fixed exchange rate.** Prices use 0.31 EUR per TND and are not adjusted for inflation or market change since the listings were collected.
- **Location coverage.** Only 40 named locations have their own column. Every other area is priced as one shared `other` group, so a house there gets no local adjustment.
- **Some areas are much weaker.** The dearest areas have the biggest errors in euros, and in a few locations the 90% range misses far more often than 1 in 10. The by-location table shows which.
- **Few features.** No condition, land size, view, garage or exact position, though some of these are in the raw data.

## How to use

Replace `YOUR_HF_USERNAME` with the account that holds this repo.

```python
import json, math
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file

REPO_ID = "YOUR_HF_USERNAME/tunisia-house-price-predictor"
get = lambda f: hf_hub_download(REPO_ID, f)

w = load_file(get("tunisia_home_prices_model.safetensors"))
cols = json.load(open(get("columns.json")))["data_columns"]
meta = json.load(open(get("model_metadata.json")))

def estimate(area, rooms, bathrooms, age, location):
    x = np.zeros(len(cols))
    for name, value in {"area": area, "rooms": rooms, "bathrooms": bathrooms, "age": age}.items():
        lo, hi = meta["input_ranges"][name]["min"], meta["input_ranges"][name]["max"]
        if not lo <= value <= hi:  # the live API refuses these too
            raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
        x[cols.index(name)] = value
    x[cols.index(location if location in cols else "other")] = 1.0
    price = math.exp(x @ w["coef"] + w["intercept"][0])
    r = meta["price_interval"]
    return round(price), round(price * math.exp(r["log_residual_low"])), round(price * math.exp(r["log_residual_high"]))

print(estimate(150, 4, 2, 10, "La Marsa"))  # (227942, 104732, 431241) EUR: estimate, low, high
```

## Files

| File | What it is |
|---|---|
| `tunisia_home_prices_model.safetensors` | The weights: `coef` and `intercept`. |
| `columns.json` | Feature order. The vector must follow `data_columns` exactly. |
| `model_metadata.json` | Training settings, price range, input ranges, location counts, data hash and package versions. |
| `metrics.json` | Every score on this card, plus per-location figures. |

## Licence

MIT, the same as the GitHub repo. It covers the code and these model files, not the training listings, which stay under their Kaggle dataset's terms.
