# Tunisia House Price Predictor

Estimates the price of a house in Tunisia from its area, rooms, bathrooms, age and location. Live at [tunisian.jncrd.dev](https://tunisian.jncrd.dev/).

The model is a ridge regression on log price, trained on about 1,000 listings in `ml/data/data.csv`. On the held-out test rows the median error is about 25%, and about 42% of estimates land within 20% of the real price (`artifacts/metrics.json` has the exact figures). Prices come back in EUR, the currency of the training data. Treat an estimate as a rough guide, not a valuation.

## How it fits together

| Folder | What it is | Where it runs |
|---|---|---|
| `frontend/` | React 19 + TypeScript + Vite + TanStack Query. | Vercel. `frontend/vercel.json` rewrites `/api/v1` to the API. |
| `backend/` | FastAPI app that loads the model from safetensors (no pickle) at startup. | Docker on the homelab, at `tunisian-api.jncrd.dev`. |
| `artifacts/` | The served model: `columns.json` (feature order), `model_metadata.json`, `metrics.json`, and the weights. | Copied into the API image. |
| `ml/` | Training (`ml/train.py`), the model gate, the exploration notebook and SQL drift checks. Not in the API image. | Your machine and CI. |

API endpoints, all under `/api/v1`:

- `POST /predict`: price estimate with a 90% range.
- `GET /metadata`: supported locations, features and the model's measured quality.
- `GET /health`: 200 once the model is loaded, 503 before.

Interactive docs are at `/docs` when the API is running.

## Run it locally

You need Python 3.12 and Node 18 or later.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements.txt
pip install -r requirements-dev.txt
python -m uvicorn backend.main:app --reload --port 8000
```

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
```

In dev the frontend calls `VITE_API_URL` (set it to `http://localhost:8000/api/v1`). Production builds always call `/api/v1` on their own origin.

The API allows any origin unless `CORS_ALLOW_ORIGINS` (comma-separated) is set. Set it in production.

## Tests

The same checks CI runs:

```bash
pytest                                       # backend, model and docs tests
cd frontend && npm run lint && npm test && npm run build
```

`tests/loadtest/k6_predict.js` is a k6 load test, run by hand.

## Retrain the model

```bash
pip install -r requirements-ml.txt
python -m ml.train
```

This rewrites everything in `artifacts/` from `ml/data/data.csv`. Seeds are fixed, so two runs give byte-identical weights, and `tests/test_train.py` fails if the committed artifacts don't match a fresh run. Retrain after any change under `ml/`. `python -m ml.gate` (run in CI) fails if the new model is worse than the one on `main`.

`metrics.json` also keeps offline-only reference scores on the same test rows. TabPFN v2 is one: `pip install -r ml/requirements-tabpfn.txt` (pulls in PyTorch) and `python -m ml.tabpfn_reference`. It isn't served.

## Deploy

- **Frontend:** merge to `main` and Vercel builds `frontend/`.
- **API:** build the image from the root `Dockerfile` and run it on the homelab. `deploy/compose.example.yml` is the reference stack (pinned tag, read-only filesystem, dropped capabilities, resource limits, health check, no published ports). Copy it to the host by hand; nothing in this repo deploys it.

When the API response changes, rebuild the API before the frontend deploys.

## More docs

- `PLAN.md`: what's done and what's open.
- `ml/MODEL_CARD.md`: the model card: what the model is for, its scores and its limits.
- `docs/`: test plan and implementation notes.
- `CLAUDE.md`: conventions for AI-assisted work on this repo.

## License

MIT. See [LICENSE](LICENSE).
