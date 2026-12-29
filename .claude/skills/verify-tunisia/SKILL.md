---
name: verify-tunisia
description: Launch and drive the Tunisia House Price Predictor (FastAPI API + React/Vite form) the way a user does, in a real browser, and capture proof. Use to prove a change to the estimate form, the location picker, input validation, the story tabs or the API response actually works end to end, or to check the live site at tunisian.jncrd.dev.
---

# verify-tunisia

The app is one page: a story panel (tabs) on the left and the price form on the right. The form loads `/api/v1/metadata`, the user fills area, rooms, bathrooms, age and a location, and `POST /api/v1/predict` returns a price card. No accounts, no database, no external keys: the model is read from `artifacts/` at API startup.

Everything goes through one helper:

```bash
S=.claude/skills/verify-tunisia/scripts/control.sh   # from the repo root
$S up                 # API :5400 + Vite dev frontend :5401
$S doctor             # read-only: is this instance ours and usable?
$S drive <journey>    # predict | location | validation | story
$S down               # stop what up started; evidence stays
$S live               # read-only checks of https://tunisian.jncrd.dev
```

Feature recipes are in [features/README.md](features/README.md). Read it before driving.

## Launch

`$S up` does, from a clean checkout:

1. Creates a Python 3.12 venv in `/tmp/verify-tunisia-state/venv` (first run only) with `pip install --require-hashes -r requirements.txt`, and runs `npm ci` in `frontend/` if `node_modules` is missing.
2. Starts `uvicorn backend.main:app` on `127.0.0.1:5400` from the repo root, and waits for `GET /api/v1/health` to answer 200. That is readiness: it answers 503 until the model is loaded (`/health` without the prefix is liveness and answers before).
3. Starts `npx vite --port 5401 --strictPort` in `frontend/` with `VITE_API_URL=http://127.0.0.1:5400/api/v1`, and waits for the page.

Ready means it prints `ready: web http://127.0.0.1:5401 api http://127.0.0.1:5400`. It refuses to start if either port is already taken, so it never drives someone else's instance. Logs: `/tmp/verify-tunisia-state/{api,web}.log`. Change ports with `VERIFY_API_PORT` / `VERIFY_WEB_PORT`, scratch dir with `VERIFY_STATE`.

There is no data dir or seed: the served model, its 40 locations, input ranges and quality figures all come from the committed `artifacts/`. A retrain (`python -m ml.train`) changes prices; journeys compare prices to each other, never to fixed numbers.

The dev frontend calls the API cross-origin (CORS is `*` unless `CORS_ALLOW_ORIGINS` is set). Production instead calls `/api/v1` on its own origin through `frontend/vercel.json`; that rewrite is only checked by **Live check**.

## Doctor

`$S doctor` (read-only) checks: both PIDs from `up` are alive, `/api/v1/health` says `model_loaded: true`, `/api/v1/metadata` answers (prints model version, location count, currency, whether quality figures are sent), the page title is `Tunisia House Price Predictor`, and the git commit being served. Any `FAIL` line: run `$S down`, read the logs, `$S up` again.

## Drive

`$S drive <journey>` runs `scripts/drive.mjs` in Chromium. On a box with no browser (the default) it runs in Docker:

```bash
docker run --rm --network host -v /tmp/verify-tunisia-state/pw:/w:ro -v <out>:/out \
  mcr.microsoft.com/playwright:v1.49.0-noble node /w/drive.mjs <journey>
```

The `playwright@1.49.0` package is installed once by the host's npm into `/tmp/verify-tunisia-state/pw` (browser download skipped; the image has Chromium), because the container's npm may not trust the box's TLS proxy. On a box with a local Playwright Chromium (`npx playwright install chromium`), set `VERIFY_LOCAL_BROWSER=1` to skip Docker. The package version must match the image tag.

Handles used (all from `frontend/src/components/form/PredictionForm.tsx`): labels `Area (m²)`, `Rooms`, `Bathrooms`, `Age (years)`, `Location` (always `exact: true`: `Rooms` also matches `Bathrooms`), button `Predict Price`, result `region` named `Estimated price`, note `#location-note`, story `tab`s `Machine Learning`, `Frontend`, `Backend`, `Deployment`. Locations are chosen by their visible label, as a user does.

Each journey also records every `/api/v1/*` call the page made (request body and response) so a failure says whether the value was lost in the page or in the API.

API-only checks need no browser: `curl -s -X POST localhost:5400/api/v1/predict -H 'content-type: application/json' -d '{"area":120,"rooms":3,"bathrooms":2,"age":5,"location":"La Marsa"}'`.

## Evidence

Each drive writes to `${VERIFY_OUT:-/tmp/verify-tunisia}/<UTC timestamp>-<journey>/`:

- `<step>.png` (full page) and `<step>.aria.txt` (ARIA snapshot) for each proven state, `failure.png`/`failure.aria.txt` on a failure.
- The two panels scroll inside the window, so a "full page" PNG is the viewport; the `.aria.txt` beside it has all the text.
- `network.json`: every API call with request and response bodies.
- `result.json`: each PASS/FAIL assertion with the values it compared, and `ok`.

Proof standards: drive the form, never call internal setters or post to the API instead of clicking. Prove the action and the resulting state: the request the click sent, what the API answered, and what the card shows. For UI changes the repo's PR template wants 390px and 1280px screenshots (`predict` journey makes both). Nothing is mocked: the real API serves the real model. Copy evidence you cite in a PR somewhere durable; `/tmp` is the default only.

## Live check

`$S live` (never touches the form, never signs in): `GET https://tunisian.jncrd.dev/` is 200 with the page title, `GET /api/v1/health` through the Vercel rewrite says `model_loaded: true`, `/api/v1/metadata` answers, and one stateless `POST /api/v1/predict` for `La Marsa` (stores nothing) answers `location_matched: true`. That last check fails when the live API image is older than the frontend, which shows every location as "Other area" (see features/location.md). Override the URL with `VERIFY_LIVE_URL`. Some sandboxes block the host; then this check can't run there.

## Cleanup

`$S down` kills the process groups whose PIDs `up` saved (uvicorn; vite and its esbuild), removes any leftover `verify-tunisia-*` container, and deletes the PID files. It never kills by name and never touches `/tmp/verify-tunisia/` (evidence). The venv and playwright install in `/tmp/verify-tunisia-state/` stay for the next run; `rm -r /tmp/verify-tunisia-state` resets them. Run `$S down` after every failed attempt too.

## Helpers

- `scripts/control.sh up|doctor|drive <journey>|down|live`: shown above. Executable.
- `scripts/drive.mjs <journey>`: the browser journeys. Not run directly; `control.sh drive` sets `WEB`, `API`, `OUT` and installs Playwright. Add a journey by adding a key to its `journeys` object and a section to the matching feature file.

Keep the map honest as the app changes with `/pstack:maintain-verification-skill`.
