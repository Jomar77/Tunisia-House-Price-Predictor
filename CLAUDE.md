# CLAUDE.md

Tunisia house price predictor: FastAPI serving a linear model from safetensors, React frontend on Vercel, API on the homelab.

## Stack
- **Backend** (`backend/`): Python 3.12 (Dockerfile, CI and the lock files), FastAPI + uvicorn. Runtime deps hashed in `requirements.txt` (from `requirements.in` with uv); ML deps in `requirements-ml.txt`.
- **ML** (`ml/`): scikit-learn, pandas, numpy; notebooks and training scripts.
- **Frontend** (`frontend/`): React 18 + TypeScript + Vite. Vercel rewrites `/api/v1` to the homelab API.
- Naming: PascalCase components, camelCase TypeScript functions, snake_case Python.

## Commands
- Setup (Linux): `python3.12 -m venv .venv && . .venv/bin/activate && pip install --require-hashes -r requirements.txt && pip install -r requirements-dev.txt` (as CI does); `pip install -r requirements-ml.txt` to retrain.
- Tests: `pytest` (Windows: `py -3.12 -m pytest`)
- Retrain: `python -m ml.train` rewrites everything in `artifacts/`; `tests/test_train.py` fails if the committed artifacts don't match a fresh run.
- Runtime-only import check: `python -c "import backend.main"`
- Model gate: `python -m ml.gate` (CI's model job runs it with the base branch's model; fails if the artifacts break or the model gets worse)
- Frontend: `cd frontend && npm run lint && npm test && npm run build` (component tests: vitest + Testing Library in jsdom)
- Dev: `npm run dev` (backend + frontend via concurrently)

## Things Claude gets wrong here
- Python is 3.12, not 3.14. Don't use 3.13+ syntax in backend code.
- Prices come back in the currency the API says; don't assume EUR or TND in the UI.
- Deploy order: rebuild the API image before the frontend deploys when the API response changes.

## Working rules
- **TDD:** write the failing test first, see it fail for the right reason, then implement. Run the full suite before every commit. Never commit with failing tests.
- **Bug fixes:** commit the failing test on its own first, then `touch .claude/test-lock` (blocks test edits, see `.claude/hooks/lock_tests.py`) while you fix the code. Remove the lock after.
- **/yolo:** work PLAN.md's unchecked items in order, one commit per item (conventional commits), tick the item, append to STATUS.md. Before stopping, update SESSION_NOTES.md: done, decisions, what's left, what needs a human.
- **Circuit breakers:** stop the item, note it in STATUS.md and move on if a test fails 3 times on the same fix, a command errors twice in a row, it needs a human decision, or it needs a new dependency.

## Security
- Never read, print or log `.env` files or secret values; reference env vars by name, put new ones in `.env.example`.
- Never force-push, never `rm -rf`, never work outside this repo (`.claude/safety_check.py` blocks the worst).
- Don't edit `.env` files or `.claudeignore`. Don't add dependencies without saying so in the PR.

## Merge policy
- One issue per PR, small diffs, branch from `main`. Use the PR template: Before/After, Proof (test output, screenshots at 390px and 1280px for UI).
- Before merge: CI green (GitHub Actions; a Vercel preview is not a gate) **and** a `reviewer` agent verdict of PASS (`.claude/agents/reviewer.md` with `REVIEW.md`, fresh context, never the session that wrote the code).
- Routine PRs: squash-merge once both hold.
- One-way doors (migrations, auth, secrets/env handling, CORS/CSP/headers, rate limits, deploy/infra config, major dependency upgrades): label `one-way-door`, leave open for Jom.
- A review finding that comes up twice becomes a lint rule or test; if it can't, add one line under "Things Claude gets wrong".
- Keep this file to about one page. Put only what Claude can't see from the code.
