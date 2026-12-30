#!/usr/bin/env bash
# verify-tunisia control script. Run from anywhere inside the repo.
#   control.sh up            start API (:5400) + Vite dev frontend (:5401)
#   control.sh doctor        read-only: is this instance ours and usable?
#   control.sh drive <name>  run scripts/drive.mjs journey <name> in a browser
#   control.sh down          stop only what `up` started (by PID); evidence stays
#   control.sh live          read-only curl checks of the live site
set -euo pipefail

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(git -C "$SKILL_DIR" rev-parse --show-toplevel)"
API_PORT="${VERIFY_API_PORT:-5400}"
WEB_PORT="${VERIFY_WEB_PORT:-5401}"
STATE="${VERIFY_STATE:-/tmp/verify-tunisia-state}"   # PIDs, logs, venv (scratch)
VENV="${VERIFY_VENV:-$STATE/venv}"
OUT_ROOT="${VERIFY_OUT:-/tmp/verify-tunisia}"         # evidence (never deleted)
PW_IMAGE="mcr.microsoft.com/playwright:v1.49.0-noble"
LIVE="${VERIFY_LIVE_URL:-https://tunisian.jncrd.dev}"
API="http://127.0.0.1:$API_PORT"
WEB="http://127.0.0.1:$WEB_PORT"

port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
wait_for() { # url, seconds
  for _ in $(seq 1 "$2"); do curl -fsS -o /dev/null "$1" 2>/dev/null && return 0; sleep 1; done
  return 1
}

up() {
  mkdir -p "$STATE"
  for p in "$API_PORT" "$WEB_PORT"; do
    if port_busy "$p"; then echo "port $p is already in use; not ours, refusing to start" >&2; exit 1; fi
  done
  if [ ! -x "$VENV/bin/python" ]; then
    python3.12 -m venv "$VENV"
    "$VENV/bin/pip" install -q --require-hashes -r "$REPO/requirements.txt"
  fi
  [ -d "$REPO/frontend/node_modules" ] || (cd "$REPO/frontend" && npm ci --silent)

  # Each service gets its own session; the PID file holds the group leader's PID
  # (written by the shell that then execs), so `down` can kill exactly that group.
  # The redirects sit on the whole subshell so no wrapper keeps the caller's
  # stdout open: `up | tail` used to never return.
  (cd "$REPO" && setsid bash -c 'echo $$ >"$0"; exec "$@"' "$STATE/api.pid" \
      "$VENV/bin/python" -m uvicorn backend.main:app --host 127.0.0.1 --port "$API_PORT" &) \
      </dev/null >"$STATE/api.log" 2>&1
  # /api/v1/health is readiness: 503 until the model is loaded.
  wait_for "$API/api/v1/health" 60 || { echo "API not ready, see $STATE/api.log" >&2; exit 1; }

  (cd "$REPO/frontend" && VITE_API_URL="$API/api/v1" setsid bash -c 'echo $$ >"$0"; exec "$@"' "$STATE/web.pid" \
      npx vite --host 127.0.0.1 --port "$WEB_PORT" --strictPort &) </dev/null >"$STATE/web.log" 2>&1
  wait_for "$WEB/" 60 || { echo "frontend not ready, see $STATE/web.log" >&2; exit 1; }
  echo "ready: web $WEB  api $API  (logs in $STATE)"
}

doctor() {
  local ok=0
  for svc in api web; do
    local pid; pid="$(cat "$STATE/$svc.pid" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "OK   $svc pid $pid (started by up)"; else echo "FAIL $svc not started by this skill"; ok=1; fi
  done
  local h; h="$(curl -fsS "$API/api/v1/health" 2>/dev/null || true)"
  if grep -q '"model_loaded":true' <<<"$h"; then echo "OK   API ready: $h"; else echo "FAIL API /api/v1/health: ${h:-no answer}"; ok=1; fi
  local m; m="$(curl -fsS "$API/api/v1/metadata" 2>/dev/null || true)"
  if [ -n "$m" ]; then
    python3 - "$m" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(f"OK   model {d['model_version']}  {len(d['supported_locations'])} locations  currency {d['currency']}  quality={'yes' if d.get('quality') else 'none'}")
PY
  else echo "FAIL API /api/v1/metadata"; ok=1; fi
  if curl -fsS "$WEB/" 2>/dev/null | grep -q '<title>Tunisia House Price Predictor</title>'; then echo "OK   frontend $WEB"; else echo "FAIL frontend $WEB"; ok=1; fi
  echo "git $(git -C "$REPO" rev-parse --short HEAD) on $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
  return $ok
}

drive() {
  local journey="${1:?journey name, see features/README.md}"
  local out="$OUT_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-$journey"
  mkdir -p "$out"
  local rc=0
  # playwright lives in scratch state, installed by the host's npm (the container's
  # npm may not trust this box's proxy). No browser download: the image has one.
  local pw="$STATE/pw"
  if [ ! -d "$pw/node_modules/playwright" ]; then
    mkdir -p "$pw" && (cd "$pw" && echo '{"private":true}' >package.json &&
      PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm i -s playwright@1.49.0 >/dev/null)
  fi
  cp "$SKILL_DIR/scripts/drive.mjs" "$pw/drive.mjs"
  if [ "${VERIFY_LOCAL_BROWSER:-0}" = 1 ]; then
    # A box with a Playwright Chromium installed (npx playwright install chromium).
    WEB="$WEB" API="$API" OUT="$out" node "$pw/drive.mjs" "$journey" || rc=$?
  else
    # No local browser: Chromium from the Playwright image, on the host network.
    docker run --rm --name "verify-tunisia-pw-$$" --network host --user "$(id -u):$(id -g)" \
      -v "$pw:/w:ro" -v "$out:/out" -e WEB="$WEB" -e API="$API" -e OUT=/out -e HOME=/tmp \
      "$PW_IMAGE" node /w/drive.mjs "$journey" || rc=$?
  fi
  echo "evidence: $out"
  return $rc
}

down() {
  for svc in web api; do
    local f="$STATE/$svc.pid"
    [ -f "$f" ] || continue
    local pid; pid="$(cat "$f")"
    # The PID leads its own process group; kill the group (npx -> vite -> esbuild).
    kill -- "-$pid" 2>/dev/null || true
    for _ in 1 2 3 4 5; do kill -0 -- "-$pid" 2>/dev/null || break; sleep 1; done
    kill -0 -- "-$pid" 2>/dev/null && { echo "WARN $svc group $pid still alive, sending KILL"; kill -9 -- "-$pid"; }
    rm -f "$f"
    echo "stopped $svc ($pid)"
  done
  docker ps -q --filter "name=^verify-tunisia-" | xargs -r docker rm -f >/dev/null
  echo "evidence kept in $OUT_ROOT"
}

live() {
  local rc=0
  code="$(curl -s -o /dev/null -w '%{http_code}' "$LIVE/" || true)"; echo "GET $LIVE/ -> $code"; [ "$code" = 200 ] || rc=1
  curl -fsS "$LIVE/" | grep -q '<title>Tunisia House Price Predictor</title>' && echo "OK   page title" || { echo "FAIL page title"; rc=1; }
  h="$(curl -fsS "$LIVE/api/v1/health" || true)"; echo "health: ${h:-no answer}"; grep -q '"model_loaded":true' <<<"$h" || rc=1
  m="$(curl -fsS "$LIVE/api/v1/metadata" || true)"; [ -n "$m" ] && echo "metadata: $(head -c 200 <<<"$m")..." || { echo "FAIL metadata"; rc=1; }
  # Stateless estimate (stores nothing): an API image older than the frontend lacks
  # location_matched, and the page then shows every location as "Other area".
  p="$(curl -fsS -X POST "$LIVE/api/v1/predict" -H 'content-type: application/json' \
      -d '{"area":120,"rooms":3,"bathrooms":2,"age":5,"location":"La Marsa"}' || true)"
  echo "predict La Marsa: ${p:-no answer}"
  if grep -q '"location_matched":true' <<<"$p"; then echo "OK   live API matches the chosen location"; else echo "FAIL live API answer has no location_matched:true"; rc=1; fi
  return $rc
}

case "${1:-}" in
  up) up ;; doctor) doctor ;; drive) shift; drive "$@" ;; down) down ;; live) live ;;
  *) sed -n '2,7p' "$0"; exit 2 ;;
esac
