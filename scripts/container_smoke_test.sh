#!/usr/bin/env bash
# Smoke test a built ComplaintIQ image with an OFFLINE synthetic test model.
# No DagsHub account and no real secrets are needed.
#
# Usage: bash scripts/container_smoke_test.sh <image> [host-port]
#
# The container creates a tiny model in a local MLflow store (version 1 = champion,
# version 2 = candidate), then starts the API exactly as in production. The script checks
# readiness, that the approved champion is served (not the newer candidate), a real
# prediction, the reload endpoint, and that the frontend is served.
set -euo pipefail

IMAGE="${1:?usage: container_smoke_test.sh <image> [host-port]}"
PORT="${2:-8000}"
NAME="complaintiq-smoke-$$"
URL="http://localhost:${PORT}"

cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then
    echo "::group::Container logs (last 80 lines)"
    docker logs "$NAME" 2>&1 | tail -n 80 || true
    echo "::endgroup::"
  fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  exit "$status"
}
trap cleanup EXIT

docker run -d --name "$NAME" -p "${PORT}:8000" \
  -e MLFLOW_TRACKING_URI=sqlite:////tmp/mlflow/mlflow.db \
  -e ADMIN_TOKEN=smoke-test-token \
  -v "$PWD/scripts:/app/scripts:ro" \
  "$IMAGE" \
  sh -c "python -m scripts.make_test_model && exec uvicorn app.main:app --host 0.0.0.0 --port 8000" >/dev/null

echo "1/3 Waiting for readiness and checking the served version"
python3 -m scripts.verify_live_model --url "$URL" --expected-version 1 --skip-reload --ready-timeout 240 --poll-interval 3

echo "2/3 Reloading the model through /admin/reload"
ADMIN_TOKEN=smoke-test-token python3 -m scripts.verify_live_model --url "$URL" --expected-version 1

echo "3/3 Checking that the frontend is served"
page=$(curl -fsS "$URL/")
grep -qi "<html" <<< "$page"

echo "Container smoke test passed."