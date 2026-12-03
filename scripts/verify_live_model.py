"""Verify that the deployed ComplaintIQ app serves the expected model version.

Steps: (1) ask the app to reload its champion model, (2) wait until /ready,
(3) check that /model-info reports the expected version, (4) make a real
prediction. Skips with a notice when APP_URL or ADMIN_TOKEN is not configured.
Uses only the standard library so a workflow needs no extra install.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

SAMPLE_TEXT = "I was charged an unexpected fee on my credit card and the bank will not fix it."
PREDICTION_KEYS = {
    "product",
    "product_confidence",
    "issue_group",
    "issue_group_confidence",
    "issue_top3",
}


def call(method, url, token=None, body=None, timeout=300.0):
    """Return (status_code, parsed_json_or_None). Status 0 means no connection."""
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif method == "POST":
        data = b""
    if token:
        headers["X-Admin-Token"] = token
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            return response.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, None


def run(
    url,
    expected_version,
    token,
    skip_reload=False,
    ready_timeout=180.0,
    poll_interval=5.0,
    request_timeout=300.0,
):
    """Return 0 when the live app serves the expected version, 1 otherwise."""
    if not url:
        print("::notice::Live verification skipped: APP_URL is not configured.")
        return 0
    if not skip_reload and not token:
        print("::notice::Live verification skipped: ADMIN_TOKEN is not configured.")
        return 0

    base = url.rstrip("/")

    if not skip_reload:
        status, body = call("POST", f"{base}/admin/reload", token=token, timeout=request_timeout)
        if status != 200:
            print(f"::error::Reload request failed with status {status}.")
            return 1
        print(f"Reload accepted: {body}")

    deadline = time.monotonic() + ready_timeout
    while True:
        status, _ = call("GET", f"{base}/ready", timeout=request_timeout)
        if status == 200:
            break
        if time.monotonic() >= deadline:
            print(f"::error::The app was not ready after {ready_timeout:.0f} seconds (last status {status}).")
            return 1
        time.sleep(poll_interval)
    print("App is ready.")

    status, info = call("GET", f"{base}/model-info", timeout=request_timeout)
    if status != 200 or not isinstance(info, dict):
        print(f"::error::/model-info failed with status {status}.")
        return 1
    served = str(info.get("model_version"))
    if served != str(expected_version):
        print(f"::error::The app serves model version {served}, expected {expected_version}.")
        return 1
    print(f"Model version {served} is being served, as expected.")

    status, prediction = call(
        "POST", f"{base}/predict", body={"text": SAMPLE_TEXT}, timeout=request_timeout
    )
    if status != 200 or not isinstance(prediction, dict) or not PREDICTION_KEYS <= set(prediction):
        print(f"::error::A real prediction failed (status {status}).")
        return 1
    print("A real prediction succeeded.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("APP_URL", ""))
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--skip-reload", action="store_true")
    parser.add_argument("--ready-timeout", type=float, default=180.0)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    args = parser.parse_args(argv)
    return run(
        args.url,
        args.expected_version,
        os.environ.get("ADMIN_TOKEN", ""),
        skip_reload=args.skip_reload,
        ready_timeout=args.ready_timeout,
        poll_interval=args.poll_interval,
    )


if __name__ == "__main__":
    sys.exit(main())