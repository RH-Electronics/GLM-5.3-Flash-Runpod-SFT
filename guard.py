"""Opt-in server timer BEFORE dependencies. No create, restart, or delete operation."""

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path


def api(method, suffix="", obj=None):
    url = "https://api.runpod.io/v2/pods/" + POD + suffix
    req = urllib.request.Request(
        url,
        method=method,
        headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
        data=None if obj is None else json.dumps(obj).encode(),
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read() or b"{}")


def parsed(t):
    return datetime.fromisoformat(t.replace("Z", "+00:00"))


def arm(minutes):
    info = api("GET")
    if info.get("id") != POD or "stop" not in info.get("actions", []):
        raise RuntimeError("RunPod did not offer stop for this Pod. No job started.")
    deadline = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    # Leave an earlier deadline intact.
    if not info.get("stopAt") or parsed(info["stopAt"]) > deadline:
        info = api("PATCH", obj={"stopAt": deadline.replace(microsecond=0).isoformat()})
    at = parsed(info["stopAt"])
    if at > deadline + timedelta(seconds=2):
        raise RuntimeError("RunPod returned a later deadline than requested")
    print("RunPod server deadline:", at.isoformat(), flush=True)
    return (at - datetime.now(timezone.utc)).total_seconds()


def stop():
    for attempt in range(3):
        try:
            api("POST", "/action", {"action": "stop"})
            print("RunPod accepted stop request", flush=True)
            return
        except Exception as ex:
            print("Stop attempt failed:", type(ex).__name__, flush=True)
            time.sleep(2)
    raise RuntimeError("Cannot verify stop. Check the RunPod console now.")


def launch(args, seconds):
    child = subprocess.Popen(
        ["bash", str(Path(__file__).with_name("pipeline.sh")), *args],
        start_new_session=True,
    )

    def forward(*_):
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGINT, forward)
    signal.signal(signal.SIGTERM, forward)
    try:
        return child.wait(timeout=None if seconds is None else max(1, seconds - 120))
    except subprocess.TimeoutExpired:
        print("Deadline near, requesting checkpoint", flush=True)
        forward()
        try:
            child.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        return 124


if __name__ == "__main__":
    KEY = os.environ.pop("RUNPOD_API_KEY", "")
    POD = os.environ.get("RUNPOD_POD_ID", "")
    budget = os.environ.get("STOP_AFTER_MIN")
    if budget is None:
        if POD:
            print(
                "Automatic Pod stop OFF. Billing continues until you stop the Pod.",
                flush=True,
            )
        sys.exit(launch(sys.argv[1:], None))
    if (
        not KEY
        or not re.fullmatch("[a-zA-Z0-9_-]+", POD)
        or not budget.isdecimal()
        or not 5 <= int(budget) <= 10080
    ):
        sys.exit(
            "Need current RUNPOD_POD_ID, scoped RUNPOD_API_KEY and STOP_AFTER_MIN=5..10080. Check Pod manually."
        )
    try:
        seconds = arm(int(budget))
    except Exception as ex:
        sys.exit(
            f"Could not confirm server deadline ({type(ex).__name__}). Job not started. Check/stop Pod in console."
        )
    try:
        if seconds < 150:
            sys.exit("Existing stopAt too close")
        sys.exit(launch(sys.argv[1:], seconds))
    finally:
        stop()
