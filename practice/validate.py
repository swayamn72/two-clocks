"""Audit a complete public T4 run without loading torch or the model.

python -m practice.validate                  # requires matching sources
python -m practice.validate --historical     # audit older data, ignore source hashes
"""
import argparse
import json
import math
import os
import tempfile
from pathlib import Path

from practice.common import ROOT, benchmark_sha256, engine_sha256
from practice.replay import LIMIT_MS, latency_points, metrics, summarize

OUTPUT = ROOT / "results/practice.json"
WORKLOADS = ("burst", "pressure")
VARIANTS = ("baseline", "optimized", "ablation")
TRIALS = 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def check_environment(env):
    pinned = json.loads((ROOT / "kit/public-oracle.json").read_text(encoding="utf-8"))
    require(env["gpu"].split()[-1:] == ["T4"], "public measurements require a Colab T4")
    for k in ("torch", "transformers", "target_revision"):
        expected = pinned["revision" if k == "target_revision" else k]
        require(env[k] == expected, f"{k} must be {expected}")


def current(data):
    return (data.get("engine_sha256") == engine_sha256()
            and data.get("benchmark_sha256") == benchmark_sha256())


def check_trial(trial, fixture, expected, label):
    peak = trial["peak_allocated_mib"]
    require(number(peak) and peak > 0, f"{label} invalid peak memory")
    keys = {r["request_id"] for r in fixture}
    fields = ("token_ids", "scheduled_arrival_ms", "commit_ms")
    for key in fields:
        require(set(trial[key]) == keys, f"{label} wrong request IDs in {key}")
    records = {}
    for request in fixture:
        rid = request["request_id"]
        rec = records[rid] = {key: trial[key][rid] for key in fields}
        ids, times, at = rec["token_ids"], rec["commit_ms"], rec["scheduled_arrival_ms"]
        where = f"{label} {rid}"
        require(isinstance(ids, list) and isinstance(times, list)
                and len(ids) == len(times) == request["output_tokens"], f"{where} wrong length")
        require(all(type(t) is int and t >= 0 for t in ids), f"{where} invalid token")
        require(number(at) and all(number(t) for t in times)
                and 0 <= at <= times[0] and times == sorted(times) and times[-1] <= LIMIT_MS,
                f"{where} invalid timestamps")
        if ids != expected[rid]:
            pos = next(i for i, (a, b) in enumerate(zip(ids, expected[rid])) if a != b)
            raise ValueError(f"{where} differs from baseline at token {pos + 1}")
    steady = [r["request_id"] for r in fixture if r.get("steady")]
    trigger = min((records[k]["commit_ms"][3] for k in steady), default=0)
    for r in fixture:
        rid = r["request_id"]
        at = r["arrival_ms"] + (0 if rid in steady else trigger)
        require(math.isclose(records[rid]["scheduled_arrival_ms"], at, abs_tol=1e-6),
                f"{label} {rid} incorrect release time")
    return metrics(records, fixture, expected)


def validate(data, historical=False):
    check_environment(data["environment"])
    if not historical:
        require(current(data), "missing or stale source hashes. Rerun on Colab T4")
    public = json.loads((ROOT / "kit/public-workloads.json").read_text(encoding="utf-8"))
    require(set(data["workloads"]) == set(WORKLOADS), "expected both public workloads")
    for name, variants in data["workloads"].items():
        require(set(variants) == set(VARIANTS), f"{name} requires all three variants")
        for variant in VARIANTS:
            trials = variants[variant]["trials"]
            label = f"{name}/{variant}"
            require(len(trials) == TRIALS, f"{label} requires three trials")
            if variant == "baseline":
                expected = trials[0]["token_ids"]
            scores = [check_trial(t, public[name], expected, f"{label} trial {i}")
                      for i, t in enumerate(trials, 1)]
            summary = data["summary"][name][variant]
            for key, value in summarize(scores).items():
                require(number(summary[key]) and math.isclose(summary[key], value, abs_tol=1e-6),
                        f"{label} inconsistent {key}")


def save(data, path):
    """Use a sibling temporary file so interruption never truncates a prior run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="?", type=Path, default=OUTPUT)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--historical", action="store_true")
    mode.add_argument("--install", action="store_true", help="validate, then replace results/practice.json")
    args = ap.parse_args()
    try:
        data = json.loads(args.path.read_text(encoding="utf-8"))
        validate(data, args.historical)
    except (ValueError, KeyError, TypeError, OSError, IndexError) as error:
        ap.error(str(error))
    print("18 trials consistent with baseline, timestamps and summaries.",
          "Historical audit only. Source checks skipped." if args.historical else "Source hashes match.")
    for name in WORKLOADS:
        s = data["summary"][name]
        points = latency_points(s["baseline"], s["optimized"], name == "pressure")
        print(f"{name} practice latency {points:.2f}/20")
    if args.install:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        save(data, OUTPUT)
        print("Installed", OUTPUT)


if __name__ == "__main__":
    main()
