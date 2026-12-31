"""Paired checks of the new scheduler against the published 2f40445 policy.

The two policies share the same forward, prefix cache, queue and commit path.
Simulation is for screening. Only --gpu runs model inference.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

from experiments.generalize import COSTS
from experiments.simulate import run
from experiments.workloads import requests
from practice.common import engine_sha256, benchmark_sha256
from practice.replay import LIMIT_MS, latency_points, metrics, replay, summarize, WARMUP
from practice.validate import check_environment, check_trial, require, save, OUTPUT
from twoclocks.scheduler import ReferencePolicy, TwoClockPolicy

PROFILES = ("light", "crowded", "mixed")
FAMILIES = ("burst", "pressure")
VARIANTS = ("baseline", "previous", "optimized")
SIM_SEED, GPU_SEED = 740094923, 356608219


def previous():
    return TwoClockPolicy(patience=48, carry=False)


def sample(key, family, profile):
    """Small groups, queued jobs, or irregular arrivals with a long tail."""
    rng = random.Random(key)
    initial = 4 if family == "pressure" else 0
    sizes = {"light": (5, 6) if initial else (2, 4),
             "crowded": (11, 16), "mixed": (6, 12)}
    n = rng.randint(*sizes[profile])
    jobs = []
    for i in range(n):
        steady = i < initial
        if profile == "light":
            at, length, out = 0, rng.randint(1, 768), rng.randint(1, 16)
        elif profile == "crowded":
            at, length, out = rng.randrange(201), rng.randint(129, 768), rng.randint(4, 32)
        else:
            at = int(5000 * rng.random() ** 3)
            length = rng.choice([1, 127, 128, 129, 768, rng.randint(1, 768)])
            out = rng.choice([1, 2, 64, rng.randint(3, 32)])
        if steady:
            out = rng.randint(12, 32 if profile == "light" else 64)
        jobs.append(dict(steady=steady, p=length, out=out, at=0 if i <= initial else at))
    rng.shuffle(jobs)
    return jobs


def fixture(seed, family, profile):
    key = f"{seed}/gpu/{family}/{profile}"
    return requests(sample(key, family, profile), key + "/ids", reuse=profile == "mixed")


def simulate(seed, count):
    groups = {}
    for family in FAMILIES:
        pressure = family == "pressure"
        for profile in PROFILES:
            rows = []
            for i in range(count):
                jobs = sample(f"{seed}/cpu/{family}/{profile}/{i}", family, profile)
                for ref, fast in COSTS.values():
                    def measure(policy, cost):
                        score = run(policy, jobs, pressure, *cost[:2], tail_ms=cost[2], details=True)
                        return dict(score, exact=1.0)  # timing guards only, no model in simulation

                    base = measure(ReferencePolicy(), ref)
                    a, b = measure(previous(), fast), measure(TwoClockPolicy(), fast)

                    def eligible(s):
                        return s["end_ms"] <= LIMIT_MS and latency_points(base, s, pressure) > 0

                    rows.append(dict(ttft=b["p95_ttft_ms"] / a["p95_ttft_ms"],
                                     gap=b["max_gap_ms"] / a["max_gap_ms"] if a["max_gap_ms"] else 1,
                                     steady=b["p95_worst_gap_ms"] / a["p95_worst_gap_ms"] if pressure else 1,
                                     added_failure=eligible(a) and not eligible(b),
                                     failures=not eligible(b), reference_timeout=base["end_ms"] > LIMIT_MS))
            group = dict(cases=len(rows), mean_ttft_ratio=mean(r["ttft"] for r in rows),
                         mean_max_gap_ratio=mean(r["gap"] for r in rows),
                         mean_steady_ratio=mean(r["steady"] for r in rows) if pressure else None,
                         ttft_over_10pct_worse=sum(r["ttft"] > 1.1 for r in rows),
                         max_gap_over_10pct_worse=sum(r["gap"] > 1.1 for r in rows),
                         added_failures=sum(r["added_failure"] for r in rows),
                         failures=sum(r["failures"] for r in rows),
                         reference_timeouts=sum(r["reference_timeout"] for r in rows))
            groups[family + "/" + profile] = group
            print(family, profile, group, flush=True)
    passed = (all(not g["added_failures"] and not g["reference_timeouts"] and
                  (g["mean_steady_ratio"] or 1) <= 1.02 for g in groups.values())
              and groups["burst/light"]["mean_ttft_ratio"] <= 1
              and all(groups[f + "/crowded"]["mean_max_gap_ratio"] <= .90 for f in FAMILIES)
              and all(mean(groups[f + "/" + p]["mean_ttft_ratio"] for p in PROFILES) <= 1.03
                      for f in FAMILIES))
    return dict(method="simulation only, adaptive / previous, lower is better", seed=seed,
                count_per_profile=count, costs=COSTS, engine_sha256=engine_sha256(),
                groups=groups, passed=passed)


def fingerprint(trace):
    return hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()


def summary(trials, trace, label):
    expected = trials["baseline"][0]["token_ids"]
    scores = {}
    for v in VARIANTS:
        require(len(trials[v]) == 3, "need three trials per variant")
        group = []
        for trial in trials[v]:
            row = check_trial(trial, trace, expected, label + "/" + v)
            row["max_gap_ms"] = max((b - a for times in trial["commit_ms"].values()
                                     for a, b in zip(times, times[1:])), default=0)
            group.append(row)
        scores[v] = summarize(group)
    for v in VARIANTS[1:]:
        scores[v]["latency_points"] = latency_points(scores["baseline"], scores[v],
                                                      any(r["steady"] for r in trace))
    return scores


def verify(data):
    check_environment(data["environment"])
    require(data["engine_sha256"] == engine_sha256() and data["benchmark_sha256"] == benchmark_sha256(),
            "stale engine or benchmark")
    cases = [(f, p) for f in FAMILIES for p in PROFILES]
    require(len(data["cases"]) == len(cases), "incomplete study")
    for (f, p), case in zip(cases, data["cases"]):
        trace = fixture(data["seed"], f, p)
        require((f, p) == (case["family"], case["profile"]) and
                fingerprint(trace) == case["trace_sha256"], "unexpected test case")
        require(case["summary"] == summary(case["trials"], trace, f + "/" + p), "summary mismatch")


def gpu(seed, out):
    import torch
    import transformers
    from practice.common import REVISION, load_context
    from practice.reference import BaselineEngine, oracle
    from submission import make_engine
    from twoclocks.engine import TwoClocksEngine

    env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               transformers=transformers.__version__, target_revision=REVISION)
    check_environment(env)
    ctx = load_context()
    factories = dict(baseline=lambda: BaselineEngine(ctx),
                     previous=lambda: TwoClocksEngine(ctx, policy=previous()),
                     optimized=lambda: make_engine(ctx, "optimized"))
    data = dict(environment=env, seed=seed, engine_sha256=engine_sha256(),
                benchmark_sha256=benchmark_sha256(), cases=[])
    for f in FAMILIES:
        for p in PROFILES:
            trace = fixture(seed, f, p)
            print("Timing", f, p, len(trace), "requests", flush=True)
            expected = {r["request_id"]: oracle(ctx, r) for r in trace}
            trials = {v: [] for v in VARIANTS}
            for factory in factories.values():
                replay(factory(), WARMUP)
            # Rotate order so each variant runs first, second and last once.
            for i in range(3):
                for v in VARIANTS[i:] + VARIANTS[:i]:
                    engine = factories[v]()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    records = replay(engine, trace, f == "pressure")
                    peak = torch.cuda.max_memory_allocated() / 2**20
                    require(metrics(records, trace, expected)["exact"] == 1, f"{f}/{p}/{v} mismatch")
                    trial = {k: {rid: r[k] for rid, r in records.items()}
                             for k in ("scheduled_arrival_ms", "commit_ms", "token_ids")}
                    trial.update(peak_allocated_mib=peak, counters=getattr(engine, "counters", None),
                                 forward=type(engine.forward).__name__)
                    trials[v].append(trial)
                    del engine
            scores = summary(trials, trace, f + "/" + p)
            data["cases"].append(dict(family=f, profile=p, trace_sha256=fingerprint(trace),
                                      trials=trials, summary=scores))
            print("Exact", f, p, scores, flush=True)
            save(data, out)
    verify(data)
    print("Verified six synthetic cases, 54 timed trials", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--gpu", action="store_true")
    mode.add_argument("--verify", type=Path)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text(encoding="utf-8")))
        print("Verified six synthetic cases, 54 timed trials")
        return
    if args.out and args.out.resolve() == OUTPUT.resolve():
        ap.error("keep synthetic evidence separate from public practice")
    if args.gpu:
        if not args.out:
            ap.error("--gpu needs --out")
        gpu(GPU_SEED if args.seed is None else args.seed, args.out)
    else:
        if args.count < 1:
            ap.error("provide at least one trace per group")
        data = simulate(SIM_SEED if args.seed is None else args.seed, args.count)
        if args.out:
            save(data, args.out)
        print("Simulation checks", "PASS" if data["passed"] else "FAIL")
        raise SystemExit(not data["passed"])


if __name__ == "__main__":
    main()
