"""Stress the fixed stream protection budget, including out-of-spec cohorts.

This is a post-selection sensitivity analysis, not a policy search. Only four
initial steady streams are in the official Pressure envelope. The scheduler
sees no steady flag. All jobs use the same length and output distributions.
"""
import argparse
import json
import random
from pathlib import Path
from statistics import mean

from experiments.generalize import COSTS
from experiments.simulate import run
from practice.common import engine_sha256
from practice.replay import p95
from twoclocks.scheduler import ReferencePolicy, TwoClockPolicy


def trace(seed, initial):
    rng = random.Random(seed)
    n = rng.randint(9, 24)
    jobs = []
    for i in range(n):
        offset = rng.randint(0, 5000)
        jobs.append(dict(steady=i < initial, at=0 if i <= initial else offset,
                         p=rng.randint(1, 768), out=rng.randint(12, 64)))
    rng.shuffle(jobs)
    return jobs


def study(seed, count):
    ref_cost, fast_cost = COSTS["nominal"]
    output = dict(engine_sha256=engine_sha256(), seed=seed, samples_per_cohort=count,
                  method="fixed-cost simulation, ratios versus reference, lower is better",
                  profiles=[])
    for initial in (2, 3, 4, 5, 6):
        by_budget = {n: [] for n in (3, 4, 5)}
        for i in range(count):
            jobs = trace(f"{seed}/sensitivity/{i}", initial)
            base = run(ReferencePolicy(), jobs, True, *ref_cost[:2])
            for protected, observations in by_budget.items():
                policy = TwoClockPolicy(protected=protected)
                ttft, gap, total = run(policy, jobs, True, *fast_cost[:2])
                observations.append((ttft / base[0], gap / base[1], total / base[2]))
        for protected, observations in by_budget.items():
            ttft, gap, total = zip(*observations)
            output["profiles"].append(dict(
                initial=initial, protected=protected, official_cohort_size=initial == 4,
                mean_ttft_ratio=round(mean(ttft), 6), mean_gap_ratio=round(mean(gap), 6),
                p95_gap_ratio=round(p95(gap), 6), mean_makespan_ratio=round(mean(total), 6),
                gap_worse_than_reference=sum(r > 1 for r in gap)))
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=409324)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.count < 1:
        ap.error("provide at least one sample")
    data = study(args.seed, args.count)
    for row in data["profiles"]:
        print(row)
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
