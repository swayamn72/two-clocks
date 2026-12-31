"""Compare admission policies with paired, deterministic scheduling simulations.

Use --split development while exploring. Evaluate the chosen policy once with
--split holdout. No model, cache, token correctness or judge IPC is simulated.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.simulate import run
from experiments.workloads import DEVELOPMENT, HOLDOUT, shape
from practice.common import engine_sha256
from practice.replay import LIMIT_MS, p95
from twoclocks.scheduler import ReferencePolicy, TwoClockPolicy

# Each tuple is (full prefill, decode, short final prefill) in simulated ms.
# The last two cases stress the relative costs. They are not device measurements.
COSTS = {
    "nominal": ((40, 35, 40), (28, 21, 28)),
    "slow_tails": ((40, 35, 40), (28, 21, 43)),
    "slow_decode": ((40, 35, 40), (28, 26, 32)),
}
SEEDS = {"development": 213542, "holdout": 871201}


def compare(trace, pressure, costs):
    def simulate(policy, cost):
        return run(policy, trace, pressure, *cost[:2], tail_ms=cost[2], details=True)

    baseline = simulate(ReferencePolicy(), costs[0])
    old = simulate(TwoClockPolicy(prefer_short=False), costs[1])
    new = simulate(TwoClockPolicy(), costs[1])

    def eligible(d):
        return (d["end_ms"] <= LIMIT_MS and d["makespan_ms"] <= 1.25 * baseline["makespan_ms"]
                and (not pressure or d["p95_ttft_ms"] <= 1.25 * baseline["p95_ttft_ms"]))

    def ratio(key):
        return new[key] / old[key] if old[key] else 1.0

    return dict(changed=new["bypasses"] > 0, ttft=ratio("p95_ttft_ms"),
                gap=ratio("p95_worst_gap_ms") if pressure else None,
                all_gap=ratio("max_gap_ms"), makespan=ratio("makespan_ms"),
                reference_timeout=baseline["end_ms"] > LIMIT_MS,
                old_fails=not eligible(old), new_fails=not eligible(new),
                added_failure=eligible(old) and not eligible(new))


def summarize(rows):
    def avg(key):
        return round(mean(r[key] for r in rows), 6)

    return dict(cases=len(rows), changed=sum(r["changed"] for r in rows),
                ttft_ratio=avg("ttft"), p95_ttft_ratio=round(p95([r["ttft"] for r in rows]), 6),
                ttft_over_10pct_worse=sum(r["ttft"] > 1.10 for r in rows),
                steady_gap_ratio=avg("gap") if rows[0]["gap"] is not None else None,
                all_gap_ratio=avg("all_gap"), makespan_ratio=avg("makespan"),
                reference_timeouts=sum(r["reference_timeout"] for r in rows),
                fifo_failures=sum(r["old_fails"] for r in rows),
                candidate_failures=sum(r["new_fails"] for r in rows),
                added_failures=sum(r["added_failure"] for r in rows))


def evaluate(split, count, seed):
    profiles = HOLDOUT if split == "holdout" else DEVELOPMENT
    result = dict(method="paired simulation, candidate / FIFO, lower is better",
                  engine_sha256=engine_sha256(), split=split, seed=seed,
                  traces_per_profile=count, costs_ms=COSTS, families={})
    for family, pressure in (("burst", False), ("pressure", True)):
        rows, by_profile = [], {}
        by_cost = {key: [] for key in COSTS}
        for profile in profiles:
            group = []
            for i in range(count):
                trace = shape(f"{seed}/{split}/{family}/{profile}/{i}", profile, pressure)
                for label, costs in COSTS.items():
                    row = compare(trace, pressure, costs)
                    group.append(row)
                    by_cost[label].append(row)
            by_profile[profile] = summarize(group)
            rows.extend(group)
        overall = summarize(rows)
        result["families"][family] = dict(overall=overall, profiles=by_profile,
                                           cost_models={k: summarize(v) for k, v in by_cost.items()})
        print(family, overall, flush=True)
    stats = [v["overall"] for v in result["families"].values()]
    result["passed"] = all(s["ttft_ratio"] < 1 and not s["added_failures"]
                            and not s["reference_timeouts"] and s["all_gap_ratio"] <= 1.05
                            and (s["steady_gap_ratio"] is None or s["steady_gap_ratio"] <= 1.01)
                            for s in stats)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SEEDS, default="development")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    seed = SEEDS[args.split] if args.seed is None else args.seed
    data = evaluate(args.split, args.count, seed)
    if args.out:
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Simulation acceptance checks:", "PASS" if data["passed"] else "FAIL")
    raise SystemExit(not data["passed"])


if __name__ == "__main__":
    main()
