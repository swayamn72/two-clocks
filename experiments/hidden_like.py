"""Exercise the actual adapter on synthetic requests, without any public prompts.

python -m experiments.hidden_like --traces 3 --seed 769351 --out results/local-synthetic.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers

from experiments.workloads import HOLDOUT, requests, shape
from practice.common import REVISION, benchmark_sha256, engine_sha256, load_context
from practice.reference import BaselineEngine, oracle
from practice.replay import WARMUP, latency_points, metrics, replay
from practice.validate import OUTPUT, save
from submission import make_engine
from twoclocks.engine import TwoClocksEngine
from twoclocks.scheduler import TwoClockPolicy


def fixture_for(seed, family, index):
    profile = HOLDOUT[index % len(HOLDOUT)]
    key = f"{seed}/gpu/{family}/{index}"
    rows = shape(key, profile, family == "pressure")
    return profile, requests(rows, key + "/tokens", reuse=index % 2 == 1)


def compare(ctx, trace, pressure, reverse):
    expected = {r["request_id"]: oracle(ctx, r) for r in trace}
    engines = dict(baseline=lambda: BaselineEngine(ctx),
                   fifo=lambda: TwoClocksEngine(ctx, policy=TwoClockPolicy(prefer_short=False)),
                   optimized=lambda: make_engine(ctx, "optimized"))
    order = ["baseline"] + (["optimized", "fifo"] if reverse else ["fifo", "optimized"])
    scores = {}
    for name in order:
        factory = engines[name]
        replay(factory(), WARMUP)
        engine = factory()
        torch.cuda.synchronize()
        records = replay(engine, trace, pressure)
        score = metrics(records, trace, expected)
        if score["exact"] != 1:
            rid = next(k for k, rec in records.items() if rec["token_ids"] != expected[k])
            raise RuntimeError(f"{name} differs from isolated oracle on {rid}")
        if name != "baseline":
            score["latency_points"] = latency_points(scores["baseline"], score, pressure)
        score["forward"] = type(engine.forward).__name__
        score["counters"] = getattr(engine, "counters", None)
        scores[name] = score
        del engine
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=int, default=3, help="number per family")
    ap.add_argument("--seed", type=int, default=769351)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.traces < 1:
        ap.error("provide at least one trace per family")
    if a.out and a.out.resolve() == OUTPUT.resolve():
        ap.error("synthetic runs must be saved separately from public evidence")
    ctx = load_context()
    result = dict(seed=a.seed, trials_per_variant=1, engine_sha256=engine_sha256(),
                  benchmark_sha256=benchmark_sha256(),
                  environment=dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                                   transformers=transformers.__version__, target_revision=REVISION),
                  cases=[])
    for family in ("burst", "pressure"):
        pressure = family == "pressure"
        key = "p95_worst_gap_ms" if pressure else "p95_ttft_ms"
        for i in range(a.traces):
            profile, trace = fixture_for(a.seed, family, i)
            print(f"{family} {i} {profile} n={len(trace)}", flush=True)
            scores = compare(ctx, trace, pressure, reverse=len(result["cases"]) % 2 == 1)
            digest = hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()
            result["cases"].append(dict(family=family, index=i, profile=profile, requests=len(trace),
                                        tokens=sum(r["output_tokens"] for r in trace),
                                        trace_sha256=digest, scores=scores))
            if a.out:
                save(result, a.out)
            print("  exact", {k: round(v[key], 1) for k, v in scores.items()},
                  "bypasses", scores["optimized"]["counters"]["admission_bypasses"], flush=True)
    print("All synthetic outputs matched the oracle. One trial per variant.", flush=True)


if __name__ == "__main__":
    main()
