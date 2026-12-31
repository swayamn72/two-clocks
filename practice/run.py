"""Public practice experiment. Writes results/practice.json.

python -m practice.run                       full experiment (Colab T4)
python -m practice.run --trials 1 --out x.json   quick check
"""
import argparse
import json
from pathlib import Path

import torch
import transformers

from practice.common import REVISION, ROOT, benchmark_sha256, engine_sha256, load_context, load_inputs
from practice.reference import BaselineEngine, oracle
from practice.replay import WARMUP, metrics, replay, summarize
from practice.validate import OUTPUT, TRIALS, VARIANTS, WORKLOADS, check_environment, save, validate
from submission import make_engine


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    ap.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    ap.add_argument("--out", type=Path, default=OUTPUT)
    ap.add_argument("--official", action="store_true", help="enforce full T4 checks for a custom path")
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("trials must be positive")
    full = args.official or args.out.resolve() == OUTPUT.resolve()
    if full and (args.trials != TRIALS or tuple(args.variants) != VARIANTS
                 or tuple(args.workloads) != WORKLOADS):
        ap.error("use --out results/local-test.json for a partial run")
    if not torch.cuda.is_available():
        ap.error("CUDA is required for GPU experiments")
    env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               transformers=transformers.__version__, target_revision=REVISION)
    if full:
        try:
            check_environment(env)
        except ValueError as exc:
            ap.error(f"{exc}. Use --out results/local-test.json for diagnostics.")
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (7, 5):
            ap.error("select one Colab T4")
    result = dict(environment=env, engine_sha256=engine_sha256(),
                  benchmark_sha256=benchmark_sha256(), workloads={}, summary={})
    print("Environment", env, "Engine", result["engine_sha256"], flush=True)
    data, ctx = load_inputs(refresh=full), load_context()
    if full:
        canary = json.loads((ROOT / "kit/public-oracle.json").read_text(encoding="utf-8"))
        if oracle(ctx, canary["request"]) != canary["expected_token_ids"]:
            raise RuntimeError("official model canary failed")
    factory = lambda v: BaselineEngine(ctx) if v == "baseline" else make_engine(ctx, v)
    expected = {w: {r["request_id"]: oracle(ctx, r) for r in data[w]} for w in args.workloads}
    for w in args.workloads:
        result["workloads"][w], result["summary"][w] = {}, {}
    # One variant at a time, baseline first, so that its peak memory does not
    # include the buffers that the optimized engine keeps for the process.
    for variant in args.variants:
        for name in args.workloads:
            fixture = data[name]
            replay(factory(variant), WARMUP)
            trials, scores = [], []
            for _ in range(args.trials):
                engine = factory(variant)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                records = replay(engine, fixture, name == "pressure")
                peak = torch.cuda.max_memory_allocated() / 2**20
                scores.append(metrics(records, fixture, expected[name]))
                if full and scores[-1]["exact"] != 1:
                    rid = next(k for k, r in records.items() if r["token_ids"] != expected[name][k])
                    ids = records[rid]["token_ids"]
                    pos = next(i for i, t in enumerate(ids) if t != expected[name][rid][i])
                    raise RuntimeError(f"{name}/{variant} {rid} differs from oracle at token {pos + 1}")
                trials.append(dict(
                    peak_allocated_mib=peak,
                    forward=type(engine.forward).__name__,
                    token_ids={k: r["token_ids"] for k, r in records.items()},
                    scheduled_arrival_ms={k: r["scheduled_arrival_ms"] for k, r in records.items()},
                    commit_ms={k: r["commit_ms"] for k, r in records.items()},
                    counters=getattr(engine, "counters", None)))
                shown = " ".join(f"{k}={v:.3f}" if k == "exact" else f"{k}={v:.0f}"
                                 for k, v in scores[-1].items())
                print(f"{name:8} {variant:9} {shown} peak_mib={peak:.0f} "
                      f"forward={trials[-1]['forward']}", flush=True)
                del engine
            result["workloads"][name][variant] = dict(trials=trials)
            result["summary"][name][variant] = summarize(scores)
    if full:
        validate(result)
    save(result, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
