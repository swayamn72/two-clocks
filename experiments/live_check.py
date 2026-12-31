"""Live check: a mini-trace per family, with exactness, timestamps and decisions.

Burst: the four shortest public burst requests. Pressure: the four steady
streams, then the first two long prompts.
Run: python -m experiments.live_check
"""
import argparse
import time

from practice.common import load_context, load_inputs
from practice.reference import oracle
from practice.replay import WARMUP, metrics, replay
from submission import make_engine


def mini_traces(data):
    burst = sorted(data["burst"], key=lambda r: len(r["prompt_ids"]))[:4]
    steady = [r for r in data["pressure"] if r.get("steady")]
    late = [r for r in data["pressure"] if not r.get("steady")][:2]
    return dict(burst=burst, pressure=steady + late)


def show_schedule(engine, limit):
    """Launch order as runs of one kind: D decode, P prefill chunk, R reused chunk."""
    runs = []
    for clock, kind, rid in engine.trace:
        kind = kind[0].upper()
        if not runs or runs[-1][1] != kind:
            runs.append((clock, kind, []))
        runs[-1][2].append(rid)
    for clock, kind, ids in runs[:limit]:
        more = f" (+{len(ids) - 8} more)" if len(ids) > 8 else ""
        print(f"    forward {clock:4} {kind} {' '.join(ids[:8])}{more}")
    if len(runs) > limit:
        print(f"    ... {len(runs) - limit} more runs (--schedule N shows more)")


def show_gap(engine, trace, records):
    """Relate one observed gap to launch order. Copies may overlap with launches."""
    steady = [r for r in trace if r.get("steady")]
    gaps = []
    for r in steady or trace:
        rid = r["request_id"]
        times = records[rid]["commit_ms"]
        for i, (a, b) in enumerate(zip(times, times[1:])):
            gaps.append((b - a, rid, i, a, b))
    if not gaps:
        return
    gap, rid, index, start, end = max(gaps)
    events = engine.trace
    # Token one is the last prefill/reuse before the first decode.
    first = max(t for t, kind, key in events if key == rid and kind != "decode")
    tokens = [first] + [t for t, kind, key in events if key == rid and kind == "decode"]
    lo, hi = tokens[index:index + 2]
    scope = "steady streams" if steady else "all streams"
    print(f"  Largest pause among {scope}: {rid} tokens {index + 1} -> {index + 2}, "
          f"{start:.2f} -> {end:.2f} ms ({gap:.2f} ms)")
    print(f"  Launches {lo} through {hi} (host commits can lag launches):")
    for t, kind, key in events:
        if lo <= t <= hi:
            print(f"    {t:4} {kind:7} {key}")


def check(ctx, name, trace, variant="optimized", schedule=12):
    expected = {r["request_id"]: oracle(ctx, r) for r in trace}
    engine = make_engine(ctx, variant)
    records = replay(engine, trace, name == "pressure")
    result = metrics(records, trace, expected)
    print(f"\n== {name} ({variant}): {'EXACT' if result['exact'] == 1 else 'MISMATCH'} "
          + " ".join(f"{k}={v:.3f}" if k == "exact" else f"{k}={v:.0f}" for k, v in result.items()))
    for r in trace:
        rid, rec = r["request_id"], records[r["request_id"]]
        at, commits = rec["scheduled_arrival_ms"], rec["commit_ms"]
        gap = max((b - a for a, b in zip(commits, commits[1:])), default=0)
        print(f"  {rid:4} prompt={len(r['prompt_ids']):3} {'ok ' if rec['token_ids'] == expected[rid] else 'BAD'} "
              f"arrival={at:.0f} first={commits[0]:.0f} ttft={commits[0] - at:.0f} "
              f"worst_gap={gap:.0f} last={commits[-1]:.0f} ms")
        print("       commits:", " ".join(f"{t:.0f}" for t in commits))
    print("  counters:", engine.counters)
    print("  forward:", type(engine.forward).__name__)
    show_gap(engine, trace, records)
    print("  schedule: D decode, P prefill chunk, R reused chunk")
    show_schedule(engine, schedule)
    return result["exact"] == 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=["optimized", "ablation"], default="optimized")
    ap.add_argument("--schedule", type=int, default=12, help="runs of launches to print")
    a = ap.parse_args()
    start = time.perf_counter()
    data, ctx = load_inputs(), load_context()
    replay(make_engine(ctx, a.variant), WARMUP)
    exact = [check(ctx, name, trace, a.variant, a.schedule)
             for name, trace in mini_traces(data).items()]
    print(f"\n{'ALL EXACT' if all(exact) else 'MISMATCH FOUND'} ({time.perf_counter() - start:.0f} s with loading)")
    raise SystemExit(not all(exact))


if __name__ == "__main__":
    main()
