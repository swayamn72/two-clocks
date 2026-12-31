"""Five-minute walkthrough drill. The default uses saved practice timestamps.

Use --live with a ready Colab T4 to run the two mini-traces first.
Use --show to inspect all the checkpoints without interactive pauses.
"""
import argparse
import json
import subprocess
import sys
import time

from experiments.view_trace import view_data
from practice.validate import OUTPUT

SECONDS = 300


def prompts(view, trial):
    """Generate checkpoints from a specific trial, with no hard-coded request IDs."""
    burst = view["workloads"]["burst"][trial]["optimized"]
    variants = view["workloads"]["pressure"][trial]
    pressure = variants["optimized"]
    first = max(burst["rows"], key=lambda r: r["ttft"])
    steady = max((r for r in pressure["rows"] if r["steady"]), key=lambda r: r["gap"])
    delayed = max((r for r in pressure["rows"] if not r["steady"]), key=lambda r: r["gap"])
    i, ts = steady["token"], steady["times"]
    counter = pressure["counters"].get("overdue_decodes")
    details = (f"Recorded overdue decodes: {counter}." if counter is not None
               else "This trial has no overdue-decode counter.")
    ablation = variants["ablation"]["scores"]["p95_worst_gap_ms"]
    return [
        ("Which Burst request sets p95? Show the release and first commit.",
         f"{first['id']} at {first['at']:.2f} ms, first commit {first['times'][0]:.2f} ms. "
         f"Wait {first['ttft']:.2f} ms. Check practice/replay.py metrics and p95."),
        ("Find the Pressure stream and token pair that set p95. Which clock records them?",
         f"{steady['id']} tokens {i} and {i+1}, host commits {ts[i-1]:.2f} and {ts[i]:.2f} ms. "
         f"Gap {steady['gap']:.2f} ms. Inspect TwoClocksEngine._commit and replay.emit."),
        ("Point to the code that decides between another prompt and a waiting decoder. "
         "Which measurement would you compare with the ablation?",
         f"twoclocks/scheduler.py, TwoClockPolicy._next and _background. {details} "
         f"Same trial number, ablation steady p95 {ablation:.2f} ms."),
        ("Which delayed request saw the longest pause? Does this enter the steady metric? "
         "Show one trade-off in the viewer.",
         f"{delayed['id']} waited {delayed['gap']:.2f} ms between tokens "
         f"{delayed['token']} and {delayed['token'] + 1}. Only steady streams enter the gap metric. "
         "Compare that request across variants in the detail table."),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trial", type=int, choices=[1, 2, 3], default=1)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--show", action="store_true")
    args = ap.parse_args()
    view = view_data(json.loads(OUTPUT.read_text(encoding="utf-8")))
    if not view["current"]:
        ap.error("saved evidence is historical, refresh the public measurements before rehearsing")
    if not args.show:
        print("Five minutes. Answer aloud and point to code before revealing each checkpoint.")
    start = time.monotonic()
    if args.live:
        subprocess.run([sys.executable, "-m", "experiments.live_check"], check=True)
    print(f"Saved public practice | optimized | trial {args.trial} | open two-clocks.html")
    for n, (question, answer) in enumerate(prompts(view, args.trial - 1), 1):
        print(f"\n{n}. {question}")
        if not args.show:
            left = max(0, SECONDS - int(time.monotonic() - start))
            input(f"{left // 60}:{left % 60:02d} left. Press Enter to check. ")
        print(answer)
    if not args.show:
        elapsed = time.monotonic() - start
        print(f"Elapsed {elapsed:.1f} seconds of {SECONDS}.",
              "Within time." if elapsed <= SECONDS else "Try again with a shorter walkthrough.")


if __name__ == "__main__":
    main()
