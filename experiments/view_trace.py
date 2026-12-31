"""Build an offline viewer for all 18 public practice trials."""
import argparse
import json
from pathlib import Path

from practice.common import ROOT
from practice.replay import metrics
from practice.validate import OUTPUT, VARIANTS, current, validate


def view_data(data):
    validate(data, historical=True)
    public = json.loads((ROOT / "kit/public-workloads.json").read_text(encoding="utf-8"))
    view = dict(current=current(data), gpu=data["environment"]["gpu"], workloads={})
    for name, variants in data["workloads"].items():
        fixture = public[name]
        expected = variants["baseline"]["trials"][0]["token_ids"]
        runs = view["workloads"][name] = []
        for index in range(len(variants["baseline"]["trials"])):
            trial = {}
            for variant in VARIANTS:
                raw = variants[variant]["trials"][index]
                fields = ("commit_ms", "token_ids", "scheduled_arrival_ms")
                records = {rid: {key: raw[key][rid] for key in fields} for rid in expected}
                rows = []
                for r in fixture:
                    rid = r["request_id"]
                    rec = records[rid]
                    times = rec["commit_ms"]
                    at = rec["scheduled_arrival_ms"]
                    gap, token = max(((b - a, i) for i, (a, b) in enumerate(zip(times, times[1:]), 1)),
                                     default=(0, 0))
                    rows.append(dict(id=rid, prompt=r["prompt_tokens"], steady=r.get("steady", False),
                                     at=at, times=times, ttft=times[0] - at, gap=gap, token=token))
                trial[variant] = dict(rows=rows, scores=metrics(records, fixture, expected),
                                      peak=raw["peak_allocated_mib"])
            runs.append(trial)
    return view


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path, default=OUTPUT, nargs="?")
    args = ap.parse_args()
    view = view_data(json.loads(args.path.read_text(encoding="utf-8")))
    payload = json.dumps(view, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    path = ROOT / "two-clocks.html"
    path.write_text(template.replace("/* DATA */", payload), encoding="utf-8")
    print("Current source" if view["current"] else "Historical run", path)


if __name__ == "__main__":
    main()
