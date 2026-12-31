"""Write the README results table and docs/timeline.svg from results/practice.json.
Run after every practice run: python -m experiments.readme_results
"""
import json

from practice.common import ROOT
from practice.validate import current, validate

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
VARIANTS = ["baseline", "ablation", "optimized"]
INK, MUTED, GRID, WAIT, TOKEN = "#191919", "#666666", "#e6e6e6", "#c4c4c4", "#257de0"


def table(data):
    s = data["summary"]
    rows = [("Burst p95 time to first token", "burst", "p95_ttft_ms"),
            ("Burst makespan", "burst", "makespan_ms"),
            ("Pressure p95 worst token gap", "pressure", "p95_worst_gap_ms"),
            ("Pressure p95 time to first token", "pressure", "p95_ttft_ms"),
            ("Pressure makespan", "pressure", "makespan_ms")]
    out = ["| Metric | Baseline | Ablation | Optimized | Speedup |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for label, w, key in rows:
        v = [s[w][name][key] for name in VARIANTS]
        out.append(f"| {label} | " + " | ".join(f"{x:,.0f} ms" for x in v) + f" | {v[0] / v[2]:.2f}x |")
    for w in ("burst", "pressure"):
        peaks = [max(t["peak_allocated_mib"] for t in data["workloads"][w][v]["trials"])
                 for v in VARIANTS]
        out.append(f"| {w.capitalize()} peak allocated memory | "
                   + " | ".join(f"{v:,.1f} MiB" for v in peaks) + " | |")
        out.append(f"| {w.capitalize()} exact requests | "
                   + " | ".join(f"{s[w][name]['exact']:.0%}" for name in VARIANTS) + " | |")
    return "\n".join(out)


def timeline(data):
    """Pressure trace, first trial: one row per request, one tick per token."""
    runs = {v: data["workloads"]["pressure"][v]["trials"][0] for v in ("baseline", "optimized")}
    end = max(c[-1] for t in runs.values() for c in t["commit_ms"].values())
    seconds = int(end // 1000) + 1
    left, width, row, top = 64, 860, 15, 76
    x = lambda ms: left + ms / (seconds * 1000) * width
    out, y = [], top
    text = lambda px, py, s, size=12, color=MUTED, extra="": (
        f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" fill="{color}" {extra}>{s}</text>')
    out.append(text(16, 26, "Streaming Pressure  /  Token arrival times, trial 1", 16, INK, 'font-weight="600"'))
    out.append(f'<rect x="16" y="41" width="22" height="3" fill="{WAIT}"/>' + text(44, 47, "waiting for the first token"))
    out.append(f'<rect x="212" y="37" width="2" height="11" fill="{TOKEN}"/>' + text(220, 47, "one token"))
    for name, trial in runs.items():
        ids = list(trial["commit_ms"])
        out.append(text(16, y + 4, name.capitalize(), 13, INK, 'font-weight="600"'))
        y0 = y + 14
        y1 = y0 + row * len(ids)
        for s in range(0, seconds + 1, 2):
            out.append(f'<line x1="{x(s * 1000):.1f}" x2="{x(s * 1000):.1f}" y1="{y0}" y2="{y1}" stroke="{GRID}"/>')
        for i, rid in enumerate(ids):
            mid = y0 + row * (i + .5)
            at, commits = trial["scheduled_arrival_ms"][rid], trial["commit_ms"][rid]
            out.append(text(left - 8, mid + 4, rid, 11, MUTED, 'text-anchor="end"'))
            out.append(f'<rect x="{x(at):.1f}" y="{mid - 1.5:.1f}" width="{x(commits[0]) - x(at):.1f}" height="3" fill="{WAIT}"/>')
            path = "".join(f"M{x(c):.1f} {mid - 5:.1f}v10" for c in commits)
            out.append(f'<path d="{path}" stroke="{TOKEN}" stroke-width="1.5"/>')
        y = y1 + 30
    axis = y - 14
    for s in range(0, seconds + 1, 2):
        out.append(text(x(s * 1000), axis, f"{s} s", 11, MUTED, 'text-anchor="middle"'))
    out.append(text(16, axis + 22, "s0-s3 start at zero. The first fourth-token commit triggers the release schedule for p0-p7."))
    w, h = left + width + 26, axis + 36
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="Token arrival timeline, baseline against optimized" font-family="system-ui, sans-serif">'
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>' + "\n".join(out) + "</svg>\n")


def main():
    data = json.loads((ROOT / "results/practice.json").read_text(encoding="utf-8"))
    validate(data, historical=True)
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "timeline.svg").write_text(timeline(data), encoding="utf-8")
    stale = not current(data)
    note = ("\n> **Historical run.** These measurements predate the current engine or benchmark. "
            "Rerun on a Colab T4 before attributing them to this revision.\n") if stale else ""
    body = (f"{BEGIN}\nPublic practice traces on a {data['environment']['gpu']}, from "
            f"[results/practice.json](results/practice.json).\n{note}\n"
            "Times are medians of three trials. Memory is the highest peak, and exactness is the "
            "lowest request match rate. Speedup compares baseline with optimized.\n\n"
            f"{table(data)}\n\n"
            f"![Token arrival timeline, baseline against optimized](docs/timeline.svg)\n{END}")
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN)
    path.write_text(head + body + rest.split(END)[1], encoding="utf-8")
    print("README updated;", "results are STALE for this engine" if stale else "results match this engine")


if __name__ == "__main__":
    main()
