"""Infer the launch order behind results/practice.json. CPU only, under a minute.

practice.json stores commit times, not launches. This drives the repo's own
TwoClocksEngine, admission queue, prefix cache and policies with a stub model on
a virtual clock (one fixed cost per chunk, one per decode). A launch order is
accepted only when its commit order equals the recorded T4 commit order exactly.
This is a reconstruction, not a GPU trace.

Run from the repository root:  python -m experiments.launch_order_check
The first run on a fresh clone downloads the pinned tokenizer to build
public-inputs.json. Exits 1 if any trial has no match or more than one order.
"""
import json
import types
from collections import Counter

import torch

import twoclocks.engine as engine_module
from practice.common import ROOT, load_inputs
from twoclocks.scheduler import ReferencePolicy, TwoClockPolicy

CHUNK_MS = [x / 2 for x in range(44, 80, 2)]     # 22 to 39 ms
DECODE_MS = [x / 2 for x in range(30, 60, 2)]    # 15 to 29 ms


class Gpu:
    """Runs launches one after another. `now` is host time."""
    def __init__(self, chunk, decode):
        self.chunk, self.token, self.now, self.done = chunk, decode, 0.0, 0.0

    def launch(self, cost):
        self.done = max(self.now, self.done) + cost

    def new_cache(self, length):
        return torch.zeros(1, 1, 1, 1, length, 1)

    def decode(self, token, kv, position):
        self.launch(self.token)
        return torch.zeros(1, 1, dtype=torch.long)

    def prefill(self, ids, kv, start, final):
        self.launch(self.chunk)
        return torch.zeros(1, 1, dtype=torch.long) if final else None


class Event:
    def __init__(self, gpu):
        self.gpu, self.at = gpu, gpu.done

    def query(self):
        return self.gpu.now >= self.at

    def synchronize(self):
        self.gpu.now = max(self.gpu.now, self.at)


def replay(fixture, name, variant, chunk, decode):
    gpu = Gpu(chunk, decode)
    engine_module.forward_for = lambda model, graphs=True: gpu
    context = types.SimpleNamespace(target=None, device="cpu", eos_id=0, max_active=8)
    policy = ReferencePolicy() if variant == "ablation" else TwoClockPolicy()
    engine = engine_module.TwoClocksEngine(context, policy=policy)
    engine._track = lambda stream, host: engine.inflight.append((Event(gpu), stream, host))
    order = {r["request_id"]: i for i, r in enumerate(fixture)}
    budget = {r["request_id"]: r["output_tokens"] for r in fixture}
    steady = {r["request_id"] for r in fixture if r.get("steady")} if name == "pressure" else set()
    waiting = [dict(r) for r in fixture if not steady or r["request_id"] in steady]
    held = [dict(r) for r in fixture if steady and r["request_id"] not in steady]
    key = lambda r: (r["arrival_ms"], order[r["request_id"]])
    waiting.sort(key=key)
    commits, count, live = [], Counter(), set()

    def emit(rid, token):
        commits.append(rid)
        count[rid] += 1
        if count[rid] == budget[rid]:
            live.discard(rid)
        if held and rid in steady and count[rid] == 4:
            for r in held:
                r["arrival_ms"] += gpu.now
            waiting.extend(held)
            waiting.sort(key=key)
            held.clear()

    while waiting or live:
        due = []
        while waiting and waiting[0]["arrival_ms"] <= gpu.now:
            due.append(waiting.pop(0))
            live.add(due[-1]["request_id"])
        if due or live:
            engine.step(due, emit)
        else:
            gpu.now = waiting[0]["arrival_ms"]
    return tuple(commits), tuple((k, rid) for _, k, rid in engine.trace if k != "reuse")


def describe(name, launches):
    at = {}
    for n, (kind, rid) in enumerate(launches, 1):
        at.setdefault((kind, rid), []).append(n)
    if name == "burst":
        last = max(max(at["prefill", f"b{i}"]) for i in range(8))
        first = at["prefill", "b11"][-1]
        before = Counter(kind for kind, _ in launches[:first - 1])
        return (f"last chunk of b0-b7 is launch {last}; b11's first token is launch {first}, "
                f"after {before['decode']} decodes and {before['prefill']} chunks")
    one, two = at["prefill", "p0"][-1], at["decode", "p0"][0]
    return f"p0 token 1 is launch {one}, token 2 is launch {two}, between: " + " ".join(
        ("chunk:" if kind == "prefill" else "") + rid for kind, rid in launches[one:two - 1])


def main():
    results = json.loads((ROOT / "results/practice.json").read_text(encoding="utf-8"))
    inputs, ok = load_inputs(), True
    for name in ("burst", "pressure"):
        for variant in ("ablation", "optimized"):
            found = {}
            for c in CHUNK_MS:
                for d in DECODE_MS:
                    commits, launches = replay(inputs[name], name, variant, c, d)
                    found.setdefault(commits, Counter())[launches] += 1
            for i, trial in enumerate(results["workloads"][name][variant]["trials"], 1):
                recorded = tuple(rid for _, rid in sorted(
                    (t, rid) for rid, times in trial["commit_ms"].items() for t in times))
                match = found.get(recorded, {})
                print(f"{name} {variant} trial {i}: {len(recorded)} commits, {sum(match.values())} of "
                      f"{len(CHUNK_MS) * len(DECODE_MS)} cost settings match exactly, "
                      f"{len(match)} distinct launch order(s)")
                ok = ok and len(match) == 1
                for launches in match:
                    print("   ", describe(name, launches))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
