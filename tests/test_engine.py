"""CPU tests on a tiny random Qwen2, plus the kit's synthetic canary.
Run: python -m pytest tests -q
"""
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from practice.reference import BaselineEngine, oracle
from practice.replay import replay
from submission import make_engine
from twoclocks.engine import forward_for
from twoclocks.forward import FastForward, matches_stock
from twoclocks.scheduler import ReferencePolicy, TwoClockPolicy


@pytest.fixture(scope="module")
def ctx():
    torch.manual_seed(0)
    torch.set_num_threads(2)     # small tensors: more threads only add overhead
    cfg = Qwen2Config(vocab_size=97, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    model = Qwen2ForCausalLM(cfg).eval()
    return SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8)


def req(i, prompt, out, at=0, **kw):
    return dict(request_id=f"r{i}", arrival_ms=at, prompt_ids=prompt, output_tokens=out, **kw)


_oracle = {}


def expected(ctx, r):
    key = (tuple(r["prompt_ids"]), r["output_tokens"])
    if key not in _oracle:
        _oracle[key] = oracle(ctx, r)
    return _oracle[key]


def check(ctx, fixture, variant="optimized", pressure=False):
    engine = make_engine(ctx, variant)
    active = []
    step = engine.step

    def spy(arrivals, emit):
        step(arrivals, emit)
        active.append(len(engine.active))
    engine.step = spy
    got = replay(engine, fixture, pressure)
    assert max(active) <= 8
    for r in fixture:
        assert got[r["request_id"]]["token_ids"] == expected(ctx, r), r["request_id"]
    return engine


def test_fast_forward_is_bitwise_stock(ctx):
    assert matches_stock(FastForward(ctx.target))
    assert type(forward_for(ctx.target)) is FastForward


@pytest.mark.parametrize("variant", ["optimized", "ablation"])
def test_random_traces(ctx, variant):
    rng = random.Random(1)
    for _ in range(4):
        fixture = [req(i, [rng.randrange(97) for _ in range(rng.choice([1, 2, 127, 128, 129, 300, 768]))],
                       rng.choice([1, 2, 13, 64]), rng.randrange(0, 200))
                   for i in range(rng.randrange(1, 25))]
        check(ctx, fixture, variant)


def test_prefix_reuse(ctx):
    base = [(5 * i + 3) % 97 for i in range(768)]
    near = base[:200] + [1] + base[201:]
    prompts = [base, base, base[:128], base[:256], base[:300], base[:128], near,
               base[:128] * 2, base[:128] * 3, base[:256] + base[128:256] + [4], base[:127], base]
    engine = check(ctx, [req(i, p, 5) for i, p in enumerate(prompts)])
    assert engine.counters["reused_chunks"] > 0
    for seed in range(6):      # the entry order decides which reuse path runs
        random.Random(seed).shuffle(prompts)
        check(ctx, [req(i, p, 3) for i, p in enumerate(prompts)])


def test_inner_chunk_rerun_counts_only_saved_work(ctx):
    # Reuse the first chunk, rerun the second for logits, then reuse both.
    base = [3] * 384
    engine = check(ctx, [req(0, base, 2), req(1, base[:256], 2), req(2, base[:256], 2)])
    assert engine.counters["prefill_chunks"] == 4
    assert engine.counters["inner_chunk_reruns"] == 1
    assert engine.counters["reused_chunks"] == 3
    assert sum(kind == "reuse" for _, kind, _ in engine.trace) == 3


@pytest.mark.parametrize("variant", ["optimized", "ablation"])
def test_full_queue_with_odd_tails_and_shared_prefixes(ctx, variant):
    base = [(19 * i + 5) % 97 for i in range(768)]
    fixture = []
    for i in range(24):
        prompt = base[:[1, 127, 128, 129, 255, 256, 767, 768][i % 8]]
        if i >= 16:
            prompt[-1] = (prompt[-1] + 1) % 97
        fixture.append(req(i, prompt, 64 if i == 7 else 1 + i % 4))
    engine = check(ctx, fixture, variant)
    assert engine.admissions == 24 and not engine.active and not engine.queue
    assert not engine.inflight
    chunks = sum((len(r["prompt_ids"]) + 127) // 128 for r in fixture)
    assert engine.counters["prefill_chunks"] + engine.counters["reused_chunks"] == chunks


def test_pressure_trace(ctx):
    rng = random.Random(3)
    mk = lambda n: [rng.randrange(97) for _ in range(n)]
    fixture = [req(i, mk(128), 48, steady=True) for i in range(4)]
    fixture += [req(4 + i, mk(768), 16, at) for i, at in enumerate([0, 0, 40, 40])]
    check(ctx, fixture, pressure=True)
    assert all(v["token_ids"] == expected(ctx, r) for r, v in
               zip(fixture, replay(BaselineEngine(ctx), fixture, True).values()))


def test_live_gap_uses_steady_commits_even_with_reuse(capsys):
    from experiments.live_check import show_gap
    trace = [req(0, [1], 2, steady=True), req(1, [2], 2)]
    engine = SimpleNamespace(trace=[(1, "reuse", "r0"), (2, "prefill", "r1"),
                                    (3, "decode", "r0"), (4, "decode", "r1")])
    show_gap(engine, trace, {"r0": {"commit_ms": [10, 14]}, "r1": {"commit_ms": [12, 50]}})
    out = capsys.readouterr().out
    assert "r0 tokens 1 -> 2" in out and "4.00 ms" in out
    assert "Launches 1 through 3" in out and "prefill r1" in out


def test_state_is_fresh(ctx):
    a, b = make_engine(ctx, "optimized"), make_engine(ctx, "optimized")
    assert a.prefix is not b.prefix and not b.prefix.entries


@pytest.mark.parametrize("variant", ["optimized", "ablation"])
def test_id_renaming_and_vocabulary_permutation(ctx, variant):
    # Same admissions and prefix equalities, unrelated identifiers and contents.
    from experiments.workloads import requests, shape
    rows = shape(19, "reversed", False)
    fixture = requests(rows, 59, vocab=97)
    for r in fixture:
        r["output_tokens"] = 1 if r["output_tokens"] <= 32 else 16
    for i, r in enumerate(fixture):
        r["request_id"] = f"s{i}"
    renamed = [dict(r, request_id=f"arbitrary/{99-i}",
                    prompt_ids=[(t+17) % 97 for t in r["prompt_ids"]])
               for i, r in enumerate(fixture)]

    def decisions(trace):
        engine = check(ctx, trace, variant)
        assert (engine.counters["admission_bypasses"] > 0) == (variant == "optimized")
        order = {r["request_id"]: i for i, r in enumerate(trace)}
        return [(t, kind, order[rid]) for t, kind, rid in engine.trace]
    assert decisions(fixture) == decisions(renamed)


def test_actual_pressure_synthetic_unaligned(ctx):
    from experiments.workloads import requests, shape
    rows = shape(37, "boundaries", True)
    for r in rows:
        r["at"] //= 25
        r["out"] = min(r["out"], 14)
    fixture = requests(rows, 120, vocab=97)
    for variant in ("optimized", "ablation"):
        check(ctx, fixture, variant, pressure=True)


def test_canary_ties_and_eos():
    data = json.loads((Path(__file__).parents[1] / "kit/adapter-canary.json").read_text())
    pick = lambda row: int(FastForward.pick(SimpleNamespace(ids=torch.arange(len(row))),
                                            torch.tensor(row)))
    assert [pick(r) for r in data["next_token_logits"]] == data["expected_token_ids"]


class Fake:
    def __init__(self, n, chunks, tokens):
        self.admitted, self.prefill_left, self.tokens_left, self.last_launch = n, chunks, tokens, 0


@pytest.mark.parametrize("policy", [TwoClockPolicy, ReferencePolicy])
def test_policy_finishes_everything(policy):
    policy, streams = policy(), [Fake(i, i % 4, 1 + i) for i in range(8)]
    for t in range(500):
        s = policy.choose(streams, 0)
        if s is None:
            break
        if s.prefill_left:
            s.prefill_left -= 1
            s.tokens_left -= s.prefill_left == 0
        else:
            s.tokens_left -= 1
        s.last_launch = t
    assert all(s.tokens_left == 0 and s.prefill_left == 0 for s in streams)


def test_unprotected_streams_are_not_starved():
    def worst_wait(patience):
        policy = TwoClockPolicy(patience=patience)
        streams = [Fake(i, 0, 400) for i in range(6)] + [Fake(i, 300, 1) for i in (6, 7)]
        worst, guarded_wait = 0, 0
        for t in range(1, 601):
            s = policy.choose(streams, 0)
            if s.prefill_left:
                s.prefill_left -= 1
            else:
                wait = t - s.last_launch
                if s.admitted < 4:
                    guarded_wait = max(guarded_wait, wait)
                s.tokens_left -= 1
                s.last_launch = t
            worst = max(worst, *(t - x.last_launch for x in streams[4:6]))
        return worst, guarded_wait
    capped, guarded = worst_wait(48)
    starved, guarded_before = worst_wait(10**9)
    assert starved > 400 and capped <= 48 + 2 * 6      # two streams, one slot per cycle
    assert guarded == guarded_before                   # protected streams pay nothing


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_replay_on_gpu():
    from twoclocks.graphs import GraphForward
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    model = Qwen2ForCausalLM(cfg).to("cuda", torch.float16).eval()
    gpu = SimpleNamespace(target=model, device=model.device, eos_id=0, max_active=8)
    forward = forward_for(model)
    assert type(forward) is GraphForward
    rng = random.Random(2)
    base = [rng.randrange(97) for _ in range(768)]
    lengths = [1, 2, 127, 128, 129, 256, 300, 640, 768]
    _oracle.clear()
    for variant in ("optimized", "ablation"):
        fixture = [req(i, base[:rng.choice(lengths)] if i % 2 else
                       [rng.randrange(97) for _ in range(rng.choice(lengths))],
                       rng.choice([1, 2, 13, 40]), rng.randrange(0, 100)) for i in range(16)]
        engine = check(gpu, fixture, variant)
        assert engine.counters["reused_chunks"] > 0
    _oracle.clear()
