"""Scheduling invariants and paired-study validation without a model download."""
from types import SimpleNamespace

import pytest

from experiments.fairness import FAMILIES, PROFILES, VARIANTS, fixture, previous, summary
from experiments.simulate import run
from twoclocks.scheduler import TwoClockPolicy


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("profile", PROFILES)
def test_fairness_fixture(family, profile):
    trace = fixture(0, family, profile)
    assert trace == fixture(0, family, profile) != fixture(1, family, profile)
    assert len({r["request_id"] for r in trace}) == len(trace) <= 24
    assert all(1 <= len(r["prompt_ids"]) <= 768 and 0 <= r["arrival_ms"] <= 5000
               and 1 <= r["output_tokens"] <= 64 for r in trace)
    steady = [r for r in trace if r["steady"]]
    assert len(steady) == (4 if family == "pressure" else 0)
    assert all(r["arrival_ms"] == 0 and r["output_tokens"] >= 12 for r in steady)
    assert any(r["arrival_ms"] == 0 and not r["steady"] for r in trace)


def test_slack_expires_even_with_more_prompt_work():
    decoder = SimpleNamespace(prefill_left=0, tokens_left=8, last_launch=0, admitted=0)
    prompt = SimpleNamespace(prefill_left=6, tokens_left=1, last_launch=0, admitted=1)
    p = TwoClockPolicy()
    assert previous().choose([decoder, prompt], 0) is decoder
    for _ in range(3):
        assert p.choose([decoder, prompt], 0) is prompt
        prompt.prefill_left -= 1
    assert p.choose([decoder, prompt], 0) is decoder
    assert p.carried_chunks == 3


def test_carry_does_not_delay_older_stream_or_break_cycle():
    decoders = [SimpleNamespace(prefill_left=0, tokens_left=8, last_launch=i, admitted=i)
                for i in range(2)]
    prompt = SimpleNamespace(prefill_left=4, tokens_left=1, admitted=2)
    p = TwoClockPolicy()
    p.now = 2
    assert p.choose(decoders + [prompt], 0) is decoders[0]
    decoders[0].last_launch = p.now
    assert p.choose(decoders + [prompt], 0) is decoders[1]
    assert p.carried_chunks == 0


def test_backlog_limits_pause_without_losing_work():
    jobs = [dict(p=371, out=42, steady=i < 4, at=0) for i in range(12)]
    p = TwoClockPolicy()
    before, after = [run(policy, jobs, True, 28, 21, details=True) for policy in (previous(), p)]
    assert p.overdue_decodes
    assert after["makespan_ms"] == before["makespan_ms"]
    assert after["max_gap_ms"] < before["max_gap_ms"]


def test_raw_evidence_checks_tokens_and_recomputes_all_stream_pauses():
    trace = [dict(request_id="j", output_tokens=3, arrival_ms=1, steady=False)]
    trial = dict(token_ids={"j": [6, 4, 3]}, commit_ms={"j": [7, 8, 17]},
                 scheduled_arrival_ms={"j": 1}, peak_allocated_mib=16)
    trials = {v: [dict(trial) for _ in range(3)] for v in VARIANTS}
    report = summary(trials, trace, "demo")
    assert report["optimized"]["max_gap_ms"] == 9
    assert report["previous"]["p95_ttft_ms"] == 6
    trials["previous"][1]["token_ids"] = {"j": [6, 3, 4]}
    with pytest.raises(ValueError, match="differs from baseline"):
        summary(trials, trace, "demo")


def test_paired_view_uses_verified_medians():
    import json
    from practice.common import ROOT, benchmark_sha256, engine_sha256
    from experiments.view_trace import comparison_rows
    data = json.loads((ROOT / "results/fairness-t4.json").read_text(encoding="utf-8"))
    # Check historical numbers even while developing a new engine. Preflight
    # enforces matching hashes on the actual files before publication.
    data.update(engine_sha256=engine_sha256(), benchmark_sha256=benchmark_sha256())
    rows = comparison_rows(data)
    assert len(rows) == 6
    for case, row in zip(data["cases"], rows):
        names = ("previous", "optimized")
        assert row["gap"] == [case["summary"][v]["max_gap_ms"] for v in names]
        assert bool(row["steady"]) == (row["family"] == "pressure")
    data["cases"][-1]["summary"]["previous"]["max_gap_ms"] += 1
    with pytest.raises(ValueError, match="summary mismatch"):
        comparison_rows(data)
