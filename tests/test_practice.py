"""Regression checks for measurement and publication. Uses no model."""
import json
from types import SimpleNamespace

import pytest

from practice import replay, validate
from practice.common import ROOT, benchmark_sha256, engine_sha256
from practice.replay import latency_points, p95, summarize


def request(name, length=1, at=0, steady=False):
    return dict(request_id=name, arrival_ms=at, prompt_ids=[2], output_tokens=length, steady=steady)


@pytest.mark.parametrize("late_emit", [True, False])
def test_last_step_deadline(monkeypatch, late_emit):
    clock = [0.0]
    monkeypatch.setattr(replay, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    def step(arrivals, emit):
        if late_emit:
            clock[0] = 90.1
        emit("x", 1)
        clock[0] = 90.1

    with pytest.raises(TimeoutError):
        replay.replay(SimpleNamespace(step=step), [request("x")])


def test_pressure_uses_first_fourth_commit_and_fixture_order(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(replay, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    fixture = [request("a", 12, steady=True), request("b", 12, steady=True),
               request("z", at=1), request("y"), request("w")]
    steps = iter([["a", "b"], ["y", "w"], ["z"]])

    def step(arrivals, emit):
        ids = [r["request_id"] for r in arrivals]
        assert ids == next(steps)
        assert all("steady" not in r for r in arrivals)
        if ids == ["a", "b"]:
            clock[0] = .0025
            for _ in range(4):
                emit("b", 0)
            clock[0] = .003
            for _ in range(4):
                emit("a", 0)
        else:
            for rid in ids:
                emit(rid, 1)
            if ids == ["y", "w"]:
                clock[0] = .004
                for _ in range(8):
                    emit("a", 2)
                    emit("b", 3)

    result = replay.replay(SimpleNamespace(step=step), fixture, pressure=True)
    assert result["z"]["scheduled_arrival_ms"] == 3.5
    assert result["w"]["scheduled_arrival_ms"] == 2.5
    assert fixture[2]["arrival_ms"] == 1


def test_invalid_commits():
    for tokens, err in [([True], TypeError), ([1] * 9, RuntimeError)]:
        def step(arrivals, emit):
            for token in tokens:
                emit("x", token)
        with pytest.raises(err):
            replay.replay(SimpleNamespace(step=step), [request("x", 9)])


def test_scoring_boundaries():
    assert p95(list(range(1, 25))) == 23
    assert summarize([dict(exact=1, t=1), dict(exact=0, t=4)]) == dict(exact=0, t=2.5)
    base = dict(exact=1, makespan_ms=100, p95_ttft_ms=80, p95_worst_gap_ms=40)
    opt = dict(base, makespan_ms=125, p95_ttft_ms=100, p95_worst_gap_ms=20)
    assert latency_points(base, opt, True) == 20
    assert latency_points(base, dict(opt, p95_ttft_ms=101), True) == 0
    assert latency_points(base, dict(opt, makespan_ms=126), False) == 0
    assert latency_points(base, dict(opt, exact=0.99), False) == 0
    assert latency_points(base, opt, False) == 8


@pytest.fixture
def data():
    return json.loads((ROOT / "results/practice.json").read_text(encoding="utf-8"))


def test_historical_and_matching_sources(data):
    validate.validate(data, historical=True)
    data.pop("engine_sha256", None)
    with pytest.raises(ValueError, match="stale"):
        validate.validate(data)
    data.update(engine_sha256=engine_sha256(), benchmark_sha256=benchmark_sha256())
    validate.validate(data)


@pytest.mark.parametrize("damage", ["gpu", "token", "release", "order", "peak", "summary", "trials"])
def test_reject_invalid_evidence(data, damage):
    trials = data["workloads"]["pressure"]["optimized"]["trials"]
    trial = trials[-1]
    if damage == "gpu":
        data["environment"]["gpu"] = "RTX 3050"
    elif damage == "token":
        trial["token_ids"]["s0"][-1] += 1
    elif damage == "release":
        trial["scheduled_arrival_ms"]["p0"] -= 1
    elif damage == "order":
        trial["commit_ms"]["s0"][4] = 0
    elif damage == "peak":
        trial["peak_allocated_mib"] = float("nan")
    elif damage == "summary":
        data["summary"]["pressure"]["optimized"]["makespan_ms"] += 1
    else:
        trials.pop()
    with pytest.raises(ValueError):
        validate.validate(data, historical=True)


def test_save_is_atomic_on_error(tmp_path):
    out = tmp_path / "practice.json"
    validate.save({"saved": True}, out)
    with pytest.raises(ValueError):
        validate.save({"bad": float("nan")}, out)
    assert json.loads(out.read_text()) == {"saved": True}
    assert list(tmp_path.iterdir()) == [out]


def test_viewer_uses_individual_trials(data):
    from experiments.view_trace import view_data
    view = view_data(data)
    assert view["summary"] == data["summary"]
    for family, runs in view["workloads"].items():
        assert len(runs) == 3
        for i, variants in enumerate(runs):
            for name in validate.VARIANTS:
                trial = data["workloads"][family][name]["trials"][i]
                assert all(trial["counters"][k] == v for k, v in variants[name]["counters"].items())
                rows = variants[name]["rows"]
                for row in rows:
                    times = trial["commit_ms"][row["id"]]
                    pos = row["token"]
                    assert row["gap"] == times[pos] - times[pos - 1]
                    assert row["ttft"] == times[0] - trial["scheduled_arrival_ms"][row["id"]]
                scores = variants[name]["scores"]
                assert max(r["ttft"] for r in rows) == scores["p95_ttft_ms"]
                if family == "pressure":
                    assert max(r["gap"] for r in rows if r["steady"]) == scores["p95_worst_gap_ms"]


def test_viewer_drops_invalid_counters(data):
    from experiments.view_trace import view_data
    data["workloads"]["pressure"]["optimized"]["trials"][0]["counters"] = dict(
        carried_chunks="1", overdue_decodes=-5, decodes=32, extra=100)
    assert view_data(data)["workloads"]["pressure"][0]["optimized"]["counters"] == {"decodes": 32}


def test_rehearsal_uses_selected_trial(data):
    from experiments.rehearse import prompts
    from experiments.view_trace import view_data
    view = view_data(data)
    for i in range(3):
        questions = prompts(view, i)
        burst = view["workloads"]["burst"][i]["optimized"]
        pressure = view["workloads"]["pressure"][i]["optimized"]
        assert f"{burst['scores']['p95_ttft_ms']:.2f}" in questions[0][1]
        assert f"{pressure['scores']['p95_worst_gap_ms']:.2f}" in questions[1][1]
        gap = max(r["gap"] for r in pressure["rows"] if not r["steady"])
        assert f"{gap:.2f}" in questions[3][1]


def test_preflight_reports_multiple_blockers(tmp_path, data):
    from experiments.preflight import check_files
    data.pop("engine_sha256", None)
    validate.save(data, tmp_path / "results/practice.json")
    issues = check_files(tmp_path)
    assert "Missing report.pdf" in issues
    assert any("stale" in problem for problem in issues)
    (tmp_path / "report.pdf").write_text("not a PDF")
    assert any("PDF header" in problem for problem in check_files(tmp_path))
    validate.save({"environment": data["environment"]}, tmp_path / "results/fairness-t4.json")
    assert any("Scheduler comparison" in problem for problem in check_files(tmp_path))
