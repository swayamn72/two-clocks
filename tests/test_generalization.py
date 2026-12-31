"""Contract checks that do not depend on either public fixture."""
import random

import pytest

from experiments.workloads import DEVELOPMENT, HOLDOUT, requests, shape
from twoclocks.scheduler import AdmissionQueue, ReferencePolicy, TwoClockPolicy


@pytest.mark.parametrize("profile", DEVELOPMENT + HOLDOUT)
@pytest.mark.parametrize("pressure", (True, False))
def test_generator(profile, pressure):
    for seed in range(32):
        rows = shape(seed, profile, pressure)
        assert (5 if pressure else 1) <= len(rows) <= (8 if profile == "sparse" else 24)
        assert all(1 <= r["p"] <= 768 and 0 <= r["at"] <= 5000 for r in rows)
        assert all((12 if r["steady"] else 1) <= r["out"] <= 64 for r in rows)
        assert sum(r["steady"] for r in rows) == (4 if pressure else 0)
        if pressure:
            assert all(r["at"] == 0 for r in rows if r["steady"])
            assert any(r["at"] == 0 and not r["steady"] for r in rows)
    a = requests(rows, "a")
    b = requests(rows, "b")
    assert a == requests(rows, "a")
    assert len({r["request_id"] for r in a + b}) == 2 * len(rows)
    assert all(len(r["prompt_ids"]) == s["p"] for r, s in zip(a, rows))


def test_bounded_bypass_and_ties():
    q = AdmissionQueue(3)
    q.push("large", 6, 64)
    for i in range(6):
        q.push(i, 1, 1)
    assert [q.pop(1) for _ in range(4)] == [0, 1, 2, "large"]
    assert q.bypasses == 3
    assert [q.pop(1) for _ in range(3)] == [3, 4, 5]


@pytest.mark.parametrize("prefer,free,smaller", [(False, 1, 1), (True, 2, 1), (True, 1, 40)])
def test_fifo_when_unnecessary(prefer, free, smaller):
    q = AdmissionQueue(8, prefer)
    q.push("first", 1, 64)
    q.push("second", 1, smaller)
    assert q.pop(free) == "first" and not q.bypasses


def test_baseline_and_ablation_keep_fifo():
    assert not ReferencePolicy.prefer_short
    assert TwoClockPolicy().prefer_short


def test_admission_never_reads_request_metadata():
    class Opaque:
        def __getattr__(self, name):
            raise AssertionError(f"read {name}")

        def __getitem__(self, key):
            raise AssertionError(f"read {key}")

    rng = random.Random(94)
    q = AdmissionQueue(8)
    objects = [Opaque() for _ in range(24)]
    for payload in objects:
        q.push(payload, rng.randint(1, 6), rng.randint(1, 64))
    assert {q.pop(1) for _ in objects} == set(objects)


def test_simulation_is_paired_and_identical_when_everything_fits():
    from experiments.generalize import COSTS, compare
    for pressure in (False, True):
        for seed in range(10):
            jobs = shape(seed, "sparse", pressure)
            for costs in COSTS.values():
                stats = compare(jobs, pressure, costs)
                assert not stats["changed"]
                assert stats["makespan"] == stats["ttft"] == stats["all_gap"] == 1
                if pressure:
                    assert stats["gap"] == 1


def test_sensitivity_changes_only_cohort_and_release():
    from experiments.sensitivity import trace
    for seed in range(10):
        shape_only = lambda jobs: [(j["p"], j["out"]) for j in jobs]
        normal = trace(seed, 4)
        for n in range(2, 7):
            jobs = trace(seed, n)
            assert sum(r["steady"] for r in jobs) == n
            assert shape_only(jobs) == shape_only(normal)
            assert any(r["at"] == 0 and not r["steady"] for r in jobs)
