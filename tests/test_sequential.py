"""Sequential gates: the empirical-Bernstein confidence sequence against values
worked out by hand and a from-scratch reimplementation, Monte Carlo checks of
its false alarm rate over 1,000 simulated null runs (and of what peeking with
a fixed-size test does instead), early stopping on a broken candidate, the
checkpoint rules, random case order in the runner, ``gate_run`` end to end
with a ``stopped_early`` run and its recorded savings, cost limits and the
look taken where one stops a run, and ``evalkit gate-run``."""

import asyncio
import io
import itertools
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import runqueue
from evalkit.cli import main
from evalkit.config import Settings
from evalkit.datasets import Case, import_dataset
from evalkit.db.models import CaseLease, Result, Run, utcnow
from evalkit.errors import ConflictError, InvalidInputError, PreconditionError
from evalkit.gate_run import GateRunReport, gate_run
from evalkit.report import summarize
from evalkit.runner import Runner
from evalkit.runspec import RunConfig
from evalkit.sequential import ConfidenceSequence, SequentialGate, random_order
from evalkit.targets.base import Generation
from evalkit.targets.fake import FakeTarget

N_CASES = 400


def cases(n: int = N_CASES) -> list[Case]:
    return [
        Case(id=f"c{i:03d}", input={"q": f"question {i}"}, expected=f"answer {i}") for i in range(n)
    ]


def config(label: str, dataset: str = "qa", **target: Any) -> RunConfig:
    options = target.pop("options", {})
    scorers = target.pop("scorers", [{"type": "exact"}, {"type": "token_f1", "gate": False}])
    return RunConfig.model_validate(
        {
            "label": label,
            "dataset": {"name": dataset},
            "target": {"type": "fake", **target},
            "scorers": scorers,
            "options": {"concurrency": 4, **options},
        }
    )


def runner(sessions: sessionmaker[Session]) -> Runner:
    return Runner(sessions, Settings.from_env({}), allow_import_paths=True)


# The confidence sequence ------------------------------------------------------------


def reference_interval(d: list[float], alpha: float) -> tuple[float, float]:
    """Waudby-Smith and Ramdas's PrPl-EB interval at time len(d), computed from
    scratch with the running intersection, in difference units."""
    x = [(v + 1) / 2 for v in d]
    log_term = math.log(2 / alpha)
    low, high = 0.0, 1.0
    for t in range(1, len(x) + 1):
        lams, vs = [], []
        for i in range(1, t + 1):
            prev = x[: i - 1]
            mu_prev = (0.5 + sum(prev)) / i
            mus = [(0.5 + sum(x[:j])) / (j + 1) for j in range(1, i)]
            sigma2_prev = (0.25 + sum((x[j - 1] - mus[j - 1]) ** 2 for j in range(1, i))) / i
            lams.append(min(math.sqrt(2 * log_term / (sigma2_prev * i * math.log(1 + i))), 0.5))
            vs.append(4 * (x[i - 1] - mu_prev) ** 2)
        psi = [(-math.log(1 - lam) - lam) / 4 for lam in lams]
        s = sum(lams)
        centre = sum(lam * xi for lam, xi in zip(lams, x[:t], strict=True)) / s
        margin = (log_term + sum(v * p for v, p in zip(vs, psi, strict=True))) / s
        low, high = max(low, centre - margin), min(high, centre + margin)
    return 2 * low - 1, 2 * high - 1


def test_no_difference_gives_the_interval_worked_out_by_hand() -> None:
    # With every difference 0, x = 1/2 throughout: mu stays 1/2, every v is 0, and
    # sigma2_{t-1} = 1/(4t), so the bet is min(sqrt(8 log(2/alpha) / log(1 + t)), 1/2)
    # = 1/2 at these sizes. The half-width is then log(2/alpha) / (t/2) in x units,
    # twice that in difference units: 4 log(40) / t at alpha 0.05.
    cs = ConfidenceSequence(0.05)
    for _ in range(100):
        cs.update(0.0)
    low, high = cs.interval
    assert high == pytest.approx(4 * math.log(40) / 100, abs=1e-12)  # 0.14756
    assert low == pytest.approx(-high, abs=1e-12)
    assert cs.mean == 0.0
    assert cs.n == 100
    # Before any value the interval is everything.
    fresh = ConfidenceSequence(0.05)
    assert fresh.interval == (-1.0, 1.0)
    assert fresh.mean is None


@settings(max_examples=40, deadline=None)
@given(
    st.lists(st.sampled_from([-1.0, -0.5, 0.0, 0.25, 1.0]), min_size=1, max_size=40),
    st.sampled_from([0.01, 0.05, 0.2]),
)
def test_the_incremental_interval_matches_the_formula(d: list[float], alpha: float) -> None:
    cs = ConfidenceSequence(alpha)
    for v in d:
        cs.update(v)
    low, high = cs.interval
    ref_low, ref_high = reference_interval(d, alpha)
    assert low == pytest.approx(ref_low, abs=1e-9)
    assert high == pytest.approx(ref_high, abs=1e-9)
    assert -1.0 <= low <= high <= 1.0


def test_the_interval_never_widens_and_rejects_out_of_range_values() -> None:
    rng = np.random.default_rng(3)
    cs = ConfidenceSequence(0.05)
    widths = []
    for v in rng.choice([-1.0, 0.0, 1.0], size=300, p=[0.3, 0.5, 0.2]):
        cs.update(float(v))
        low, high = cs.interval
        widths.append(high - low)
    assert all(b <= a + 1e-15 for a, b in itertools.pairwise(widths))
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        cs.update(1.5)
    with pytest.raises(ValueError, match="alpha"):
        ConfidenceSequence(0.0)


# Monte Carlo: the false alarm rate over every look, and early stopping -------------


def simulate(
    rng: np.random.Generator,
    n: int,
    effect: float,
    *,
    metrics: int = 1,
    continuous: bool = False,
    batch: int = 20,
    alpha: float = 0.05,
) -> SequentialGate:
    """One simulated candidate: per-case difficulty shared by both runs, scores
    drawn independently around it, and the candidate shifted by ``effect``."""
    ids = [f"c{i}" for i in range(n)]
    base: dict[str, dict[str, float]] = {}
    cand: dict[str, list[float]] = {}
    for m in range(metrics):
        p = rng.beta(2, 1, size=n)
        if continuous:
            b = np.clip(p + rng.normal(0, 0.1, n), 0, 1)
            c = np.clip(p + effect + rng.normal(0, 0.1, n), 0, 1)
        else:
            b = (rng.random(n) < p).astype(float)
            c = (rng.random(n) < np.clip(p + effect, 0, 1)).astype(float)
        base[f"m{m}"] = dict(zip(ids, b.tolist(), strict=True))
        cand[f"m{m}"] = c.tolist()
    gate = SequentialGate(ids, base, alpha=alpha, batch=batch)
    for i, case_id in enumerate(ids):
        gate.observe(case_id, {name: values[i] for name, values in cand.items()})
        if (i + 1) % batch == 0:
            gate.advance()
            if gate.decided is not None:
                break
    gate.advance()
    return gate


def false_alarms(gates: list[SequentialGate]) -> int:
    return sum(1 for g in gates if g.final is not None and g.final.decision == "fail")


def test_the_false_alarm_rate_over_1000_null_runs_is_at_most_alpha() -> None:
    # The Done-when check: 1,000 candidates equal to their baseline, each looked at
    # every 20 cases (20 looks), fail the gate at most alpha = 5% of the time.
    # The sequence is conservative, so the observed rate is far below 5%.
    rng = np.random.default_rng(2026)
    gates = [simulate(rng, N_CASES, 0.0) for _ in range(1000)]
    assert false_alarms(gates) / 1000 <= 0.05
    assert all(g.final is not None for g in gates)
    # Every one ran to the end: nothing was decided without a difference.
    assert sum(g.final.cases == N_CASES for g in gates if g.final) >= 990


def test_continuous_scores_and_several_metrics_hold_the_rate_too() -> None:
    rng = np.random.default_rng(7)
    continuous = [simulate(rng, 300, 0.0, continuous=True) for _ in range(300)]
    assert false_alarms(continuous) / 300 <= 0.05
    # Three metrics share alpha (each gets alpha / 3), so any one of them failing
    # an equal candidate stays within alpha in total.
    several = [simulate(rng, 300, 0.0, metrics=3) for _ in range(300)]
    assert false_alarms(several) / 300 <= 0.05


def test_peeking_with_a_fixed_size_test_inflates_the_false_alarm_rate() -> None:
    # What the sequence replaces: a 5% z-test on the paired differences after
    # every batch, stopping at the first "significant" look. Over 20 looks the
    # same null candidates fail far more often than 5%.
    rng = np.random.default_rng(11)
    trials, n, batch, alarms = 1000, N_CASES, 20, 0
    for _ in range(trials):
        p = rng.beta(2, 1, size=n)
        d = (rng.random(n) < p).astype(float) - (rng.random(n) < p).astype(float)
        for k in range(batch, n + 1, batch):
            sd = d[:k].std(ddof=1)
            if sd > 0 and abs(d[:k].mean()) / (sd / math.sqrt(k)) > 1.959963984540054:
                alarms += 1
                break
    assert alarms / trials > 0.12


def test_a_broken_candidate_is_stopped_early() -> None:
    # A 20-point drop on pass/fail scores: caught in at least 95% of 200 runs,
    # after about a third of the cases on average.
    rng = np.random.default_rng(5)
    gates = [simulate(rng, N_CASES, -0.2) for _ in range(200)]
    caught = [g for g in gates if g.final is not None and g.final.decision == "fail"]
    assert len(caught) >= 190
    stops = [g.decided.cases for g in caught if g.decided is not None]
    assert np.mean(stops) < 0.5 * N_CASES
    assert all(g.decided is not None and g.decided.metrics[0].high < 0 for g in caught)


# Checkpoint rules -------------------------------------------------------------------


def test_decisions_are_taken_only_at_checkpoints_of_the_finished_prefix() -> None:
    ids = [f"c{i}" for i in range(50)]
    base = {"m": dict.fromkeys(ids, 1.0)}
    gate = SequentialGate(ids, base, batch=10)
    # Cases 1..19 arrive, but case 0 has not: nothing can be read yet.
    for case_id in ids[1:20]:
        gate.observe(case_id, {"m": 0.0})
    assert gate.advance() == []
    assert gate.prefix == 0
    gate.observe(ids[0], {"m": 0.0})
    looks = gate.advance()
    assert [look.cases for look in looks] == [10, 20]
    assert gate.prefix == 20
    # Every candidate answer is wrong where the baseline was right: decided worse.
    assert gate.decided is not None
    assert gate.decided.decision == "fail"
    assert gate.decided.metrics[0].verdict == "worse"
    assert gate.final is gate.decided
    # A result observed twice counts once; a case outside the order is refused.
    gate.observe(ids[0], {"m": 1.0})
    assert gate._metrics[0].candidate[ids[0]] == 0.0
    with pytest.raises(InvalidInputError, match="not in the run's order"):
        gate.observe("nope", {"m": 0.0})


@settings(max_examples=30, deadline=None)
@given(st.randoms(use_true_random=False))
def test_arrival_order_does_not_change_the_verdict(rnd: Any) -> None:
    # Results arrive in whatever order the workers finish; the looks depend only
    # on the case order, so the verdict and where it was taken are the same.
    rng = np.random.default_rng(rnd.randint(0, 2**32))
    ids = [f"c{i}" for i in range(120)]
    base = {"m": {c: float(rng.random() < 0.8) for c in ids}}
    cand = {c: float(rng.random() < 0.5) for c in ids}
    in_order = SequentialGate(ids, base, batch=10)
    for c in ids:
        in_order.observe(c, {"m": cand[c]})
    in_order.advance()
    shuffled = SequentialGate(ids, base, batch=10)
    arrival = list(ids)
    rnd.shuffle(arrival)
    for start in range(0, len(arrival), 7):
        for c in arrival[start : start + 7]:
            shuffled.observe(c, {"m": cand[c]})
        shuffled.advance()
    assert [look.cases for look in shuffled.looks] == [look.cases for look in in_order.looks]
    assert shuffled.final == in_order.final


def test_unpaired_and_unscorable_cases_are_skipped() -> None:
    ids = ["a", "b", "c", "d"]
    # The baseline could not score "b"; the candidate cannot score "c".
    gate = SequentialGate(ids, {"m": {"a": 1.0, "c": 1.0, "d": 0.0}}, batch=2)
    gate.observe("a", {"m": 1.0})
    gate.observe("b", {"m": 0.0})
    gate.observe("c", {"m": None})
    gate.observe("d", {"m": 1.0})
    gate.advance()
    final = gate.final
    assert final is not None
    (metric,) = final.metrics
    assert metric.n == 2  # a and d
    assert metric.mean == 0.5
    # Undecided at the end of the cases: a pass with no detectable change.
    assert final.decision == "pass"
    assert metric.verdict == "no detectable change"
    assert gate.decided is None
    assert final.cases == 4


def test_a_clear_improvement_passes_early_and_min_effect_lets_it_pass_sooner() -> None:
    ids = [f"c{i}" for i in range(400)]
    rng = np.random.default_rng(1)
    base = {"m": {c: float(rng.random() < 0.5) for c in ids}}
    cand = dict.fromkeys(ids, 1.0)

    def run(min_effect: float) -> int:
        gate = SequentialGate(ids, base, batch=10, min_effect=min_effect)
        for c in ids:
            gate.observe(c, {"m": cand[c]})
        gate.advance()
        assert gate.decided is not None
        assert gate.decided.decision == "pass"
        return gate.decided.cases

    strict, lenient = run(0.0), run(0.05)
    assert strict < 400
    assert lenient <= strict
    # With min_effect 0.05 the gate passes as soon as no regression of 5 points
    # is possible, which a small, merely non-negative sample can already show.
    flat = {"m": dict.fromkeys(ids, 1.0)}
    gate = SequentialGate(ids, flat, batch=10, min_effect=0.05)
    for c in ids:
        gate.observe(c, {"m": 1.0})
    gate.advance()
    assert gate.decided is not None
    assert gate.decided.decision == "pass"
    assert gate.decided.metrics[0].verdict == "no detectable change"
    assert gate.decided.cases < 400


def test_settings_and_scores_are_checked() -> None:
    ids = ["a", "b"]
    base = {"m": {"a": 1.0}}
    for kwargs, match in (
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 1.0}, "alpha"),
        ({"min_effect": -0.1}, "min_effect"),
        ({"min_effect": 1.0}, "min_effect"),
        ({"batch": 0}, "batch"),
    ):
        with pytest.raises(InvalidInputError, match=match):
            SequentialGate(ids, base, **kwargs)
    with pytest.raises(InvalidInputError, match="at least one metric"):
        SequentialGate(ids, {})
    with pytest.raises(InvalidInputError, match="repeats"):
        SequentialGate(["a", "a"], base)
    with pytest.raises(InvalidInputError, match=r"baseline scores in \[0, 1\]"):
        SequentialGate(ids, {"latency": {"a": 250.0}})
    gate = SequentialGate(ids, base)
    with pytest.raises(InvalidInputError, match=r"candidate scores in \[0, 1\]"):
        gate.observe("a", {"m": -0.5})
    assert gate.final is None


def test_a_look_between_checkpoints_reports_and_may_decide() -> None:
    order = [f"c{i}" for i in range(100)]
    gate = SequentialGate(order, {"m": dict.fromkeys(order, 1.0)}, batch=1000)
    assert gate.look_now() is None  # nothing read yet
    for c in order[:60]:
        gate.observe(c, {"m": 0.0})
    assert gate.advance() == []  # the only checkpoint is at the end
    look = gate.look_now()
    assert look is not None
    assert look.cases == 60
    assert look.decision == "fail"
    assert gate.decided is look
    assert gate.final is look
    assert gate.looks == [look]
    # Its interval is the sequence's after those 60 differences.
    cs = ConfidenceSequence(0.05)
    for _ in range(60):
        cs.update(-1.0)
    assert (look.metrics[0].low, look.metrics[0].high) == cs.interval
    # Asked again at the same prefix, it is the same look.
    assert gate.look_now() is look
    assert len(gate.looks) == 1


def test_a_look_at_a_checkpoint_is_that_checkpoint() -> None:
    order = [f"c{i}" for i in range(40)]
    gate = SequentialGate(order, {"m": dict.fromkeys(order, 0.5)}, batch=20)
    for c in order[:20]:
        gate.observe(c, {"m": 0.5})
    (checkpoint,) = gate.advance()
    assert gate.look_now() is checkpoint
    # Undecided: no difference at all is never "better", and min_effect is 0.
    assert checkpoint.decision is None
    assert gate.final is None


def test_random_order_is_a_seeded_permutation() -> None:
    ids = [f"c{i:03d}" for i in range(200)]
    first = random_order(ids, 42)
    assert sorted(first) == ids
    assert first == random_order(ids, 42)
    assert first != random_order(ids, 43)
    assert first != ids
    assert random_order([], 1) == []


# The runner and gate_run ----------------------------------------------------------


@pytest.fixture
def dataset(sessions: sessionmaker[Session]) -> str:
    with sessions() as s:
        import_dataset(s, "qa", cases())
    return "qa"


def baseline(sessions: sessionmaker[Session], **target: Any) -> str:
    r = runner(sessions)
    run = r.create_run(config("base", **target))
    asyncio.run(r.execute(run.id))
    return run.id


def test_a_random_order_run_seeds_its_leases_in_that_order(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    r = runner(sessions)
    run = r.create_run(config("shuffled", accuracy=0.8, options={"order": "random", "seed": 9}))
    asyncio.run(r.execute(run.id))
    with sessions() as s:
        rows = s.execute(
            select(CaseLease.case_id).where(CaseLease.run_id == run.id).order_by(CaseLease.position)
        ).scalars()
        positions = list(rows)
    assert positions == random_order([c.id for c in cases()], 9)
    # Results are written in roughly that order: the first 50 written are among
    # the first 100 positions (four workers, claims taken in position order).
    with sessions() as s:
        written = list(
            s.scalars(select(Result.case_id).where(Result.run_id == run.id).order_by(Result.id))
        )
    assert set(written[:50]) <= set(positions[:100])


def test_gate_run_stops_a_broken_candidate_early_and_records_the_savings(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    base = baseline(sessions, accuracy=0.9)
    r = runner(sessions)
    report = asyncio.run(
        gate_run(r, base, config("broken", accuracy=0.4, latency_ms=3, options={"seed": 5}))
    )
    assert report.decision == "fail"
    assert report.regressions == ["exact"]
    assert report.status == "stopped_early"
    assert report.decided_at is not None
    assert report.decided_at < N_CASES
    assert report.decided_at % 20 == 0
    # Cases in flight when the stop arrived were finished and saved, and counted.
    assert report.decided_at <= report.executed < N_CASES
    assert report.skipped == N_CASES - report.executed
    assert report.cases_total == N_CASES
    (exact,) = report.metrics  # token_f1 is not gated
    assert exact.verdict == "worse"
    assert exact.high < 0
    assert exact.mean is not None
    assert exact.mean < -0.3
    assert report.confidence == 0.95
    with sessions() as s:
        run = s.get_one(Run, report.candidate)
        assert run.status == "stopped_early"
        assert run.finished_at is not None
        assert run.options["order"] == "random"
        assert run.sequential is not None
        assert run.sequential["decision"] == "fail"
        assert run.sequential["skipped"] == report.skipped
        assert run.sequential["baseline"] == base
        results = s.scalar(select(func.count()).select_from(Result).where(Result.run_id == run.id))
        assert results == report.executed
        # The skipped cases' leases are left unowned and unfinished.
        unowned = s.scalar(
            select(func.count())
            .select_from(CaseLease)
            .where(CaseLease.run_id == run.id, CaseLease.done.is_(False))
        )
        assert unowned == report.skipped
        summary = summarize(s, run.id, resamples=200)
        assert summary.status == "stopped_early"
        assert summary.sequential == run.sequential
        # A decided run is final: it cannot be queued again or cancelled.
        with pytest.raises(ConflictError, match="stopped_early"):
            runqueue.enqueue(s, run.id, utcnow())
        assert runqueue.cancel(s, run.id, utcnow()) == "stopped_early"
    # Executing it again does nothing.
    again = asyncio.run(runner(sessions).execute(report.candidate))
    assert again.status == "stopped_early"
    assert again.executed == 0


def test_the_stopping_point_is_the_one_the_full_results_give(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    # The decision is a function of the data and the seed: replaying the
    # candidate's complete results through a gate in the same order stops at
    # the same checkpoint with the same intervals.
    base = baseline(sessions, accuracy=0.9)
    r = runner(sessions)
    report = asyncio.run(
        gate_run(r, base, config("broken", accuracy=0.4, latency_ms=3, options={"seed": 5}))
    )
    full = r.create_run(config("full", accuracy=0.4, options={"seed": 5}))
    asyncio.run(r.execute(full.id))
    with sessions() as s:
        base_scores: dict[str, Any] = dict(
            s.execute(select(Result.case_id, Result.scores).where(Result.run_id == base)).all()
        )
        cand_scores: dict[str, Any] = dict(
            s.execute(select(Result.case_id, Result.scores).where(Result.run_id == full.id)).all()
        )
    order = random_order([c.id for c in cases()], 5)
    replay = SequentialGate(
        order, {"exact": {c: v["exact"]["value"] for c, v in base_scores.items()}}, batch=20
    )
    for c in order:
        replay.observe(c, {"exact": cand_scores[c]["exact"]["value"]})
    replay.advance()
    assert replay.decided is not None
    assert replay.decided.cases == report.decided_at
    assert replay.decided.metrics == report.metrics


def test_gate_run_on_an_equal_candidate_runs_every_case_and_passes(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    base = baseline(sessions, accuracy=0.8)
    report = asyncio.run(gate_run(runner(sessions), base, config("same", accuracy=0.8)))
    assert report.status == "completed"
    assert report.decision == "pass"
    assert report.decided_at == N_CASES
    assert (report.executed, report.skipped, report.saved_cost_usd) == (N_CASES, 0, 0.0)
    assert report.looks == N_CASES // 20
    assert report.metrics[0].verdict == "no detectable change"
    assert report.metrics[0].mean == 0.0
    assert report.passed


def test_gate_run_passes_early_when_no_regression_is_left_possible(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    base = baseline(sessions, accuracy=0.5)
    report = asyncio.run(
        gate_run(
            runner(sessions),
            base,
            config("better", accuracy=1.0, latency_ms=3),
            min_effect=0.05,
            batch=10,
        )
    )
    assert report.decision == "pass"
    assert report.status == "stopped_early"
    assert report.decided_at is not None
    assert report.decided_at < 200
    assert report.metrics[0].low > -0.05


def test_gate_run_checks_before_spending_anything(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    base = baseline(sessions, accuracy=0.8)
    r = runner(sessions)
    with sessions() as s:
        import_dataset(s, "other", cases(50))
        runs_before = s.scalar(select(func.count()).select_from(Run))
    for kwargs, error, match in (
        ({"metrics": ["nope"]}, InvalidInputError, "not in both runs"),
        ({"alpha": 2.0}, InvalidInputError, "alpha"),
        ({"batch": 0}, InvalidInputError, "batch"),
    ):
        with pytest.raises(error, match=match):
            asyncio.run(gate_run(r, base, config("c", accuracy=0.5), **kwargs))
    with pytest.raises(PreconditionError, match="same dataset content"):
        asyncio.run(gate_run(r, base, config("c", dataset="other", accuracy=0.5)))
    with pytest.raises(PreconditionError, match="no gated metric in common"):
        asyncio.run(gate_run(r, base, config("c", scorers=[{"type": "token_f1", "gate": False}])))
    with pytest.raises(InvalidInputError, match="online execution"):
        asyncio.run(gate_run(r, base, config("c", options={"mode": "batch"})))
    with sessions() as s:
        # Runs created for a refused gate were cancelled before any case ran.
        made = list(s.scalars(select(Run).order_by(Run.created_at).offset(runs_before)))
        assert made
        assert {m.status for m in made} == {"cancelled"}
        assert all(
            not s.scalar(select(func.count()).select_from(Result).where(Result.run_id == m.id))
            for m in made
        )
        unfinished = r.create_run(config("pending", accuracy=0.5))
    with pytest.raises(PreconditionError, match="not completed"):
        asyncio.run(gate_run(r, unfinished.id, config("c", accuracy=0.5)))


# Cost limits --------------------------------------------------------------------

CASE_COST = 0.01


class PricedFake(FakeTarget):
    """The fake target, charging ``CASE_COST`` per case."""

    async def generate(self, case: Case) -> Generation:
        g = await super().generate(case)
        return replace(g, usage=replace(g.usage, cost_usd=CASE_COST))


def priced_runner(sessions: sessionmaker[Session]) -> Runner:
    return Runner(
        sessions,
        Settings.from_env({}),
        allow_import_paths=True,
        target_factory=PricedFake,
    )


def test_a_cost_limit_stops_an_undecided_run_with_the_intervals_it_reached(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    base = baseline(sessions, accuracy=0.8)
    # The same answers in other words: every difference is zero, so no
    # checkpoint ever decides and only the limit stops the run.
    same = config("same", accuracy=0.8, latency_ms=2, wrong_answer="no idea")
    report = asyncio.run(gate_run(priced_runner(sessions), base, same, max_cost=1.0))
    assert report.status == "stopped_early"
    assert report.stop_reason == "max_cost"
    assert report.max_cost == 1.0
    assert report.decision is None
    assert report.decided_at is None
    assert not report.passed
    # Stopped once four more cases (one per worker) could pass the limit: the
    # cases in flight then fit, so the limit holds.
    assert 1.0 - 4 * CASE_COST - 1e-9 < report.cost_usd <= 1.0 + 1e-9
    assert report.executed == round(report.cost_usd / CASE_COST)
    assert report.skipped == N_CASES - report.executed
    # The intervals reached: a look at every case of the order read so far.
    assert report.checked_at is not None
    assert 0 < report.checked_at <= report.executed
    (exact,) = report.metrics
    assert exact.n == report.checked_at
    assert exact.mean == 0.0
    assert exact.low < 0 < exact.high
    assert exact.verdict == "no detectable change"
    cs = ConfidenceSequence(0.05)
    for _ in range(report.checked_at):
        cs.update(0.0)
    assert (exact.low, exact.high) == cs.interval
    with sessions() as s:
        run = s.get_one(Run, report.candidate)
        assert run.status == "stopped_early"
        assert run.sequential is not None
        assert run.sequential["stop_reason"] == "max_cost"
        assert run.sequential["max_cost"] == 1.0
        assert run.sequential["checked_at"] == report.checked_at
        assert run.sequential["decision"] is None
        assert run.sequential["metrics"][0]["low"] == exact.low
        paid = s.scalar(select(func.sum(Result.cost_usd)).where(Result.run_id == run.id))
        assert paid == pytest.approx(report.cost_usd)


def test_a_verdict_inside_the_cost_limit_stops_the_run_first(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    base = baseline(sessions, accuracy=0.9)
    broken = config("broken", accuracy=0.4, latency_ms=3, options={"seed": 5})
    report = asyncio.run(gate_run(priced_runner(sessions), base, broken, max_cost=4.0))
    assert report.decision == "fail"
    assert report.stop_reason == "decided"
    assert report.checked_at == report.decided_at
    assert report.cost_usd < 4.0 - 4 * CASE_COST
    # The limit only stops a run; it never changes a verdict reached before it.
    free = asyncio.run(
        gate_run(runner(sessions), base, config("broken2", accuracy=0.4, options={"seed": 5}))
    )
    assert free.decided_at == report.decided_at
    assert free.metrics == report.metrics
    assert free.stop_reason == "decided"
    assert free.max_cost is None


def test_a_run_that_reads_every_case_stops_at_the_end(
    sessions: sessionmaker[Session], dataset: str
) -> None:
    base = baseline(sessions, accuracy=0.8)
    report = asyncio.run(
        gate_run(
            priced_runner(sessions),
            base,
            config("same", accuracy=0.8, wrong_answer="no idea"),
            max_cost=100.0,
        )
    )
    assert report.status == "completed"
    assert report.stop_reason == "end"
    assert report.decision == "pass"
    assert report.cost_usd == pytest.approx(N_CASES * CASE_COST)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_a_cost_limit_must_be_a_positive_amount(
    sessions: sessionmaker[Session], dataset: str, bad: float
) -> None:
    base = baseline(sessions, accuracy=0.8)
    with sessions() as s:
        runs_before = s.scalar(select(func.count()).select_from(Run))
    with pytest.raises(InvalidInputError, match="max_cost"):
        asyncio.run(gate_run(runner(sessions), base, config("c", accuracy=0.5), max_cost=bad))
    with sessions() as s:
        assert s.scalar(select(func.count()).select_from(Run)) == runs_before


# The CLI --------------------------------------------------------------------------


def cli(db: str, *args: str) -> tuple[int, str]:
    out = io.StringIO()
    return main(["--database-url", db, *args], out=out), out.getvalue()


def test_cli_gate_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "EVALKIT_DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    data = tmp_path / "qa.jsonl"
    data.write_text("".join(c.canonical() + "\n" for c in cases()))
    assert cli(db, "dataset", "import", "qa", str(data))[0] == 0

    def write(name: str, accuracy: float, latency: float = 0) -> Path:
        path = tmp_path / f"{name}.toml"
        path.write_text(
            f'label = "{name}"\n[dataset]\nname = "qa"\n'
            f'[target]\ntype = "fake"\naccuracy = {accuracy}\nlatency_ms = {latency}\n'
            '[options]\nconcurrency = 4\n[[scorers]]\ntype = "exact"\n'
        )
        return path

    assert cli(db, "run", str(write("base", 0.9)))[0] == 0
    code, text = cli(db, "gate-run", "label:base", str(write("broken", 0.4, 3)))
    assert code == 1, text
    assert "stopped_early" in text.splitlines()[0]
    assert "checked every 20 cases in random order" in text
    row = next(line for line in text.splitlines() if line.startswith("exact"))
    assert row.endswith("worse")
    assert "95% CS" in text
    assert "decided after" in text
    assert "not run, about $" in text
    assert "FAIL: exact" in text
    candidate = text.split()[3]
    shown = cli(db, "show", candidate)[1]
    assert "stopped_early" in shown
    assert "sequential gate against" in shown
    assert "fail after" in shown

    code, raw = cli(
        db, "gate-run", "label:base", str(write("same", 0.9)), "--batch", "50", "--json"
    )
    assert code == 0, raw
    body = json.loads(raw)
    assert body["decision"] == "pass"
    assert body["status"] == "completed"
    assert body["looks"] == N_CASES // 50
    assert body["metrics"][0]["verdict"] == "no detectable change"
    code, text = cli(db, "gate-run", "label:base", str(write("same2", 0.9)), "--label", "x")
    assert code == 0
    assert "PASS: no regression (no detectable change)" in text
    code, _ = cli(db, "gate-run", "label:base", str(write("bad", 0.9)), "--metric", "nope")
    assert code == 2
    code, _ = cli(db, "gate-run", "label:missing", str(write("bad2", 0.9)))
    assert code == 2
    code, _ = cli(db, "gate-run", "label:base", str(write("bad3", 0.9)), "--max-cost", "0")
    assert code == 2


def test_cli_gate_run_with_a_cost_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "EVALKIT_DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    data = tmp_path / "qa.jsonl"
    data.write_text("".join(c.canonical() + "\n" for c in cases()))
    assert cli(db, "dataset", "import", "qa", str(data))[0] == 0
    base = tmp_path / "base.toml"
    base.write_text(
        'label = "base"\n[dataset]\nname = "qa"\n[target]\ntype = "fake"\naccuracy = 0.8\n'
        '[[scorers]]\ntype = "exact"\n'
    )
    assert cli(db, "run", str(base))[0] == 0
    plain = FakeTarget.generate

    async def priced(self: FakeTarget, case: Case) -> Generation:
        g = await plain(self, case)
        return replace(g, usage=replace(g.usage, cost_usd=CASE_COST))

    monkeypatch.setattr(FakeTarget, "generate", priced)

    def write(name: str) -> Path:
        # The base's answers in other words: no difference, so no verdict.
        path = tmp_path / f"{name}.toml"
        path.write_text(
            f'label = "{name}"\n[dataset]\nname = "qa"\n[target]\ntype = "fake"\n'
            f'accuracy = 0.8\nwrong_answer = "{name} has no idea"\nlatency_ms = 2\n'
            '[options]\nconcurrency = 4\n[[scorers]]\ntype = "exact"\n'
        )
        return path

    same = write("same")
    code, text = cli(db, "gate-run", "label:base", str(same), "--max-cost", "0.5")
    assert code == 3, text
    assert "stopped at the cost limit of $0.5000; intervals after" in text
    assert "UNDECIDED: the cost limit was reached before a verdict" in text
    assert "more to run them" in text
    row = next(line for line in text.splitlines() if line.startswith("exact"))
    assert row.endswith("no detectable change")
    candidate = text.split()[3]
    shown = cli(db, "show", candidate)[1]
    assert "undecided at the cost limit of $0.5000 after" in shown
    code, raw = cli(
        db, "gate-run", "label:base", str(write("other")), "--max-cost", "0.5", "--json"
    )
    assert code == 3
    body = json.loads(raw)
    assert body["stop_reason"] == "max_cost"
    assert body["cost_usd"] <= 0.5 + 1e-9
    assert body["metrics"][0]["n"] == body["checked_at"]


def test_report_fields_are_what_is_stored() -> None:
    from evalkit.gate_run import record

    report = GateRunReport(
        baseline="b",
        candidate="c",
        status="stopped_early",
        alpha=0.05,
        min_effect=0.0,
        batch=20,
        confidence=0.95,
        decision="fail",
        decided_at=120,
        cases_total=400,
        executed=124,
        skipped=276,
        cost_usd=1.24,
        saved_cost_usd=2.76,
        looks=6,
        metrics=[],
    )
    stored = record(report)
    assert stored["saved_cost_usd"] == 2.76
    assert stored["decided_at"] == 120
    assert not report.passed
    assert report.regressions == []
