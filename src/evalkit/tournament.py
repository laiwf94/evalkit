"""Tournaments: rank several completed runs with as few judge calls as possible.

Comparing N candidates with ``evalkit compare`` takes N(N-1)/2 paired
comparisons, each scoring every case. A tournament instead asks a pairwise
judge which of two outputs for one case is better, chooses the next pairs to
ask about from what is still uncertain, and stops as soon as the order is
clear or a comparison budget runs out.

The model. Bradley-Terry: candidate i has a strength p_i = exp(theta_i), and
the chance that i beats j on a random case is p_i / (p_i + p_j), the logistic
function of theta_i - theta_j. Each comparison is the judge's verdict in both
orders (``LLMJudge.compare``), so its outcome for i is 1, 0.75, 0.5, 0.25 or 0;
it counts as that many wins for i and the rest for j, the usual treatment of
ties as half a win each.

The fit. Hunter's minorise-maximise iteration (*MM algorithms for generalized
Bradley-Terry models*, Annals of Statistics 2004):

    p_i <- W_i / sum_j n_ij / (p_i + p_j)

where W_i is i's wins and n_ij the games between i and j. Each step increases
the likelihood, and the strengths are rescaled to a geometric mean of 1
(theta sums to zero). Every pair also gets one virtual game, split as a tie
(``PRIOR_GAMES``): without it a candidate that has won every game has an
infinite strength and the maximum likelihood does not exist, and with it the
fit is unique from the first comparison on. One game among hundreds moves the
estimates very little. Each fit starts from the previous one, so a batch of
new results needs a few iterations, not thousands.

The uncertainty. The Fisher information of theta is the Laplacian of the
comparison graph weighted by n_ij pi_ij (1 - pi_ij); its pseudo-inverse is the
covariance of theta under the sum-to-zero constraint, and the variance of a
difference theta_i - theta_j is C_ii + C_jj - 2 C_ij (gauge-free). These are
Wald intervals: approximate, and computed on adaptively collected data.

The choice of pairs. A pair's order is uncertain when |theta_i - theta_j| is
small against its standard error; ``Phi(-z)`` is the chance the current order
of the two is wrong under the normal approximation. Each batch takes the
pairs not yet separated, most uncertain first, and deals its comparisons out
round-robin: one to each such pair in that order, then a second to each, and
so on until the batch is full. A pair of truly equal candidates is never
separated, so this keeps it to its share of each batch rather than the whole
budget while other pairs are still open; once it is the only open pair, it
gets whole batches until the budget ends. Ties in that chance are broken by
fewer games, then by a random key drawn from the seed. Every pair walks
through the cases in its own random order (one permutation of the cases,
started at a random offset for each pair), so a pair never sees the same case
twice and different pairs mostly see different cases at the same time.

The stop. The order is settled when every pair of neighbours in the current
ranking is separated: |theta_i - theta_j| / se >= z at 1 - alpha / (2 (N - 1))
(two-sided, Bonferroni over the N - 1 neighbours). Otherwise the tournament
stops when the budget of comparisons is spent, or when the pairs still
unseparated have no cases left (``exhausted``), or when the next batch could
take the judge's cost past a limit (``max_cost``). Equal candidates are never
separated; the standings then say which neighbours are not, and the budget
bounds the cost. Because the intervals are approximate and are looked at
after every batch, the procedure's accuracy is checked by simulation
(``tests/test_tournament.py``) rather than claimed from theory.

The cost limit. Nothing is known about a comparison's cost until one has been
paid, so with a limit comparisons are judged one at a time until one costs
something (verdicts from the cache and identical answers are free). After
that each batch is cut to what is left of the limit divided by the dearest
comparison so far, and the tournament stops when not even one fits. The limit
is therefore passed only by a comparison dearer than every one before it.
The standings, intervals and neighbour gaps at the stop are the ones stored
and reported: what the money bought.

Cases count only where both candidates have an output: a case one run failed
on is not a comparison of the two systems' answers.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import secrets
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit.datasets import Case, load_cases
from evalkit.db.models import Dataset, Result, Run, Tournament, utcnow
from evalkit.errors import InvalidInputError, NotFoundError, PreconditionError
from evalkit.scorers.judge import Judgement, LLMJudge

FloatArray = npt.NDArray[np.float64]
StopReason = Literal["settled", "budget", "exhausted", "max_cost"]

DEFAULT_ALPHA = 0.05
DEFAULT_BUDGET = 500
DEFAULT_BATCH = 8
MAX_CANDIDATES = 32
MAX_BUDGET = 20_000
MAX_BATCH = 256
MAX_LABEL = 128
# One virtual game between every pair, split as a tie.
PRIOR_GAMES = 1.0
_NORMAL = NormalDist()


# The model ---------------------------------------------------------------------------


def fit_bradley_terry(
    points: FloatArray,
    *,
    prior: float = PRIOR_GAMES,
    start: FloatArray | None = None,
    tol: float = 1e-9,
    max_iter: int = 10_000,
) -> FloatArray:
    """Log-strengths (summing to zero) fitted by minorise-maximise.

    ``points[i, j]`` is what i scored against j (a win 1, a tie 0.5 to each);
    ``prior`` virtual games are added between every pair, half to each side.

    Hunter's MM step converges linearly, slowly when strengths are far apart,
    so it is accelerated with SQUAREM (Varadhan and Roland, *Simple and
    globally convergent methods for accelerating the convergence of any EM
    algorithm*, Scand. J. Statistics 2008, scheme S3): two MM steps give a
    direction, a step along it is taken and followed by one more MM step, and
    the result is kept only if its likelihood is at least that of the two
    plain steps. Each of the ``max_iter`` cycles therefore increases the
    likelihood at least as much as two MM steps do."""
    n = points.shape[0]
    if points.shape != (n, n) or n < 2:
        raise ValueError("points must be a square matrix of at least two candidates")
    if prior <= 0:
        raise ValueError("prior must be positive, or the fit may not exist")
    off = 1.0 - np.eye(n)
    wins_matrix = points * off + prior / 2 * off
    games = wins_matrix + wins_matrix.T
    log_wins = np.log(wins_matrix.sum(axis=1))

    def step(theta: FloatArray) -> FloatArray:
        p = np.exp(theta)
        new = log_wins - np.log((games / (p[:, None] + p)).sum(axis=1))
        centred: FloatArray = new - new.sum() / n
        return centred

    def log_likelihood(theta: FloatArray) -> float:
        return -float((wins_matrix * np.logaddexp(0.0, theta[None, :] - theta[:, None])).sum())

    theta = np.zeros(n) if start is None else np.asarray(start, dtype=np.float64).copy()
    theta -= theta.mean()
    for _ in range(max_iter):
        one = step(theta)
        two = step(one)
        r = one - theta
        v = two - one - r
        r_norm, v_norm = math.sqrt(float(r @ r)), math.sqrt(float(v @ v))
        new = two
        if v_norm > 0:
            # alpha <= -1; alpha = -1 gives back the two plain steps.
            alpha = min(-r_norm / v_norm, -1.0)
            jump = step(theta - 2 * alpha * r + alpha * alpha * v)
            if np.all(np.isfinite(jump)) and log_likelihood(jump) >= log_likelihood(two):
                new = jump
        done = float(np.abs(new - theta).max()) < tol
        theta = new
        if done:
            break
    return theta


def games_matrix(points: FloatArray, prior: float = PRIOR_GAMES) -> FloatArray:
    n = points.shape[0]
    off = 1.0 - np.eye(n)
    return (points + points.T) * off + prior * off


def covariance(theta: FloatArray, games: FloatArray) -> FloatArray:
    """Covariance of the sum-to-zero log-strengths: the pseudo-inverse of the
    Fisher information, a Laplacian weighted by n_ij pi_ij (1 - pi_ij)."""
    diff = theta[:, None] - theta[None, :]
    pi = 1.0 / (1.0 + np.exp(-diff))
    w = games * pi * (1.0 - pi)
    np.fill_diagonal(w, 0.0)
    laplacian = np.diag(w.sum(axis=1)) - w
    cov: FloatArray = np.linalg.pinv(laplacian, hermitian=True)
    return cov


def difference_se(cov: FloatArray) -> FloatArray:
    """The standard error of theta_i - theta_j for every pair."""
    d = np.diag(cov)
    var = d[:, None] + d[None, :] - 2.0 * cov
    return np.sqrt(np.maximum(var, 0.0))


def separation_z(alpha: float, candidates: int) -> float:
    """The z a pair of neighbours must reach: two-sided, Bonferroni over N - 1."""
    return _NORMAL.inv_cdf(1 - alpha / (2 * (candidates - 1)))


def ranking(theta: FloatArray) -> list[int]:
    """Candidates from strongest to weakest; equal strengths keep index order."""
    return sorted(range(len(theta)), key=lambda i: (-float(theta[i]), i))


# The tournament ----------------------------------------------------------------------


@dataclass(frozen=True)
class Match:
    """One comparison to make: candidate ``a`` against ``b`` on one case."""

    a: int
    b: int
    case: int  # index into the tournament's case list


@dataclass(frozen=True)
class Standing:
    rank: int
    candidate: int
    strength: float  # log-strength theta, the candidates' thetas summing to zero
    se: float
    low: float  # theta's (1 - alpha) Wald interval
    high: float
    games: int  # real comparisons, void ones excluded
    points: float  # wins, ties counted as half
    win_rate: float | None


@dataclass(frozen=True)
class Gap:
    """Two neighbours of the ranking and whether the comparisons separate them."""

    above: int
    below: int
    difference: float  # theta_above - theta_below
    se: float
    z: float
    # The fitted chance that ``above`` beats ``below`` on a random case.
    win_probability: float
    separated: bool


class Engine:
    """The tournament without any I/O: which comparisons to make next, what they
    gave, and the standings. Deterministic for a seed and a sequence of outcomes."""

    def __init__(
        self,
        candidates: int,
        available: npt.NDArray[np.bool_],
        *,
        alpha: float = DEFAULT_ALPHA,
        budget: int = DEFAULT_BUDGET,
        batch: int = DEFAULT_BATCH,
        seed: int = 0,
    ) -> None:
        """``available[i, c]`` says whether candidate i has an output for case c."""
        check_settings(candidates, alpha=alpha, budget=budget, batch=batch)
        if available.shape[0] != candidates or available.ndim != 2:
            raise ValueError("available must have one row per candidate")
        self.n = candidates
        self.available = available
        self.cases = available.shape[1]
        self.alpha = alpha
        self.budget = budget
        self.batch = batch
        self.z = separation_z(alpha, candidates)
        rng = np.random.default_rng(seed)
        self._order = rng.permutation(self.cases).astype(np.int64)
        pairs = [(i, j) for i in range(candidates) for j in range(i + 1, candidates)]
        offsets = rng.integers(0, max(1, self.cases), size=len(pairs)).tolist()
        tiebreak = rng.permutation(len(pairs)).tolist()
        self._offset = dict(zip(pairs, offsets, strict=True))
        self._tiebreak = dict(zip(pairs, tiebreak, strict=True))
        self._used = dict.fromkeys(pairs, 0)  # positions of the pair's case order walked
        self._exhausted: set[tuple[int, int]] = set()
        self.points = np.zeros((candidates, candidates))
        self.played = np.zeros((candidates, candidates), dtype=np.int64)
        self.comparisons = 0
        self.void = 0
        self.stop_reason: StopReason | None = None
        self.theta = np.zeros(candidates)
        self._refit()

    def _refit(self) -> None:
        self.theta = fit_bradley_terry(self.points, start=self.theta)
        self.cov = covariance(self.theta, games_matrix(self.points))
        self.se = difference_se(self.cov)

    def _z(self, i: int, j: int) -> float:
        # The prior gives every pair information, so se is never zero.
        return abs(float(self.theta[i] - self.theta[j])) / float(self.se[i, j])

    def gaps(self) -> list[Gap]:
        order = ranking(self.theta)
        out = []
        for above, below in itertools.pairwise(order):
            diff = float(self.theta[above] - self.theta[below])
            z = self._z(above, below)
            out.append(
                Gap(
                    above=above,
                    below=below,
                    difference=diff,
                    se=float(self.se[above, below]),
                    z=z,
                    win_probability=1.0 / (1.0 + math.exp(-diff)),
                    separated=z >= self.z,
                )
            )
        return out

    @property
    def settled(self) -> bool:
        return all(g.separated for g in self.gaps())

    def standings(self) -> list[Standing]:
        z = _NORMAL.inv_cdf(1 - self.alpha / 2)
        out = []
        for rank, i in enumerate(ranking(self.theta), start=1):
            games = int(self.played[i].sum())
            points = float(self.points[i].sum())
            se = math.sqrt(max(float(self.cov[i, i]), 0.0))
            theta = float(self.theta[i])
            out.append(
                Standing(
                    rank=rank,
                    candidate=i,
                    strength=theta,
                    se=se,
                    low=theta - z * se,
                    high=theta + z * se,
                    games=games,
                    points=points,
                    win_rate=points / games if games else None,
                )
            )
        return out

    def _next_case(self, pair: tuple[int, int]) -> int | None:
        """The pair's next case in its own order on which both have an output."""
        i, j = pair
        offset = self._offset[pair]
        while self._used[pair] < self.cases:
            pos = (offset + self._used[pair]) % self.cases
            self._used[pair] += 1
            case = int(self._order[pos])
            if self.available[i, case] and self.available[j, case]:
                return case
        self._exhausted.add(pair)
        return None

    def next_batch(self, affordable: int | None = None) -> list[Match]:
        """The next comparisons to make, at most ``affordable`` of them (what a
        cost limit leaves room for), or [] once the tournament has stopped."""
        if self.stop_reason is not None:
            return []
        if self.settled:
            self.stop_reason = "settled"
            return []
        room = self.budget - self.comparisons
        if room <= 0:
            self.stop_reason = "budget"
            return []
        if affordable is not None:
            if affordable <= 0:
                self.stop_reason = "max_cost"
                return []
            room = min(room, affordable)
        wanted = []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if (i, j) in self._exhausted:
                    continue
                z = self._z(i, j)
                if z >= self.z:
                    continue
                wrong = _NORMAL.cdf(-z)
                wanted.append((-wrong, int(self.played[i, j]), self._tiebreak[(i, j)], (i, j)))
        wanted.sort()
        pairs = [pair for *_, pair in wanted]
        limit = min(room, self.batch)
        matches: list[Match] = []
        # Deal the batch round-robin over the open pairs, most uncertain first.
        while pairs and len(matches) < limit:
            for pair in list(pairs):
                if len(matches) == limit:
                    break
                case = self._next_case(pair)
                if case is None:
                    pairs.remove(pair)
                else:
                    matches.append(Match(pair[0], pair[1], case))
        if not matches:
            self.stop_reason = "exhausted"
        return matches

    def record(self, results: Sequence[tuple[Match, float | None]]) -> None:
        """What a batch gave: each match with ``a``'s outcome in [0, 1], or None
        when the judge could not decide (void; it still counts against the budget)."""
        for match, value in results:
            self.comparisons += 1
            if value is None:
                self.void += 1
                continue
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"an outcome must lie in [0, 1], got {value!r}")
            self.points[match.a, match.b] += value
            self.points[match.b, match.a] += 1.0 - value
            self.played[match.a, match.b] += 1
            self.played[match.b, match.a] += 1
        self._refit()

    def run(self, outcome: Callable[[Match], float | None]) -> StopReason:
        """Play to the end with a synchronous ``outcome`` (simulations and tests)."""
        while batch := self.next_batch():
            self.record([(m, outcome(m)) for m in batch])
        assert self.stop_reason is not None  # noqa: S101 - next_batch sets it before []
        return self.stop_reason


def affordable(max_cost: float, spent: float, dearest: float) -> int:
    """How many more comparisons a cost limit leaves room for: what is left at
    the dearest comparison's cost, or one at a time while nothing has cost
    anything yet."""
    left = max_cost - spent
    if left <= 0:
        return 0
    if dearest <= 0:
        return 1
    return math.floor(left / dearest)


def check_max_cost(max_cost: float | None) -> None:
    if max_cost is not None and not (math.isfinite(max_cost) and max_cost > 0):
        raise InvalidInputError("max_cost must be a positive number of USD")


def check_settings(candidates: int, *, alpha: float, budget: int, batch: int) -> None:
    if not 2 <= candidates <= MAX_CANDIDATES:
        raise InvalidInputError(
            f"a tournament needs 2 to {MAX_CANDIDATES} candidates, got {candidates}"
        )
    if not 0 < alpha < 1:
        raise InvalidInputError("alpha must be between 0 and 1")
    if not 1 <= budget <= MAX_BUDGET:
        raise InvalidInputError(f"budget must be 1 to {MAX_BUDGET} comparisons")
    if not 1 <= batch <= MAX_BATCH:
        raise InvalidInputError(f"batch must be 1 to {MAX_BATCH} comparisons")


# Running one over stored runs --------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    run_id: str
    label: str
    cases: int  # cases with an output


@dataclass(frozen=True)
class TournamentReport:
    id: str
    label: str
    dataset: str
    dataset_version: int
    status: str  # running, completed or interrupted
    stop_reason: str | None
    judge: dict[str, Any]
    alpha: float
    budget: int
    batch: int
    seed: int
    max_cost: float | None
    candidates: list[Candidate]
    comparisons: int
    void: int
    cost_usd: float
    standings: list[Standing]
    gaps: list[Gap]
    separation_z: float

    @property
    def order(self) -> list[str]:
        return [self.candidates[s.candidate].run_id for s in self.standings]


@dataclass(frozen=True)
class _Field:
    dataset: Dataset
    runs: list[Run]
    cases: list[Case]
    outputs: list[dict[str, str]]


def _load(session: Session, run_ids: Sequence[str]) -> _Field:
    if len(set(run_ids)) != len(run_ids):
        raise InvalidInputError("a run takes part in a tournament once")
    runs = []
    for run_id in run_ids:
        run = session.get(Run, run_id)
        if run is None:
            raise NotFoundError(f"run {run_id} not found")
        if run.status != "completed":
            raise PreconditionError(f"run {run.id} is {run.status}, not completed")
        if int(run.options.get("samples", 1)) != 1:
            raise PreconditionError(
                f"run {run.id} has {run.options['samples']} samples per case; a tournament "
                "compares one output per case"
            )
        runs.append(run)
    datasets = [session.get_one(Dataset, r.dataset_id) for r in runs]
    first = datasets[0]
    for run, ds in zip(runs, datasets, strict=True):
        if ds.content_hash != first.content_hash:
            raise PreconditionError(
                f"run {runs[0].id} ran on {first.name} v{first.version} and run {run.id} on "
                f"{ds.name} v{ds.version}: a tournament compares outputs for the same cases"
            )
    cases = load_cases(session, first)
    outputs = []
    for run in runs:
        rows = session.execute(
            select(Result.case_id, Result.output).where(
                Result.run_id == run.id,
                Result.sample == 0,
                Result.status == "ok",
                Result.output.is_not(None),
            )
        )
        outputs.append({str(c): str(o) for c, o in rows})
    return _Field(first, runs, cases, outputs)


async def run_tournament(
    sessions: sessionmaker[Session],
    judge: LLMJudge,
    run_ids: Sequence[str],
    *,
    label: str = "",
    alpha: float = DEFAULT_ALPHA,
    budget: int = DEFAULT_BUDGET,
    batch: int = DEFAULT_BATCH,
    seed: int | None = None,
    max_cost: float | None = None,
) -> TournamentReport:
    """Rank the completed runs ``run_ids`` with ``judge`` (a pairwise judge),
    storing the tournament after every batch, and stopping before the judge's
    cost could pass ``max_cost`` USD."""
    check_settings(len(run_ids), alpha=alpha, budget=budget, batch=batch)
    _check_request(judge, label, max_cost)
    seed = secrets.randbits(63) if seed is None else seed
    with sessions() as session:
        f = _load(session, run_ids)
        available = np.array(
            [[c.id in out for c in f.cases] for out in f.outputs], dtype=np.bool_
        ).reshape(len(f.runs), len(f.cases))
        if not any(
            bool(np.any(available[i] & available[j]))
            for i in range(len(f.runs))
            for j in range(i + 1, len(f.runs))
        ):
            raise PreconditionError("no two of the runs have an output for the same case")
        row = Tournament(
            id=uuid.uuid4().hex,
            label=label,
            dataset_id=f.dataset.id,
            run_ids=list(run_ids),
            judge=judge.identity(),
            settings={
                "alpha": alpha,
                "budget": budget,
                "batch": batch,
                "seed": seed,
                "max_cost": max_cost,
            },
            status="running",
            comparisons=0,
            void=0,
            cost_usd=0.0,
            matches=[],
        )
        session.add(row)
        session.commit()
        tid = row.id
        candidates = [
            Candidate(r.id, r.label, len(out)) for r, out in zip(f.runs, f.outputs, strict=True)
        ]
        meta = (f.dataset.name, f.dataset.version)
    engine = Engine(len(run_ids), available, alpha=alpha, budget=budget, batch=batch, seed=seed)
    stored: list[list[Any]] = []
    cost = 0.0
    dearest = 0.0

    async def play(m: Match) -> Judgement:
        case = f.cases[m.case]
        a, b = f.outputs[m.a][case.id], f.outputs[m.b][case.id]
        if a == b:
            # The same answer from both: a tie, without asking the judge.
            return Judgement(0.5, "tie", "identical outputs")
        return await judge.compare(case, a, b)

    def save(status: str) -> None:
        with sessions() as session:
            t = session.get_one(Tournament, tid)
            t.status = status
            t.stop_reason = engine.stop_reason if status == "completed" else None
            t.comparisons = engine.comparisons
            t.void = engine.void
            t.cost_usd = cost
            t.matches = list(stored)
            t.standings = _standings_record(engine)
            if status != "running":
                t.finished_at = utcnow()
            session.commit()

    try:
        while matches := engine.next_batch(
            None if max_cost is None else affordable(max_cost, cost, dearest)
        ):
            verdicts = await asyncio.gather(*(play(m) for m in matches))
            engine.record([(m, v.value) for m, v in zip(matches, verdicts, strict=True)])
            for m, v in zip(matches, verdicts, strict=True):
                cost += v.cost_usd
                dearest = max(dearest, v.cost_usd)
                stored.append([m.a, m.b, f.cases[m.case].id, v.value])
            save("running")
    except BaseException:
        save("interrupted")
        raise
    save("completed")
    return TournamentReport(
        id=tid,
        label=label,
        dataset=meta[0],
        dataset_version=meta[1],
        status="completed",
        stop_reason=engine.stop_reason,
        judge=judge.identity(),
        alpha=alpha,
        budget=budget,
        batch=batch,
        seed=seed,
        max_cost=max_cost,
        candidates=candidates,
        comparisons=engine.comparisons,
        void=engine.void,
        cost_usd=cost,
        standings=engine.standings(),
        gaps=engine.gaps(),
        separation_z=engine.z,
    )


def _check_request(judge: LLMJudge, label: str, max_cost: float | None) -> None:
    check_max_cost(max_cost)
    if judge.mode != "pairwise":
        raise InvalidInputError('a tournament needs a pairwise judge: set mode = "pairwise"')
    if len(label) > MAX_LABEL:
        raise InvalidInputError(f"label must be at most {MAX_LABEL} characters")


def _standings_record(engine: Engine) -> dict[str, Any]:
    return {
        "standings": [asdict(s) for s in engine.standings()],
        "gaps": [asdict(g) for g in engine.gaps()],
        "separation_z": engine.z,
    }


def get_tournament(session: Session, tournament_id: str) -> TournamentReport:
    """A stored tournament, as it stood after its last batch."""
    t = session.get(Tournament, tournament_id)
    if t is None:
        raise NotFoundError(f"tournament {tournament_id} not found")
    ds = session.get_one(Dataset, t.dataset_id)
    outputs = []
    for run_id in t.run_ids:
        run = session.get(Run, run_id)
        count = session.scalar(
            select(func.count()).where(
                Result.run_id == run_id,
                Result.sample == 0,
                Result.status == "ok",
                Result.output.is_not(None),
            )
        )
        outputs.append(Candidate(run_id, run.label if run else "", int(count or 0)))
    record = t.standings or {"standings": [], "gaps": [], "separation_z": 0.0}
    gaps = [Gap(**g) for g in record["gaps"]]
    return TournamentReport(
        id=t.id,
        label=t.label,
        dataset=ds.name,
        dataset_version=ds.version,
        status=t.status,
        stop_reason=t.stop_reason,
        judge=dict(t.judge),
        alpha=float(t.settings["alpha"]),
        budget=int(t.settings["budget"]),
        batch=int(t.settings["batch"]),
        seed=int(t.settings["seed"]),
        max_cost=_optional_float(t.settings.get("max_cost")),
        candidates=outputs,
        comparisons=t.comparisons,
        void=t.void,
        cost_usd=t.cost_usd,
        standings=[Standing(**s) for s in record["standings"]],
        gaps=gaps,
        separation_z=float(record["separation_z"]),
    )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def replay(t: Tournament) -> Engine:
    """An engine fed a stored tournament's comparisons: the standings they give,
    recomputed from scratch. The fit's maximum is unique, so these equal the
    stored standings whatever batches the comparisons arrived in."""
    n = len(t.run_ids)
    seen = {str(m[2]) for m in t.matches}
    index = {c: k for k, c in enumerate(sorted(seen))}
    available = np.ones((n, max(1, len(index))), dtype=np.bool_)
    s = t.settings
    engine = Engine(
        n,
        available,
        alpha=float(s["alpha"]),
        budget=int(s["budget"]),
        batch=int(s["batch"]),
        seed=int(s["seed"]),
    )
    engine.record(
        [
            (Match(int(a), int(b), index[str(c)]), None if v is None else float(v))
            for a, b, c, v in t.matches
        ]
    )
    return engine
