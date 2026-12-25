"""Project selection end to end: sessions take their project from the work in
progress, the API from the Evalkit-Project header, the CLI from --project or
EVALKIT_PROJECT, and the worker's loops (run queue, online scoring, drift,
alerts, cache sweeps) find work in every project and handle each item in its
own."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

import evalkit_trace as et
from evalkit import cache, metrics, projects
from evalkit.alerts import add_silence
from evalkit.api import create_app
from evalkit.cli import main
from evalkit.config import Settings
from evalkit.db import make_session_factory
from evalkit.db.models import (
    Alert,
    CachedResponse,
    DriftMonitor,
    OnlineScore,
    TraceSpan,
)
from evalkit.db.scoped import (
    ALL_PROJECTS,
    ProjectScopeError,
    current_scope,
    ensure_project,
    project_of,
    scope_of,
    using,
)
from evalkit.errors import ConflictError, InvalidInputError, NotFoundError
from evalkit.projects import create_project, list_projects, resolve
from tests.fake_anthropic import FakeAnthropic
from tests.otlp_payloads import NOW, chat_span, export, traffic
from tests.test_alerts import Clock as DriftClock
from tests.test_alerts import Receiver
from tests.test_cache import entry, put
from tests.test_drift import at_hour, config, dispatcher, score_traffic, watcher
from tests.test_online import Clock as OnlineClock
from tests.test_online import evaluator, ingest, scorer, verdict

TOKEN = "test-token-0123456789"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
B = {**AUTH, "Evalkit-Project": "team-b"}
CASES = "\n".join(
    json.dumps({"id": f"c{i:02d}", "input": {"q": str(i)}, "expected": str(i)}) for i in range(12)
)
CASES_B = "\n".join(
    json.dumps({"id": f"b{i}", "input": {"q": str(i)}, "expected": str(i)}) for i in range(3)
)


@pytest.fixture
def team_b(sessions: sessionmaker[Session]) -> str:
    with sessions() as s:
        create_project(s, "team-b", "Team B")
        s.commit()
    return "team-b"


# Choosing a project ------------------------------------------------------------


def test_sessions_take_their_project_from_the_work_in_progress(engine: Engine, team_b: str) -> None:
    sessions = make_session_factory(engine)
    with sessions() as s:
        assert project_of(s) == "default"
    with using(team_b):
        assert current_scope() == team_b
        with sessions() as s:
            assert project_of(s) == team_b
        with using(ALL_PROJECTS), sessions() as s:
            assert scope_of(s) is ALL_PROJECTS
        assert current_scope() == team_b

        # Tasks and threads started inside inherit the project.
        def in_thread() -> str:
            with sessions() as s:
                return project_of(s)

        async def started() -> list[str]:
            task = asyncio.create_task(asyncio.to_thread(in_thread))
            return [await task, await asyncio.to_thread(in_thread)]

        assert asyncio.run(started()) == [team_b, team_b]
    assert current_scope() is None
    with sessions() as s:
        assert project_of(s) == "default"


def test_a_factory_without_a_default_refuses_work_outside_a_project(
    engine: Engine, team_b: str
) -> None:
    strict = make_session_factory(engine, None)
    with pytest.raises(ProjectScopeError, match="no project chosen"):
        strict()
    with using(team_b), strict() as s:
        assert project_of(s) == team_b
    with pytest.raises(ProjectScopeError, match="1 to 32"), using("x" * 33):
        pass
    # The explicit project of a fixed factory is its default.
    with make_session_factory(engine, team_b)() as s:
        assert project_of(s) == team_b


def test_projects_are_created_listed_and_resolved(sessions: sessionmaker[Session]) -> None:
    with sessions() as s:
        made = create_project(s, "team-b", "  ")
        assert (made.id, made.slug, made.name) == ("team-b", "team-b", "team-b")
        with pytest.raises(ConflictError, match="already exists"):
            create_project(s, "team-b")
        for bad in ("Team", "-b", "b-", "a" * 33, "a_b", ""):
            with pytest.raises(InvalidInputError, match="project slug"):
                create_project(s, bad)
        with pytest.raises(InvalidInputError, match="at most 128"):
            create_project(s, "long", "n" * 129)
        # A project whose id is not its slug resolves by either.
        ensure_project(s, "p0042", "team-c", "Team C")
        s.commit()
        assert resolve(s, "team-c") == resolve(s, "p0042") == "p0042"
        assert resolve(s, " team-b ") == "team-b"
        with pytest.raises(NotFoundError, match="project nope not found"):
            resolve(s, "nope")
        assert [p.slug for p in list_projects(s)] == ["default", "team-b", "team-c"]


def test_create_project_reports_a_race_as_a_conflict(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    with sessions() as s:
        create_project(s, "team-b")
        s.commit()
    # Another process created it after this one looked.
    monkeypatch.setattr(projects, "find_project", lambda session, ref: None)
    with sessions() as s:
        with pytest.raises(ConflictError, match="already exists"):
            create_project(s, "team-b")
        assert [p.slug for p in list_projects(s)] == ["default", "team-b"]


# The API -----------------------------------------------------------------------


@asynccontextmanager
async def serving(engine: Engine, tmp_path: Path) -> AsyncIterator[httpx2.AsyncClient]:
    """The app as ``evalkit serve`` builds it: sessions with no default project,
    an embedded worker, and an online evaluator."""
    online = tmp_path / "online.toml"
    online.write_text(
        "[online]\npoll_seconds = 0.05\n[[online.evaluators]]\nname = 'shipping'\n"
        "sample_rate = 1.0\ndaily_budget_usd = 1\n"
        "scorer = { type = 'regex', pattern = 'ships' }\n"
    )
    settings = Settings.from_env(
        {
            "EVALKIT_API_TOKENS": TOKEN,
            "EVALKIT_MAX_ACTIVE_RUNS": "2",
            "EVALKIT_WORKER_POLL_SECONDS": "0.05",
            "EVALKIT_ONLINE_FILE": str(online),
        }
    )
    app = create_app(
        settings, sessions=make_session_factory(engine, None), claude=FakeAnthropic().client()
    )
    app.state.services.traces.clock = lambda: NOW + 60
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        yield c


async def wait_done(c: httpx2.AsyncClient, run_id: str, headers: dict[str, str]) -> Any:
    for _ in range(1000):
        body = (await c.get(f"/v1/runs/{run_id}", headers=headers)).json()
        if body["status"] in ("completed", "failed"):
            return body
        await asyncio.sleep(0.01)
    raise AssertionError("the run did not finish")


def run_body(label: str) -> dict[str, Any]:
    return {
        "label": label,
        "dataset": {"name": "qa"},
        "target": {"type": "fake"},
        "scorers": [{"type": "exact"}],
    }


@pytest.mark.anyio
async def test_the_api_works_in_the_project_the_header_names(
    engine: Engine, tmp_path: Path, team_b: str
) -> None:
    async with serving(engine, tmp_path) as c:
        assert (await c.get("/healthz")).json() == {"status": "ok"}
        # The same dataset name in two projects holds different cases.
        assert (await c.post("/v1/datasets/qa", content=CASES, headers=AUTH)).status_code == 201
        assert (await c.post("/v1/datasets/qa", content=CASES_B, headers=B)).status_code == 201
        mine = (await c.get("/v1/datasets", headers=AUTH)).json()["datasets"]
        theirs = (await c.get("/v1/datasets", headers=B)).json()["datasets"]
        assert [(d["name"], d["case_count"]) for d in mine] == [("qa", 12)]
        assert [(d["name"], d["case_count"]) for d in theirs] == [("qa", 3)]

        # A run in each project, executed by the embedded worker in its own.
        a = (await c.post("/v1/runs", json=run_body("a"), headers=AUTH)).json()["run_id"]
        b = (await c.post("/v1/runs", json=run_body("b"), headers=B)).json()["run_id"]
        done_a, done_b = await wait_done(c, a, AUTH), await wait_done(c, b, B)
        assert (done_a["status"], done_a["cases_total"]) == ("completed", 12)
        assert (done_b["status"], done_b["cases_total"]) == ("completed", 3)
        results = (await c.get(f"/v1/runs/{b}/results", headers=B)).json()["results"]
        assert [r["case_id"] for r in results] == ["b0", "b1", "b2"]

        # Another project's ids are not found, for reads and writes alike.
        for method, path in (
            ("GET", f"/v1/runs/{b}"),
            ("GET", f"/v1/runs/{b}/results"),
            ("POST", f"/v1/runs/{b}/resume"),
            ("POST", f"/v1/runs/{b}/cancel"),
        ):
            r = await c.request(method, path, headers=AUTH)
            assert r.status_code == 404, path
        assert [r["run_id"] for r in (await c.get("/v1/runs", headers=AUTH)).json()["runs"]] == [a]
        compare = await c.post("/v1/compare", json={"baseline": a, "candidate": b}, headers=AUTH)
        assert compare.status_code == 404

        # The header is checked.
        unknown = await c.get("/v1/runs", headers={**AUTH, "Evalkit-Project": "nope"})
        assert unknown.status_code == 404
        assert unknown.json()["error"]["message"] == "project nope not found"
        long = await c.get("/v1/runs", headers={**AUTH, "Evalkit-Project": "x" * 65})
        assert long.status_code == 400
        listing = (await c.get("/v1/projects", headers=B)).json()
        assert listing["project"] == "team-b"
        assert [p["slug"] for p in listing["projects"]] == ["default", "team-b"]
        assert listing["projects"][1]["name"] == "Team B"
        assert (await c.get("/v1/projects", headers=AUTH)).json()["project"] == "default"

        # One trace id sent to both projects: two traces, each scored online in its own.
        body = json.dumps(export(chat_span(1, 1, answer="It ships tomorrow.")))
        json_type = {"Content-Type": "application/json"}
        for headers in (AUTH, B):
            r = await c.post("/v1/traces", content=body, headers={**headers, **json_type})
            assert r.status_code == 200
        with using(ALL_PROJECTS), make_session_factory(engine, None)() as s:
            for _ in range(250):
                scores = list(s.scalars(select(OnlineScore).order_by(OnlineScore.project_id)))
                if [o.state for o in scores] == ["scored", "scored"]:
                    break
                s.rollback()
                await asyncio.sleep(0.02)
            assert [(o.project_id, o.value) for o in scores] == [("default", 1.0), ("team-b", 1.0)]
            spans = list(s.scalars(select(TraceSpan).order_by(TraceSpan.project_id)))
            assert [(x.project_id, x.trace_id) for x in spans] == [
                ("default", spans[0].trace_id),
                ("team-b", spans[0].trace_id),
            ]


# The worker's loops ------------------------------------------------------------


def test_online_scoring_claims_every_project_and_pays_from_each(
    sessions: sessionmaker[Session], team_b: str
) -> None:
    # The same synthetic traffic, so the same trace ids, in two projects.
    ingest(sessions, (evaluator(),), *traffic(3, spans_per_trace=2, seed=1))
    with using(team_b):
        ingest(sessions, (evaluator(),), *traffic(3, spans_per_trace=2, seed=1))
    fake = FakeAnthropic()
    fake.default = lambda body: verdict(4)
    online = scorer(sessions, fake, clock=OnlineClock(NOW + 3600 + 42))

    # Inside one project, only that project's spans are claimed.
    with using(team_b):
        assert asyncio.run(online.run_once()) == 3
    # A worker's scope takes the rest, from every project, in one claim.
    with using(ALL_PROJECTS):
        assert asyncio.run(online.run_once()) == 3
        assert asyncio.run(online.run_once()) == 0
        with sessions() as s:
            rows = list(s.scalars(select(OnlineScore)))
    assert (
        sorted((r.project_id, r.state) for r in rows)
        == [
            ("default", "scored"),
        ]
        * 3
        + [("team-b", "scored")] * 3
    )
    # Each project paid for its own spans out of its own daily budget.
    for project in ("default", team_b):
        with using(project):
            spend = online.ledger.spend("helpful", 10.0)
        assert (spend.calls, spend.spent_micros) == (3, 2400)


@pytest.mark.anyio
async def test_drift_monitors_and_alerts_run_per_project(
    sessions: sessionmaker[Session], team_b: str
) -> None:
    score_traffic(sessions, range(48), 0.8, seed=1)
    with using(team_b):
        score_traffic(sessions, range(36), 0.8, seed=1)
        score_traffic(sessions, range(36, 48), 0.6, seed=2)  # the drop
    clock = DriftClock(at_hour(48) + timedelta(minutes=2))
    w = watcher(sessions, config(), clock)
    before = metrics.REGISTRY.get_sample_value(
        "evalkit_drift_windows_total",
        {"project": "team-b", "monitor": "helpful_drop", "status": "alarm"},
    )
    with using(ALL_PROJECTS):
        # Each project's monitor reads back 24 windows of its own traffic.
        assert await w.run_once() == {"helpful_drop": 48}
        with sessions() as s:
            monitors = {m.project_id: m.status for m in s.scalars(select(DriftMonitor))}
            alerts = list(s.scalars(select(Alert)))
    assert monitors == {"default": "ok", "team-b": "alarm"}
    assert [(a.project_id, a.monitor, a.state) for a in alerts] == [
        ("team-b", "helpful_drop", "firing")
    ]
    after = metrics.REGISTRY.get_sample_value(
        "evalkit_drift_windows_total",
        {"project": "team-b", "monitor": "helpful_drop", "status": "alarm"},
    )
    assert (after or 0) - (before or 0) > 0
    # Each project's statistics have their own series.
    for project in ("default", team_b):
        labels = {"project": project, "monitor": "helpful_drop", "side": "lo"}
        assert metrics.REGISTRY.get_sample_value("evalkit_drift_cusum", labels) is not None

    # A silence in the default project does not quiet team-b's alert.
    with sessions() as s:
        add_silence(s, "*", timedelta(days=1), "maintenance", datetime.fromtimestamp(clock(), UTC))
        s.commit()
    receiver = Receiver()
    dispatch = dispatcher(sessions, receiver, clock)
    with using(ALL_PROJECTS):
        assert await dispatch.run_once() == 1
    (request,) = receiver.requests
    body = json.loads(request.content)
    assert (body["type"], body["project"]) == ("alert.firing", "team-b")
    assert body["alert"]["id"] == alerts[0].id

    # Inside one project, a watcher sees only that project.
    clock.t = (at_hour(49) + timedelta(minutes=2)).timestamp()
    assert await w.run_once() == {"helpful_drop": 1}
    with using(team_b), sessions() as s:
        row = s.get(DriftMonitor, (team_b, "helpful_drop"))
        assert row is not None
        assert row.next_start.replace(tzinfo=UTC) == at_hour(48)


def test_cache_maintenance_works_across_projects_whatever_the_caller(
    sessions: sessionmaker[Session], team_b: str
) -> None:
    old = datetime(2026, 11, 1, tzinfo=UTC)
    put(sessions, entry("k-default"), now=old)
    with using(team_b):
        put(sessions, entry("k-team-b"), now=old)
        put(sessions, entry("k-new"), now=old + timedelta(days=40))
        done = cache.maintain(
            sessions,
            None,
            max_age=timedelta(days=30),
            max_bytes=None,
            grace=timedelta(0),
            now=old + timedelta(days=41),
        )
    assert done.sweep.removed == 2
    with using(ALL_PROJECTS), sessions() as s:
        assert [(r.project_id, r.key) for r in s.scalars(select(CachedResponse))] == [
            ("team-b", "k-new")
        ]


# The CLI -----------------------------------------------------------------------


def test_the_cli_works_in_the_project_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EVALKIT_PROJECT", raising=False)
    db = ["--database-url", f"sqlite:///{tmp_path / 'cli.db'}"]
    data = tmp_path / "qa.jsonl"
    data.write_text(CASES_B + "\n")

    def run(*argv: str) -> tuple[int, str]:
        out = io.StringIO()
        return main([*db, *argv], out=out), out.getvalue()

    assert run("project", "create", "team-b", "--name", "Team B") == (
        0,
        "created project team-b (Team B)\n",
    )
    assert run("project", "create", "team-b")[0] == 3
    assert run("project", "create", "Team_B")[0] == 2
    code, out = run("project", "list", "--json")
    assert code == 0
    assert [(p["slug"], p["name"]) for p in json.loads(out)] == [
        ("default", "Default"),
        ("team-b", "Team B"),
    ]
    code, out = run("project", "list")
    assert out.splitlines()[0].split() == ["slug", "created", "name"]
    assert "Team B" in out

    assert run("--project", "team-b", "dataset", "import", "qa", str(data)) == (
        0,
        "qa imported version 1 (3 cases)\n",
    )
    assert "qa" not in run("dataset", "list")[1]
    assert "qa" in run("--project", "team-b", "dataset", "list")[1]
    monkeypatch.setenv("EVALKIT_PROJECT", "team-b")
    assert "qa" in run("dataset", "list")[1]
    # --project wins over the environment.
    assert "qa" not in run("--project", "default", "dataset", "list")[1]
    assert run("--project", "nope", "dataset", "list")[0] == 2


# The trace SDK -----------------------------------------------------------------


def test_the_trace_sdk_sends_the_project_header() -> None:
    t = et.from_env(
        {"OTEL_EXPORTER_OTLP_ENDPOINT": "https://evalkit.example", "EVALKIT_PROJECT": " team-b "}
    )
    assert t.processor is not None
    assert isinstance(t.processor.exporter, et.OtlpHttpExporter)
    assert t.processor.exporter.headers["Evalkit-Project"] == "team-b"
    t.shutdown(1.0)
    configured = et.configure(
        "https://evalkit.example/v1/traces", project="team-c", env={}, delay=60
    )
    try:
        assert configured.processor is not None
        exporter = configured.processor.exporter
        assert isinstance(exporter, et.OtlpHttpExporter)
        assert exporter.headers["Evalkit-Project"] == "team-c"
    finally:
        et.configure(env={"OTEL_SDK_DISABLED": "true"})
