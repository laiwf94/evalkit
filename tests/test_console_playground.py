"""The console's playground (``evalkit.console.playground``): a registry prompt
edited in the browser, run on a sample next to the version its label points
at, watched as server-sent events, and promoted to a new version.

The model is the fake Claude of ``tests.test_prompts``: it answers ``aN`` to a
prompt that asks for one word and ``no idea`` to anything else, so version 1
("Answer briefly") gets every case wrong and the edit ("Answer in one word")
gets every case right, and each number on the pages is known exactly."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import authz
from evalkit.api import create_app
from evalkit.authz import Permission
from evalkit.config import Settings
from evalkit.console import ProjectView
from evalkit.console import playground as pg
from evalkit.datasets import get_dataset, import_dataset, load_cases, parse_jsonl
from evalkit.db.models import AuditEntry, Run
from evalkit.db.scoped import ALL_PROJECTS, using
from evalkit.errors import InvalidInputError, NotFoundError
from evalkit.pricing import PriceBook
from evalkit.prompts import get_prompt, labels_of, move_label, push_version, resolve
from evalkit.providers.registry import ProviderRegistry
from evalkit.report import summarize
from evalkit.runner import Runner
from evalkit.runspec import MAX_FILTER_CASES, CaseFilter, RunConfig
from evalkit.targets.specs import PromptTargetSpec
from tests.fake_anthropic import FakeAnthropic
from tests.fake_oidc import FakeProvider
from tests.test_console import VIC, assert_safe_page, form_token, parse
from tests.test_console_review import main_text, post
from tests.test_console_runs import text_of
from tests.test_oidc import ORIGIN, api, browser_sign_in
from tests.test_prompts import V1, V2, answering

P = "/console/p/default"
PG = f"{P}/playground/support"
DEFAULT = ProjectView("default", "default", "Default", "operator")
N_CASES = 12


def dataset_bytes() -> bytes:
    return "\n".join(
        json.dumps(
            {
                "id": f"q{i:02d}",
                "input": {"q": f"question {i}"},
                "expected": f"a{i}",
                "split": "test" if i % 3 else "dev",
            }
        )
        for i in range(N_CASES)
    ).encode()


def source_config(**options: Any) -> RunConfig:
    return RunConfig.model_validate(
        {
            "label": "nightly",
            "dataset": {"name": "qa"},
            "target": {
                "type": "prompt",
                "model": "claude-sonnet-5-5",
                "max_tokens": 32,
                "prompt": "support@production",
            },
            "scorers": [{"type": "exact"}, {"type": "token_f1", "name": "overlap"}],
            "filter": {"split": "test"},
            "options": {"concurrency": 2, **options},
        }
    )


def in_test_split() -> list[str]:
    return [f"q{i:02d}" for i in range(N_CASES) if i % 3]


@pytest.fixture
def fake() -> FakeAnthropic:
    return answering(FakeAnthropic())


@pytest.fixture
def source(sessions: sessionmaker[Session], fake: FakeAnthropic) -> str:
    """Prompt ``support`` at v1 labelled production, and a completed run of it
    over the dataset's eight test cases: the run a trial takes settings from."""
    with sessions() as s:
        import_dataset(s, "qa", parse_jsonl(dataset_bytes()), description="questions")
        push_version(s, "support", template=V1, note="first", description="the help desk")
        move_label(s, "support", "production", 1, expected=None)
    runner = Runner(
        sessions, Settings(), providers=ProviderRegistry({}, PriceBook(), claude=fake.client())
    )
    run = runner.create_run(source_config())
    asyncio.run(runner.execute(run.id))
    return run.id


@asynccontextmanager
async def console(
    sessions: sessionmaker[Session], fake: FakeAnthropic
) -> AsyncIterator[tuple[httpx2.AsyncClient, FastAPI]]:
    """A loopback server (the browser is the operator) with no worker of its
    own, so a test runs the queued runs when it chooses."""
    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0"})
    app = create_app(settings, sessions=sessions, claude=fake.client())
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as c,
    ):
        yield c, app


async def execute(app: FastAPI, *run_ids: str) -> None:
    for run_id in run_ids:
        report = await app.state.services.runner.execute(run_id)
        assert report.status == "completed"


def trial_ids(location: str) -> tuple[str, str]:
    path = location.split("?", maxsplit=1)[0]
    base, edit = path.rsplit("/", 2)[-2:]
    return base, edit


def textarea(html: str, name: str) -> str:
    start = html.index(f'name="{name}"')
    body = html[html.index(">", start) + 1 :]
    return body[: body.index("</textarea>")]


async def start_trial(c: httpx2.AsyncClient, **fields: Any) -> httpx2.Response:
    r = await c.get(PG)
    assert r.status_code == 200, r.text
    form = {
        "against": "production",
        "version": "1",
        "source": fields.pop("source", None) or source_of(r.text),
        "system": "",
        "template": V2,
        "sample": "random",
        "size": "4",
        "seed": "3",
        **fields,
    }
    return await post(c, PG, form_token(r), **form)


def source_of(html: str) -> str:
    found = [i["value"] for i in parse(html).all("input") if i.get("name") == "source"]
    assert found, "the editor offers no form"
    return str(found[0])


# The pages ------------------------------------------------------------------------


@pytest.mark.anyio
async def test_the_playground_lists_prompts_and_opens_on_production(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    with sessions() as s:
        push_version(s, "other", template="Say {{ q }}")
    async with console(sessions, fake) as (c, _):
        r = await c.get(f"{P}/playground")
        assert r.status_code == 200
        page = assert_safe_page(r)
        links = [a["href"] for a in page.all("a")]
        assert PG in links
        assert f"{P}/playground/other" in links
        assert "production v1" in text_of(r.text)
        assert "the help desk" in r.text

        r = await c.get(PG)
        assert r.status_code == 200
        assert_safe_page(r)
        # The editor holds what production points at, escaped as text.
        assert textarea(r.text, "template") == V1
        assert source_of(r.text) == source
        text = main_text(r)
        assert "label production , now version 1" in text
        assert "nightly" in text
        assert "dataset qa v1, 8 cases" in text
        assert "Run the edit next to v1" in text

        # A prompt no run has used yet says how to get one.
        r = await c.get(f"{P}/playground/other")
        assert r.status_code == 200
        assert 'prompt = "other@latest"' in r.text
        assert "Run the edit" not in r.text

        for url, status in (
            (f"{P}/playground/nowhere", 404),
            (f"{P}/playground/bad%20name", 404),
            (f"{PG}?against=staging", 404),
            (f"{PG}?source=not-a-run", 404),
            (f"{PG}?size=51", 400),
        ):
            r = await c.get(url)
            assert r.status_code == status, url


def check_queued(
    sessions: sessionmaker[Session], base_id: str, edit_id: str, sample: list[str]
) -> None:
    """Both runs of a new trial, as queued."""
    with sessions() as s:
        base, edit = s.get_one(Run, base_id), s.get_one(Run, edit_id)
        for run in (base, edit):
            assert run.status == "queued"
            assert run.priority == pg.PRIORITY
            assert run.case_filter["cases"] == sample
            assert run.cases_total == 4
            assert run.options["samples"] == 1
            assert [x.get("name") or x["type"] for x in run.scorers] == ["exact", "overlap"]
        assert base.prompt is not None
        assert base.prompt["version"] == 1
        assert base.target_spec["template"] == V1
        assert edit.prompt is None
        assert edit.target_spec["template"] == V2
        # The textarea's CRLF line breaks are stored as typed.
        assert edit.target_spec["system"] == "Be terse.\nNo preamble."
        assert base.label == "playground support: support@production (v1)"
        assert edit.label == "playground support: edit of v1"


async def check_finished(c: httpx2.AsyncClient, location: str, sample: list[str]) -> None:
    """The page of a finished trial, and "edit again" from it."""
    r = await c.get(location)
    page = assert_safe_page(r)
    assert "data-events" not in r.text
    assert [b["value"] for b in page.all("progress")] == ["4", "4"]
    text = main_text(r)
    assert "exact 0 1 +100.0 points 4" in text
    for case_id in sample:
        assert case_id in text
        n = int(case_id[1:])
        assert f"a{n}" in text
    assert text.count("no idea") >= 4
    # What changed: both fields, as diffs.
    assert "<del>briefly</del>" in r.text
    assert "<ins>in one word</ins>" in r.text
    assert "<ins>Be terse.\nNo preamble.</ins>" in r.text
    # The full comparison of the two runs is a link away, and works.
    compare = next(str(a["href"]) for a in page.all("a") if "compare?" in (a["href"] or ""))
    assert (await c.get(compare)).status_code == 200
    # "Edit again" goes on from the edit, on the same cases.
    again = next(str(a["href"]) for a in page.all("a") if "edit=" in (a["href"] or ""))
    r = await c.get(again)
    assert r.status_code == 200
    assert textarea(r.text, "template") == V2
    assert textarea(r.text, "cases").split("\n") == sample
    assert 'value="listed" checked' in r.text


async def check_promotion(
    c: httpx2.AsyncClient,
    sessions: sessionmaker[Session],
    location: str,
    base_id: str,
    edit_id: str,
) -> None:
    """Promoting a finished trial's edit, and promoting it again."""
    # Promote: a new version, and production moved to it by compare-and-set.
    r = await c.get(location)
    token = form_token(r)
    promote_url = f"{PG}/trials/{base_id}/{edit_id}/promote"
    r = await post(c, promote_url, token, against="production", move="1", note="one word answers")
    assert r.status_code == 303, r.text
    assert "promoted=2" in r.headers["location"]
    assert "moved=production" in r.headers["location"]
    r = await c.get(r.headers["location"])
    assert "Pushed the edit as version 2. Label production now points at it." in main_text(r)
    with sessions() as s:
        v2 = resolve(s, "support@production").version
        assert (v2.version, v2.template, v2.system, v2.note) == (
            2,
            V2,
            "Be terse.\nNo preamble.",
            "one word answers",
        )
    # Again: the content is version 2 already, and the label is there.
    r = await post(c, promote_url, token, against="production", move="1")
    assert r.status_code == 303
    r = await c.get(r.headers["location"])
    assert "The edit is version 2 already" in main_text(r)


@pytest.mark.anyio
async def test_a_trial_runs_the_edit_next_to_production_and_promotes_it(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    async with console(sessions, fake) as (c, app):
        r = await start_trial(c, system="Be terse.\r\nNo preamble.")
        assert r.status_code == 303, r.text
        location = r.headers["location"]
        assert location.startswith(f"{PG}/trials/")
        assert location.endswith("?against=production")
        base_id, edit_id = trial_ids(location)

        # The sample: four of the source run's eight cases, drawn with seed 3.
        pool = in_test_split()
        picked = set(random.Random(3).sample(pool, 4))
        sample = [c for c in pool if c in picked]
        check_queued(sessions, base_id, edit_id, sample)

        # Before either has run, the page shows progress and listens for events.
        r = await c.get(location)
        assert r.status_code == 200
        page = assert_safe_page(r)
        section = page.all("section")[0]
        assert section["data-events"] == f"{PG}/trials/{base_id}/{edit_id}/events"
        assert [b["value"] for b in page.all("progress")] == ["0", "0"]
        assert "Still running" in r.text
        assert "Not run yet." in r.text
        push = [b for b in page.all("button") if "disabled" in b]
        assert len(push) == 1
        assert "once the edited run has completed" in r.text

        # Production costs nothing: the source run already asked the same.
        calls = len(fake.requests)
        await execute(app, base_id)
        assert len(fake.requests) == calls
        await execute(app, edit_id)
        assert len(fake.requests) == calls + 4

        await check_finished(c, location, sample)

        # The finished trial's event stream says so at once.
        r = await c.get(f"{PG}/trials/{base_id}/{edit_id}/events")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["cache-control"] == "no-store"
        assert r.headers["content-security-policy"]
        assert r.text.startswith(f"retry: {pg.RETRY_MS}\n\nevent: done\n")
        done = json.loads(r.text.split("data: ", 1)[1])
        assert done["edit"] == {"run": edit_id, "status": "completed", "done": 4, "total": 4}

        await check_promotion(c, sessions, location, base_id, edit_id)

    with using(ALL_PROJECTS), sessions() as s:
        routes = {
            e.action for e in s.scalars(select(AuditEntry).where(AuditEntry.via == "console"))
        }
    assert "POST /console/p/{project}/playground/{name}" in routes
    assert "POST /console/p/{project}/playground/{name}/trials/{base}/{edit}/promote" in routes


@pytest.mark.anyio
async def test_promotion_refuses_a_label_someone_else_moved(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    async with console(sessions, fake) as (c, app):
        r = await start_trial(c)
        location = r.headers["location"]
        base_id, edit_id = trial_ids(location)
        promote_url = f"{PG}/trials/{base_id}/{edit_id}/promote"
        r = await c.get(location)
        token = form_token(r)
        # Not before the edit has run.
        r = await post(c, promote_url, token, against="production", move="1")
        assert r.status_code == 409
        assert "once its run has completed" in r.text
        await execute(app, base_id, edit_id)
        with sessions() as s:
            push_version(s, "support", template="Someone else's {{ q }}")
            move_label(s, "support", "production", 2, expected=1)
        r = await c.get(location)
        assert "now at v2; the move expects v1" in main_text(r)
        r = await post(c, promote_url, token, against="production", move="1")
        assert r.status_code == 409
        assert_safe_page(r)
        assert (
            "label &#39;production&#39; of prompt &#39;support&#39; is at version 2; "
            "the move expected it to be at version 1" in r.text
        )
        with sessions() as s:
            # The version is pushed (pushing is idempotent); the label stays put.
            assert labels_of(s, get_prompt(s, "support")) == {"production": 2}
            assert resolve(s, "support@3").version.template == V2
        # Without the move, the push alone succeeds.
        r = await post(c, promote_url, token, against="production")
        assert r.status_code == 303
        assert "moved" not in r.headers["location"]


@pytest.mark.anyio
async def test_a_trial_from_a_stale_page_or_a_bad_form_is_refused_and_keeps_the_edit(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    async with console(sessions, fake) as (c, _):
        with sessions() as s:
            push_version(s, "support", template="Newer {{ q }}")
            move_label(s, "support", "production", 2, expected=1)
        # The page was shown at v1; production is at v2 now.
        r = await start_trial(c, template="Kept {{ q }}")
        assert r.status_code == 409
        assert "is at version 2 now, not 1; reload the playground" in r.text
        assert textarea(r.text, "template") == "Kept {{ q }}"

        refusals = [
            ({"template": "  "}, 400, "the template must not be empty"),
            ({"template": "Broken {{ q"}, 400, "not a valid {{ field }} placeholder"),
            ({"sample": "all"}, 400, "sample is one of random, imperfect, listed"),
            ({"size": "0"}, 400, "size must be from 1 to 50"),
            ({"seed": "x"}, 400, "seed must be a whole number"),
            ({"sample": "listed", "cases": "\n \n"}, 400, "list at least one case id"),
            (
                {"sample": "listed", "cases": "\n".join(f"c{i}" for i in range(51))},
                400,
                "at most 50 cases",
            ),
            (
                {"sample": "listed", "cases": "q01\nnope"},
                400,
                "does not have: &#39;nope&#39;",
            ),
            ({"against": "Bad Label"}, 400, "a label is 1-64 characters"),
            ({"source": "f" * 32}, 404, "is not a run of prompt"),
        ]
        for fields, status, message in refusals:
            r = await start_trial(c, version="2", **fields)
            assert r.status_code == status, (fields, r.text)
            assert message in r.text, fields
        with sessions() as s:
            assert [r.label for r in s.scalars(select(Run))] == ["nightly"]


@pytest.mark.anyio
async def test_samples_listed_and_below_full_marks(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    async with console(sessions, fake) as (c, _):
        # Listed ids run in dataset order, from any split.
        r = await start_trial(c, sample="listed", cases="q04\r\nq00\nq04\n")
        assert r.status_code == 303, r.text
        _, edit_id = trial_ids(r.headers["location"])
        with sessions() as s:
            assert s.get_one(Run, edit_id).case_filter["cases"] == ["q04", "q00"]
            assert s.get_one(Run, edit_id).cases_total == 2

        # Every case of the source run is wrong, so "imperfect" draws from all.
        r = await start_trial(c, sample="imperfect", size="50")
        assert r.status_code == 303, main_text(r)
        _, edit_id = trial_ids(r.headers["location"])
        with sessions() as s:
            assert s.get_one(Run, edit_id).case_filter["cases"] == in_test_split()


def test_choose_sample(sessions: sessionmaker[Session], fake: FakeAnthropic, source: str) -> None:
    trial = pg.Trial("support", "production", 1, source, "", V2, "random", 3, 9, ())
    with sessions() as s:
        run = s.get_one(Run, source)
        first = pg.choose_sample(s, run, trial)
        assert first == pg.choose_sample(s, run, trial)
        assert len(first) == 3
        assert set(first) <= set(in_test_split())
        assert first == sorted(first)
        other = pg.choose_sample(s, run, pg.Trial(**{**trial.__dict__, "seed": 10}))
        assert other != first
        # A sample as large as the pool is the pool.
        whole = pg.Trial(**{**trial.__dict__, "size": 50})
        assert pg.choose_sample(s, run, whole) == in_test_split()
        # Every case of the run is below full marks, so a draw from those is
        # the same size.
        imperfect = pg.Trial(**{**trial.__dict__, "sample": "imperfect"})
        assert len(pg.choose_sample(s, run, imperfect)) == 3


def test_a_perfect_source_run_has_nothing_imperfect_to_draw(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    with sessions() as s:
        push_version(s, "support", template=V2)
        move_label(s, "support", "production", 2, expected=1)
    runner = Runner(
        sessions, Settings(), providers=ProviderRegistry({}, PriceBook(), claude=fake.client())
    )
    perfect = runner.create_run(source_config())
    asyncio.run(runner.execute(perfect.id))
    trial = pg.Trial("support", "production", 2, perfect.id, "", V1, "imperfect", 3, 0, ())
    with sessions() as s:
        with pytest.raises(InvalidInputError, match="no case below full marks"):
            pg.choose_sample(s, s.get_one(Run, perfect.id), trial)
        rows = pg.source_runs(s, DEFAULT, "support")
        assert [r.id for r in rows] == [perfect.id, source]
        assert [r.version for r in rows] == [2, 1]


def test_only_a_trials_own_runs_make_a_trial(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    runner = Runner(
        sessions, Settings(), providers=ProviderRegistry({}, PriceBook(), claude=fake.client())
    )
    trial = pg.Trial("support", "production", 1, source, "", V2, "random", 2, 0, ())
    with sessions() as s:
        edited, pinned, version = pg.trial_configs(s, trial)
    assert version == 1
    edit = runner.create_run(edited)
    base = runner.create_run(pinned)
    other = pg.Trial("support", "production", 1, source, "", V2, "random", 2, 1, ())
    with sessions() as s:
        edited2, _, _ = pg.trial_configs(s, other)
    edit2 = runner.create_run(edited2)
    with sessions() as s:
        assert pg.trial_runs(s, "support", base.id, edit.id)
        for a, b in (
            (source, edit.id),  # the source run is not a playground run
            (base.id, base.id),  # production is not an edit
            (base.id, source),
            ("x" * 65, edit.id),
            (base.id, "x" * 65),
        ):
            with pytest.raises(NotFoundError):
                pg.trial_runs(s, "support", a, b)
        # Another draw is another trial, even of the same edit.
        assert edit2.case_filter["cases"] != edit.case_filter["cases"]
        with pytest.raises(NotFoundError, match="not one trial"):
            pg.trial_runs(s, "support", base.id, edit2.id)
        with pytest.raises(NotFoundError):
            pg.trial_runs(s, "other", base.id, edit.id)


@pytest.mark.anyio
async def test_a_viewer_reads_the_playground_but_cannot_start_or_promote(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        r = await c.get(PG)
        assert r.status_code == 200
        assert "cannot start runs" in r.text
        assert not [
            f
            for f in parse(r.text).all("form")
            if f.get("method") == "post" and "playground" in (f.get("action") or "")
        ]
        token = form_token(r)
        r = await post(c, PG, token, origin=ORIGIN, template=V2, source=source)
        assert r.status_code == 403
        r = await post(
            c,
            f"{PG}/trials/{'a' * 32}/{'b' * 32}/promote",
            token,
            origin=ORIGIN,
            against="production",
        )
        assert r.status_code == 403
    with sessions() as s:
        assert [r.label for r in s.scalars(select(Run))] == ["nightly"]


def test_the_routes_need_the_permissions_of_what_they_do() -> None:
    table = authz.CONSOLE_ROUTES
    base = "/console/p/{project}/playground"
    assert table[("GET", base)] is Permission.PROMPTS_READ
    assert table[("GET", base + "/{name}")] is Permission.PROMPTS_READ
    assert table[("POST", base + "/{name}")] is authz.ROUTES[("POST", "/v1/runs")]
    trial = base + "/{name}/trials/{base}/{edit}"
    assert table[("GET", trial)] is Permission.RUNS_READ
    assert table[("GET", trial + "/events")] is Permission.RUNS_READ
    assert (
        table[("POST", trial + "/promote")]
        is authz.ROUTES[("PUT", "/v1/prompts/{name}/labels/{label}")]
        is authz.ROUTES[("POST", "/v1/prompts/{name}/versions")]
    )


# The event stream ------------------------------------------------------------------


def side(done: int, status: str = "running", total: int = 4) -> pg.Side:
    return pg.Side("r", "", status, done, total, "")


async def collect(states: list[pg.Progress], **kw: Any) -> tuple[list[str], list[float]]:
    """The stream over ``states``, read one per poll, with a clock that moves
    one second a poll; and the sleeps it asked for."""
    now = [0.0]
    slept: list[float] = []
    reads = iter(states)

    async def read() -> pg.Progress:
        return next(reads)

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    async def gone() -> bool:
        return False

    out = [
        chunk
        async for chunk in pg.events(
            read, kw.pop("disconnected", gone), clock=lambda: now[0], sleep=sleep, **kw
        )
    ]
    return out, slept


@pytest.mark.anyio
async def test_events_send_changes_heartbeats_and_done() -> None:
    running = [pg.Progress(side(0), side(0))] * 3 + [
        pg.Progress(side(2), side(1)),
        pg.Progress(side(4, "completed"), side(4, "completed")),
    ]
    out, slept = await collect(running, heartbeat=2.0)
    kinds = [chunk.split("\n", 1)[0] for chunk in out]
    assert kinds == [
        f"retry: {pg.RETRY_MS}",
        "event: progress",
        ": still running",
        "event: progress",
        "event: done",
    ]
    assert json.loads(out[3].split("data: ")[1])["base"]["done"] == 2
    assert slept == [pg.POLL_SECONDS] * 4
    for chunk in out:
        assert chunk.endswith("\n\n")


@pytest.mark.anyio
async def test_a_stream_ends_after_its_time_or_when_the_browser_leaves() -> None:
    forever = [pg.Progress(side(0), side(0))] * 100
    out, slept = await collect(forever, lasts=5.0, heartbeat=100.0)
    assert len(slept) == 5
    assert [c for c in out if c.startswith("event")] == [out[1]]

    async def left() -> bool:
        return True

    out, slept = await collect(forever, disconnected=left)
    assert slept == []
    assert len(out) == 2


def test_progress_counts_results_and_caps_at_the_total(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    with sessions() as s:
        now = pg.progress(s, DEFAULT, source, source)
    assert now.finished
    assert now.json()["base"] == {"run": source, "status": "completed", "done": 8, "total": 8}


# The case filter a trial uses ---------------------------------------------------------


def test_a_case_filter_lists_cases_once_and_each_must_exist(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    with pytest.raises(ValidationError, match="each case once"):
        CaseFilter(cases=("a", "a"))
    with pytest.raises(ValidationError):
        CaseFilter(cases=tuple(f"c{i}" for i in range(MAX_FILTER_CASES + 1)))
    with sessions() as s:
        ds = get_dataset(s, "qa")
        assert [c.id for c in load_cases(s, ds, ids=["q05", "q01"])] == ["q01", "q05"]
        assert [c.id for c in load_cases(s, ds, "test", ids=["q03", "q04"])] == ["q04"]
    runner = Runner(
        sessions, Settings(), providers=ProviderRegistry({}, PriceBook(), claude=fake.client())
    )
    listed = source_config().model_copy(
        update={"filter": CaseFilter(split="test", cases=("q01", "q02", "q03"))}
    )
    run = runner.create_run(listed)
    # q03 is in the dev split: the filters combine.
    assert run.cases_total == 2
    asyncio.run(runner.execute(run.id))
    with sessions() as s:
        assert summarize(s, run.id).completed == 2
    many = [f"x{i}" for i in range(7)]
    with pytest.raises(InvalidInputError, match="'x0', 'x1', 'x2', 'x3', 'x4' and 2 more"):
        runner.create_run(
            source_config().model_copy(update={"filter": CaseFilter(cases=tuple(many))})
        )


@pytest.mark.anyio
async def test_a_trial_that_cannot_queue_both_runs_queues_neither(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    async with console(sessions, fake) as (c, app):
        runner = app.state.services.runner
        create = runner.create_run

        def second_fails(config: RunConfig, *, queued: bool = False) -> Run:
            target = config.target
            if isinstance(target, PromptTargetSpec) and target.prompt is not None:
                # The pinned side, which is created second.
                raise InvalidInputError("the price table changed")
            made: Run = create(config, queued=queued)
            return made

        runner.create_run = second_fails
        r = await start_trial(c)
        assert r.status_code == 400
        assert "the price table changed" in r.text
        assert textarea(r.text, "template") == V2
        with sessions() as s:
            edit = s.scalars(select(Run).where(Run.label.startswith(pg.LABEL_PREFIX))).one()
            assert edit.status == "cancelled"


@pytest.mark.anyio
async def test_promotion_refusals(
    sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    async with console(sessions, fake) as (c, app):
        r = await start_trial(c, against="latest")
        assert r.status_code == 303, r.text
        location = r.headers["location"]
        assert location.endswith("?against=latest")
        base_id, edit_id = trial_ids(location)
        await execute(app, base_id, edit_id)
        r = await c.get(location)
        assert "v1 (latest)" in main_text(r)
        assert 'name="move"' not in r.text
        token = form_token(r)
        url = f"{PG}/trials/{base_id}/{edit_id}/promote"
        for fields, message in (
            ({"against": "latest", "move": "1"}, "ran against the latest version, not a label"),
            ({"against": "latest", "note": "n" * 2001}, "note is longer than 2000 characters"),
            ({"against": "Not A Label"}, "a label is 1-64 characters"),
        ):
            r = await post(c, url, token, **fields)
            assert r.status_code == 400, fields
            assert message in r.text
        with sessions() as s:
            assert resolve(s, "support").version.version == 1
        r = await post(c, url, token, against="latest")
        assert r.status_code == 303
        with sessions() as s:
            assert resolve(s, "support").version.template == V2
        # The stream of an unrelated pair of runs is not found.
        r = await c.get(f"{PG}/trials/{source}/{edit_id}/events")
        assert r.status_code == 404


def test_tones() -> None:
    assert pg._tone(0.5, 0.25) == "worse"
    assert pg._tone(0.25, 0.5) == "better"
    assert pg._tone(0.5, 0.5) == "same"
    assert pg._tone(None, 0.5) == "plain"
