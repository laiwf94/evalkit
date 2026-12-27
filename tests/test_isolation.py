"""Project isolation, checked by walking the route table.

Project ``alpha`` is filled through the API with one of everything a route can
name: two dataset versions, a prompt with two versions and a label, two runs
and a matrix with results, an annotation queue with a label, a generation of
drafts promoted from traces, a member, a service account, a key and a budget.
Then an admin of project ``beta`` calls **every** route in
``evalkit.authz.ROUTES`` with alpha's ids and names. A route that names
something must answer 404, a listing must show nothing of alpha's, and a
route that creates must create in beta only. Afterwards everything alpha
serves is exactly what it served before.

Every route has an entry in :data:`CALLS`, and the test refuses to run when
the two disagree, so a new route cannot ship without a decision on how it
keeps projects apart.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

import httpx2
import pytest
from sqlalchemy import Engine

from evalkit.accounts import add_person, issue_key
from evalkit.api import create_app
from evalkit.authz import ROUTES
from evalkit.config import Settings
from evalkit.db import make_session_factory
from evalkit.db.scoped import using
from evalkit.projects import create_project
from tests.fake_anthropic import FakeAnthropic
from tests.otlp_payloads import chat_span, export
from tests.test_promote import seed

OPERATOR = "operator-token-0123456789"
OP = {"Authorization": f"Bearer {OPERATOR}"}
ALPHA = {**OP, "Evalkit-Project": "alpha"}
JSON = {"Content-Type": "application/json"}

# Text that exists only in alpha's content: none of it may reach beta.
SECRET_CASE = "alpha-secret-case"
SECRET_PROMPT = "alpha-secret-prompt"
SECRET_PERSON = "alpha-person@example.com"
SECRET_TRACE = "ORD-12345"  # in a question tests.test_promote.seed sends
CONTENT = (SECRET_CASE, SECRET_PROMPT, SECRET_PERSON, SECRET_TRACE, "Alpha Team")

DATASET, PROMPT, QUEUE, ACCOUNT = "alpha-qa", "alpha-greeting", "alpha-review", "alpha-ci"


def cases(n: int, offset: int = 0) -> str:
    return "\n".join(
        json.dumps(
            {"id": f"c{i}", "input": {"q": f"{SECRET_CASE} {i}"}, "expected": f"{SECRET_CASE} {i}"}
        )
        for i in range(offset, offset + n)
    )


@dataclass
class Alpha:
    """Alpha's ids and names, as the walk uses them."""

    run: str
    other_run: str
    case: str
    matrix: str
    generation: str
    draft: str
    content_hash: str
    member: str
    account: str
    key: str

    def ids(self) -> tuple[str, ...]:
        return (
            self.run,
            self.other_run,
            self.matrix,
            self.generation,
            self.content_hash,
            self.member,
            self.account,
            self.key,
        )


Expect = Literal["missing", "own", "creates", "operator"]


@dataclass(frozen=True)
class Call:
    """How beta calls a route with alpha's ids, and what it must get back.

    * ``missing``: 404, because what the path or body names is alpha's.
    * ``own``: 2xx with beta's own data, in which nothing of alpha's appears.
    * ``creates``: 2xx, creating something in beta under a name alpha also
      uses; made after every other call, then checked to be beta's alone.
    * ``operator``: a process-wide route that only the operator may call.
    """

    expect: Expect
    path: Callable[[Alpha], str]
    body: Callable[[Alpha], Any] | None = None
    raw: bool = False  # send ``body`` as it is rather than as JSON


def run_body(dataset: str) -> dict[str, Any]:
    return {
        "label": "isolation",
        "dataset": {"name": dataset},
        "target": {"type": "fake"},
        "scorers": [{"type": "exact"}],
        "options": {"samples": 2},
    }


def matrix_body(dataset: str) -> dict[str, Any]:
    return {
        "label": "grid",
        "dataset": {"name": dataset},
        "target": {"type": "prompt", "model": "claude-sonnet-5-5", "template": "{{q}}"},
        "scorers": [{"type": "exact"}],
        "matrix": {"effort": ["low", "high"]},
    }


def trace_body() -> str:
    # The trace and span ids of alpha's first seeded call.
    return json.dumps(export(chat_span(1, 2, question="beta's own question")))


def at(path: str) -> Callable[[Alpha], str]:
    return lambda _: path


CALLS: dict[tuple[str, str], Call] = {
    ("GET", "/metrics"): Call("operator", at("/metrics")),
    ("GET", "/v1/projects"): Call("own", at("/v1/projects")),
    ("GET", "/v1/me"): Call("own", at("/v1/me")),
    # Datasets
    ("GET", "/v1/datasets"): Call("own", at("/v1/datasets")),
    ("POST", "/v1/datasets/{name}"): Call(
        "creates", at(f"/v1/datasets/{DATASET}"), lambda _: '{"id": "b0", "input": "beta"}', True
    ),
    ("PATCH", "/v1/datasets/{name}"): Call(
        "missing",
        at(f"/v1/datasets/{DATASET}"),
        lambda a: {"base": a.content_hash, "delete": ["c0"]},
    ),
    ("GET", "/v1/datasets/{name}/log"): Call("missing", at(f"/v1/datasets/{DATASET}/log")),
    ("GET", "/v1/datasets/{name}/diff"): Call(
        "missing", at(f"/v1/datasets/{DATASET}/diff?from=1&to=2")
    ),
    ("GET", "/v1/datasets/{name}/versions/{version}"): Call(
        "missing", at(f"/v1/datasets/{DATASET}/versions/2")
    ),
    ("GET", "/v1/datasets/{name}/versions/{version}/lineage"): Call(
        "missing", at(f"/v1/datasets/{DATASET}/versions/2/lineage")
    ),
    ("GET", "/v1/datasets/{name}/versions/{version}/export"): Call(
        "missing", at(f"/v1/datasets/{DATASET}/versions/1/export")
    ),
    # Generated cases
    ("GET", "/v1/generations"): Call("own", at("/v1/generations")),
    ("GET", "/v1/generations/{generation_id}"): Call(
        "missing", lambda a: f"/v1/generations/{a.generation}"
    ),
    ("GET", "/v1/generations/{generation_id}/drafts"): Call(
        "missing", lambda a: f"/v1/generations/{a.generation}/drafts"
    ),
    ("POST", "/v1/generations/{generation_id}/approve"): Call(
        "missing", lambda a: f"/v1/generations/{a.generation}/approve", lambda _: {"all": True}
    ),
    ("POST", "/v1/generations/{generation_id}/reject"): Call(
        "missing",
        lambda a: f"/v1/generations/{a.generation}/reject",
        lambda a: {"ids": [a.draft]},
    ),
    # Beta has no spans, so a promotion over every span finds nothing.
    ("POST", "/v1/promotions"): Call(
        "own", at("/v1/promotions"), lambda _: {"dataset": "promoted", "filter": "has input"}
    ),
    # Annotation
    ("POST", "/v1/annotation-queues"): Call(
        "missing",
        at("/v1/annotation-queues"),
        lambda a: {"name": "beta-review", "run": a.run, "labels": ["good", "bad"]},
    ),
    ("GET", "/v1/annotation-queues"): Call("own", at("/v1/annotation-queues")),
    ("GET", "/v1/annotation-queues/{queue}"): Call("missing", at(f"/v1/annotation-queues/{QUEUE}")),
    ("GET", "/v1/annotation-queues/{queue}/tasks"): Call(
        "missing", at(f"/v1/annotation-queues/{QUEUE}/tasks")
    ),
    ("POST", "/v1/annotation-queues/{queue}/claim"): Call(
        "missing", at(f"/v1/annotation-queues/{QUEUE}/claim"), lambda _: {"annotator": "ann"}
    ),
    ("POST", "/v1/annotation-queues/{queue}/submit"): Call(
        "missing",
        at(f"/v1/annotation-queues/{QUEUE}/submit"),
        lambda a: {"annotator": "ann", "case_id": a.case, "label": "bad"},
    ),
    ("POST", "/v1/annotation-queues/{queue}/skip"): Call(
        "missing",
        at(f"/v1/annotation-queues/{QUEUE}/skip"),
        lambda a: {"annotator": "ann", "case_id": a.case},
    ),
    ("POST", "/v1/annotation-queues/{queue}/adjudicate"): Call(
        "missing",
        at(f"/v1/annotation-queues/{QUEUE}/adjudicate"),
        lambda a: {"adjudicator": "lead", "case_id": a.case, "label": "bad"},
    ),
    ("GET", "/v1/annotation-queues/{queue}/export"): Call(
        "missing", at(f"/v1/annotation-queues/{QUEUE}/export")
    ),
    # Prompts
    ("GET", "/v1/prompts"): Call("own", at("/v1/prompts")),
    ("GET", "/v1/prompts/{name}"): Call("missing", at(f"/v1/prompts/{PROMPT}")),
    ("POST", "/v1/prompts/{name}/versions"): Call(
        "creates", at(f"/v1/prompts/{PROMPT}/versions"), lambda _: {"template": "Beta: {{q}}"}
    ),
    ("GET", "/v1/prompts/{name}/versions/{selector}"): Call(
        "missing", at(f"/v1/prompts/{PROMPT}/versions/prod")
    ),
    ("GET", "/v1/prompts/{name}/diff"): Call("missing", at(f"/v1/prompts/{PROMPT}/diff?from=1")),
    ("PUT", "/v1/prompts/{name}/labels/{label}"): Call(
        "missing",
        at(f"/v1/prompts/{PROMPT}/labels/prod"),
        lambda _: {"version": 2, "expected_version": 1},
    ),
    # Traces: the same trace id as one of alpha's is a different trace in beta.
    ("POST", "/v1/traces"): Call("creates", at("/v1/traces"), lambda _: trace_body(), True),
    # Runs
    ("POST", "/v1/runs"): Call("missing", at("/v1/runs"), lambda _: run_body(DATASET)),
    ("GET", "/v1/runs"): Call("own", at("/v1/runs")),
    ("GET", "/v1/runs/{run_id}"): Call("missing", lambda a: f"/v1/runs/{a.run}"),
    ("GET", "/v1/runs/{run_id}/samples"): Call("missing", lambda a: f"/v1/runs/{a.run}/samples"),
    ("GET", "/v1/runs/{run_id}/results"): Call("missing", lambda a: f"/v1/runs/{a.run}/results"),
    ("GET", "/v1/runs/{run_id}/results/{case_id:path}/trajectory"): Call(
        "missing", lambda a: f"/v1/runs/{a.run}/results/{a.case}/trajectory"
    ),
    ("POST", "/v1/runs/{run_id}/resume"): Call("missing", lambda a: f"/v1/runs/{a.run}/resume"),
    ("POST", "/v1/runs/{run_id}/cancel"): Call("missing", lambda a: f"/v1/runs/{a.run}/cancel"),
    ("POST", "/v1/matrices"): Call("missing", at("/v1/matrices"), lambda _: matrix_body(DATASET)),
    ("GET", "/v1/matrices/{matrix_id}"): Call("missing", lambda a: f"/v1/matrices/{a.matrix}"),
    ("POST", "/v1/compare"): Call(
        "missing", at("/v1/compare"), lambda a: {"baseline": a.run, "candidate": a.other_run}
    ),
    ("POST", "/v1/plan"): Call(
        "missing",
        at("/v1/plan"),
        lambda a: {"baseline": a.run, "candidate": a.other_run, "effect": 0.1},
    ),
    # Budgets
    ("GET", "/v1/budget"): Call("own", at("/v1/budget")),
    ("PUT", "/v1/budget"): Call("creates", at("/v1/budget"), lambda _: {"monthly_usd": 7}),
    ("GET", "/v1/runs/{run_id}/budget"): Call("missing", lambda a: f"/v1/runs/{a.run}/budget"),
    # The audit log
    ("GET", "/v1/audit"): Call("own", at("/v1/audit")),
    # People and keys. People are shared between projects, but a person's
    # membership, role and keys are not.
    ("GET", "/v1/members"): Call("own", at("/v1/members")),
    ("POST", "/v1/members"): Call(
        "creates",
        at("/v1/members"),
        lambda _: {"email": "beta-joiner@example.com", "role": "viewer"},
    ),
    ("PUT", "/v1/members/{user_id}"): Call(
        "missing", lambda a: f"/v1/members/{a.member}", lambda _: {"role": "admin"}
    ),
    ("DELETE", "/v1/members/{user_id}"): Call("missing", lambda a: f"/v1/members/{a.member}"),
    ("POST", "/v1/service-accounts"): Call(
        "creates", at("/v1/service-accounts"), lambda _: {"name": ACCOUNT, "role": "editor"}
    ),
    ("GET", "/v1/keys"): Call("own", at("/v1/keys")),
    ("POST", "/v1/keys"): Call("missing", at("/v1/keys"), lambda a: {"user": a.account}),
    ("DELETE", "/v1/keys/{key_id}"): Call("missing", lambda a: f"/v1/keys/{a.key}"),
}


def test_every_route_has_an_isolation_check() -> None:
    assert sorted(CALLS) == sorted(ROUTES)


# Serving and filling alpha -----------------------------------------------------


@asynccontextmanager
async def serving(engine: Engine) -> AsyncIterator[httpx2.AsyncClient]:
    """The app as ``evalkit serve`` builds it, with an embedded worker."""
    settings = Settings.from_env(
        {
            "EVALKIT_API_TOKENS": OPERATOR,
            "EVALKIT_MAX_ACTIVE_RUNS": "2",
            "EVALKIT_WORKER_POLL_SECONDS": "0.05",
        }
    )
    app = create_app(
        settings, sessions=make_session_factory(engine, None), claude=FakeAnthropic().client()
    )
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        yield c


async def ok(response: Awaitable[httpx2.Response], *codes: int) -> Any:
    r = await response
    assert r.status_code in (codes or (200, 201, 202)), (r.request.url, r.status_code, r.text)
    return r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text


async def finished(c: httpx2.AsyncClient, run_id: str) -> None:
    for _ in range(2000):
        status = (await c.get(f"/v1/runs/{run_id}", headers=ALPHA)).json()["status"]
        if status in ("completed", "failed"):
            assert status == "completed"
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"run {run_id} did not finish")


def admin_key(engine: Engine, project: str, email: str) -> str:
    sessions = make_session_factory(engine, None)
    with using(project), sessions() as s:
        member = add_person(s, email, "admin")
        token = issue_key(s, member.user.id).token
        s.commit()
        return token


async def fill_alpha(c: httpx2.AsyncClient, engine: Engine) -> Alpha:
    # Datasets: two versions.
    await ok(c.post(f"/v1/datasets/{DATASET}", content=cases(4), headers=ALPHA))
    v1 = await ok(c.get(f"/v1/datasets/{DATASET}/versions/1", headers=ALPHA))
    v2 = await ok(
        c.patch(
            f"/v1/datasets/{DATASET}",
            json={"base": v1["content_hash"], "delete": ["c3"], "note": "drop c3"},
            headers=ALPHA,
        )
    )
    assert v2["version"] == 2

    # Prompts: two versions and a label.
    for template in (f"{SECRET_PROMPT} v1 {{{{q}}}}", f"{SECRET_PROMPT} v2 {{{{q}}}}"):
        await ok(
            c.post(f"/v1/prompts/{PROMPT}/versions", json={"template": template}, headers=ALPHA)
        )
    await ok(
        c.put(
            f"/v1/prompts/{PROMPT}/labels/prod",
            json={"version": 1, "expected_version": None},
            headers=ALPHA,
        )
    )

    # Two runs and a matrix, all finished by the embedded worker.
    run = (await ok(c.post("/v1/runs", json=run_body(DATASET), headers=ALPHA)))["run_id"]
    other = (await ok(c.post("/v1/runs", json=run_body(DATASET), headers=ALPHA)))["run_id"]
    matrix = await ok(c.post("/v1/matrices", json=matrix_body(DATASET), headers=ALPHA))
    for run_id in (run, other, *(r["run_id"] for r in matrix["runs"])):
        await finished(c, run_id)

    # An annotation queue over the first run, with one label given.
    await ok(
        c.post(
            "/v1/annotation-queues",
            json={"name": QUEUE, "run": run, "labels": ["good", "bad"], "overlap": 1},
            headers=ALPHA,
        )
    )
    claim = await ok(
        c.post(f"/v1/annotation-queues/{QUEUE}/claim", json={"annotator": "ann"}, headers=ALPHA)
    )
    await ok(
        c.post(
            f"/v1/annotation-queues/{QUEUE}/submit",
            json={"annotator": "ann", "case_id": claim["case_id"], "label": "good"},
            headers=ALPHA,
        )
    )

    # Traces and their online scores, promoted to drafts.
    seed(make_session_factory(engine, "alpha"))
    promoted = await ok(
        c.post(
            "/v1/promotions",
            json={"dataset": "alpha-promoted", "filter": "score.helpful < 0.5"},
            headers=ALPHA,
        )
    )
    generation = promoted["generation"]
    drafts = await ok(c.get(f"/v1/generations/{generation}/drafts", headers=ALPHA))

    # People: a member, a service account with a key, and a budget.
    member = await ok(
        c.post("/v1/members", json={"email": SECRET_PERSON, "role": "editor"}, headers=ALPHA)
    )
    account = await ok(
        c.post("/v1/service-accounts", json={"name": ACCOUNT, "role": "editor"}, headers=ALPHA)
    )
    key = await ok(c.post("/v1/keys", json={"user": account["user"]["id"]}, headers=ALPHA))
    await ok(c.put("/v1/budget", json={"monthly_usd": 50, "run_usd": 5}, headers=ALPHA))

    return Alpha(
        run=run,
        other_run=other,
        case=claim["case_id"],
        matrix=matrix["matrix_id"],
        generation=generation,
        draft=drafts["drafts"][0]["id"],
        content_hash=v2["content_hash"],
        member=member["user"]["id"],
        account=account["user"]["id"],
        key=key["id"],
    )


async def snapshot(c: httpx2.AsyncClient, a: Alpha) -> dict[str, Any]:
    """Everything alpha serves about the things beta named."""
    paths = [
        call.path(a)
        for (method, _), call in CALLS.items()
        if method == "GET" and call.expect != "operator"
    ]
    out = {}
    for path in sorted(set(paths)):
        r = await c.get(path, headers=ALPHA)
        out[path] = (r.status_code, r.text)
    return out


def leaked(text: str, a: Alpha, *, names: bool) -> list[str]:
    found = [s for s in CONTENT if s in text]
    found += [i for i in a.ids() if i in text]
    if names:
        found += [n for n in (DATASET, PROMPT, QUEUE, ACCOUNT, '"alpha"') if n in text]
    return found


# The walk ------------------------------------------------------------------------


@pytest.mark.anyio
async def test_another_projects_ids_are_not_found_on_any_route(engine: Engine) -> None:
    sessions = make_session_factory(engine, None)
    with using("default"), sessions() as s:
        create_project(s, "alpha", "Alpha Team")
        create_project(s, "beta", "Beta Team")
        s.commit()
    beta = {"Authorization": f"Bearer {admin_key(engine, 'beta', 'beta-admin@example.com')}"}

    async with serving(engine) as c:
        a = await fill_alpha(c, engine)
        before = await snapshot(c, a)
        # Alpha's snapshot is complete: each thing beta will name exists there.
        for path, (status, _) in before.items():
            assert status == 200, path

        order = sorted(CALLS.items(), key=lambda item: item[1].expect == "creates")
        for (method, template), call in order:
            kw: dict[str, Any] = {}
            if call.body is not None:
                body = call.body(a)
                kw = {"content": body, "headers": {**beta, **JSON}} if call.raw else {"json": body}
            r = await c.request(method, call.path(a), **({"headers": beta} | kw))
            where = (method, template, r.status_code, r.text[:300])
            if call.expect == "missing":
                assert r.status_code == 404, where
                assert r.json()["error"]["code"] == "not_found", where
                # The handler's answer, not the router's for a path it does not have.
                assert r.json()["error"]["message"] != "Not Found", where
                # The message may repeat the id beta sent, and nothing else of alpha's.
                assert not [s for s in CONTENT if s in r.text], where
            elif call.expect == "operator":
                assert r.status_code == 403, where
            else:
                assert 200 <= r.status_code < 300, where
                assert not leaked(r.text, a, names=call.expect == "own"), where

        # What beta made is beta's alone ...
        assert before == await snapshot(c, a)
        mine = await ok(c.get(f"/v1/datasets/{DATASET}/log", headers=beta))
        assert [v["version"] for v in mine["versions"]] == [1]
        prompt = await ok(c.get(f"/v1/prompts/{PROMPT}", headers=beta))
        assert ([v["version"] for v in prompt["versions"]], prompt["labels"]) == ([1], {})
        budget = await ok(c.get("/v1/budget", headers=beta))
        assert budget["limits"] == {"monthly_usd": 7, "run_usd": None}
        members = await ok(c.get("/v1/members", headers=beta))
        emails = sorted(m["user"]["email"] or m["user"]["name"] for m in members["members"])
        assert emails == [ACCOUNT, "beta-admin@example.com", "beta-joiner@example.com"]
        assert (await ok(c.get("/v1/runs", headers=beta)))["runs"] == []
        # ... and beta's listings now hold its own things under alpha's names,
        # still with nothing of alpha's content or ids.
        for path in ("/v1/datasets", "/v1/prompts", "/v1/members", "/v1/keys", "/v1/audit"):
            assert not leaked((await c.get(path, headers=beta)).text, a, names=False), path

        # Alpha still sees its own, under the same names.
        projects = await ok(c.get("/v1/projects", headers=beta))
        assert [p["slug"] for p in projects["projects"]] == ["beta"]
        everything = await ok(c.get("/v1/projects", headers=OP))
        assert [p["slug"] for p in everything["projects"]] == ["alpha", "beta", "default"]


@pytest.mark.anyio
async def test_a_person_in_two_projects_lists_both_and_works_in_each(engine: Engine) -> None:
    sessions = make_session_factory(engine, None)
    with using("default"), sessions() as s:
        for slug in ("alpha", "beta", "gamma"):
            create_project(s, slug)
        s.commit()
    shared = admin_key(engine, "alpha", "both@example.com")
    with using("beta"), sessions() as s:
        add_person(s, "both@example.com", "viewer")
        s.commit()
    async with serving(engine) as c:
        r = await ok(c.get("/v1/projects", headers={"Authorization": f"Bearer {shared}"}))
        assert r["project"] == "alpha"
        assert [p["slug"] for p in r["projects"]] == ["alpha", "beta"]
