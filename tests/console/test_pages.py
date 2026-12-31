"""Every console page in a real Chromium, at 1440 and 390 px: no axe-core
violation, no sideways scrolling, no console error or policy violation and no
failed request (``tests.console.browser``). Each test seeds what its pages
show with the fixtures of the page module's own tests, so every page is
checked with real content in it, including the hostile text those fixtures
plant: an empty page passes axe too easily.

This module has the overview, runs, datasets, labelling, draft review and the
pages a server shows instead of the console (errors, sign-in); the trace and
playground pages have modules of their own because their servers differ."""

from __future__ import annotations

import asyncio

import httpx2
import pytest
from sqlalchemy.orm import Session, sessionmaker

from evalkit.annotation import claim_next, submit
from evalkit.api import create_app
from evalkit.config import Settings
from tests.console.browser import WIDTHS, Visit, live
from tests.fake_anthropic import FakeAnthropic
from tests.fake_oidc import FakeProvider
from tests.test_console import ANN, OPERATOR, form_token
from tests.test_console_review import make_queue, two_versions
from tests.test_console_runs import two_runs
from tests.test_generate import drafted
from tests.test_oidc import ORIGIN, api, browser_sign_in

__all__ = ["two_runs", "two_versions"]

P = "/console/p/default"


def test_the_overview_and_a_project(visit: Visit, two_runs: tuple[str, str]) -> None:
    visit.check("/console")
    visit.check(P)


def test_runs_a_run_and_comparisons(visit: Visit, two_runs: tuple[str, str]) -> None:
    base, cand = two_runs
    visit.check(f"{P}/runs")
    visit.check(f"{P}/runs?label=nothing-matches")
    visit.check(f"{P}/runs/{base}")
    visit.check(f"{P}/runs/{cand}")
    visit.check(f"{P}/compare?baseline={base}&candidate={cand}")
    visit.check(f"{P}/compare?baseline={base}&candidate={cand}&slice=tag")
    # The form alone, and the form with the reason a comparison failed.
    visit.check(f"{P}/compare")
    visit.check(f"{P}/compare?baseline={base}&candidate={base}&slice=no%20such%20key")


def test_datasets_versions_and_diffs(visit: Visit, two_versions: None) -> None:
    visit.check(f"{P}/datasets")
    visit.check(f"{P}/datasets/support")
    visit.check(f"{P}/datasets/support/versions/1")
    visit.check(f"{P}/datasets/support/versions/2?split=test&tag=billing")
    visit.check(f"{P}/datasets/support/diff")
    visit.check(f"{P}/datasets/support/diff?from=1&to=2&show=changed")


@pytest.fixture
def disputed(sessions: sessionmaker[Session]) -> None:
    """Queue ``tone`` with two labels an item over six items. Bob says
    ``good`` to the first three and Ann disagrees on two of them, so the
    queue has agreement figures, a dispute to adjudicate and three items
    left for the browser."""
    make_queue(sessions, overlap=2, limit=6)
    with sessions() as s:
        for who, labels in (("bob", ["good", "good", "good"]), ("ann", ["good", "bad", "bad"])):
            for label in labels:
                claim = claim_next(s, "tone", who)
                assert claim is not None
                submit(s, "tone", who, claim.case_id, label)


def test_queues_and_the_labelling_workspace(visit: Visit, disputed: None) -> None:
    visit.check(f"{P}/queues")
    visit.check(f"{P}/queues/tone")
    visit.check(f"{P}/queues/tone?status=disputed")
    desktop, phone = WIDTHS
    with visit.page(desktop) as (page, problems):
        page.goto(f"{P}/queues/tone/label")
        visit.audit(page, problems)  # Nothing claimed yet: a button to start.
        page.get_by_role("button", name="Start labelling").click()
        page.get_by_role("heading", name="Item c03").wait_for()
        visit.audit(page, problems)  # An item with its label buttons.
        page.keyboard.press("1")
        page.get_by_role("status").filter(has_text="You labelled c03 good").wait_for()
        visit.audit(page, problems)  # What was labelled, and the next item.
    with visit.page(phone) as (page, problems):
        # Labelling c03 claimed c04, which is still this operator's.
        page.goto(f"{P}/queues/tone/label")
        page.get_by_role("heading", name="Item c04").wait_for()
        visit.audit(page, problems)
        page.keyboard.press("s")
        page.get_by_role("heading", name="Item c05").wait_for()
        page.keyboard.press("2")
        page.get_by_role("status").filter(has_text="You labelled c05 bad").wait_for()
        page.get_by_text("Nothing is waiting for you").wait_for()
        visit.audit(page, problems)  # Nothing is left: the closing notice.


def test_draft_review(visit: Visit, sessions: sessionmaker[Session]) -> None:
    gid = asyncio.run(drafted(sessions))
    visit.check(f"{P}/generations")
    visit.check(f"{P}/generations/{gid}")
    visit.check(f"{P}/generations/{gid}?status=pending")


def test_pages_that_say_something_is_wrong(visit: Visit, two_runs: tuple[str, str]) -> None:
    visit.check(f"{P}/runs/nowhere", expect_status=404)
    visit.check("/console/p/nowhere", expect_status=404)
    visit.check(f"{P}/datasets/support/versions/9", expect_status=404)


def test_a_server_with_tokens_but_no_sign_in(visit: Visit, sessions: sessionmaker[Session]) -> None:
    """The page that says how to turn sign-in on, from a live server with tokens."""
    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0", "EVALKIT_API_TOKENS": OPERATOR})
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    with live(app) as origin:
        other = Visit(origin, visit.axe, visit.stack, app)
        other.check("/console", expect_status=401)


def test_the_signed_out_page(visit: Visit, sessions: sessionmaker[Session]) -> None:
    """Sign-out needs a sign-in provider, which the fake answers only in
    process; its page is served to the browser on the live origin."""

    async def signed_out() -> httpx2.Response:
        idp = FakeProvider()
        async with api(sessions, idp) as c:
            assert (await browser_sign_in(c, idp, ANN)).status_code == 303
            token = form_token(await c.get("/console"))
            return await c.post(
                "/console/sign-out", data={"csrf_token": token}, headers={"Origin": ORIGIN}
            )

    response = asyncio.run(signed_out())
    assert response.status_code == 200
    assert "signed out" in response.text.lower()
    visit.check_html("/console/sign-out", response)
