"""The playground in a real Chromium at 1440 and 390 px (see
``tests.console.test_pages``). The browser starts a trial from the editor,
watches its progress over server-sent events while the runs execute, and is
audited before, during and after; then it promotes the edit. The fake Claude
of ``tests.test_prompts`` gets every case right for the edit and wrong for
version 1, as in ``tests.test_console_playground``."""

from __future__ import annotations

import asyncio
import re
import threading

from sqlalchemy.orm import Session, sessionmaker

from evalkit.config import Settings
from evalkit.pricing import PriceBook
from evalkit.prompts import resolve
from evalkit.providers.registry import ProviderRegistry
from evalkit.runner import Runner
from tests.console.browser import WIDTHS, Visit
from tests.fake_anthropic import FakeAnthropic
from tests.test_console_playground import PG, fake, source, trial_ids
from tests.test_prompts import V2

__all__ = ["fake", "source"]

P = "/console/p/default"


def run_in_background(
    sessions: sessionmaker[Session], fake: FakeAnthropic, *run_ids: str
) -> threading.Thread:
    """Execute queued runs in another thread with a runner of its own, as a
    worker would: the browser's event loop holds this one."""

    async def execute() -> None:
        runner = Runner(
            sessions, Settings(), providers=ProviderRegistry({}, PriceBook(), claude=fake.client())
        )
        for run_id in run_ids:
            report = await runner.execute(run_id)
            assert report.status == "completed"

    thread = threading.Thread(target=asyncio.run, args=(execute(),))
    thread.start()
    return thread


def test_the_playground_pages(visit: Visit, source: str) -> None:
    visit.check(f"{P}/playground")
    visit.check(PG)
    visit.check(f"{PG}?against=latest&sample=imperfect")
    visit.check(f"{P}/playground/nothing-here", expect_status=404)


def test_a_trial_watched_live_and_promoted(
    visit: Visit, sessions: sessionmaker[Session], fake: FakeAnthropic, source: str
) -> None:
    desktop, phone = WIDTHS
    with visit.page(desktop) as (page, problems):
        page.goto(PG)
        page.get_by_label("Template").fill(V2)
        page.get_by_role("button", name="Run the edit next to v1").click()
        page.wait_for_url(re.compile(r"/trials/[0-9a-f]+/[0-9a-f]+"))
        base_id, edit_id = trial_ids(page.url.removeprefix(visit.origin))
        page.get_by_text("Still running").wait_for()
        visit.audit(page, problems)  # Queued: two empty progress bars, listening.

        worker = run_in_background(sessions, fake, base_id, edit_id)
        # The stream's "done" reloads the page, which then has no stream.
        page.get_by_role("button", name="Push the edit as a new version").and_(
            page.locator(":enabled")
        ).wait_for()
        worker.join(30)
        assert not worker.is_alive()
        assert page.locator("[data-events]").count() == 0
        bars = page.locator("progress").evaluate_all("bs => bs.map(b => [b.value, b.max])")
        assert bars == [[8, 8], [8, 8]]  # The default sample of eight, on both sides.
        visit.audit(page, problems)  # Finished: scores, outputs side by side.
        trial = page.url

    with visit.page(phone) as (page, problems):
        page.goto(trial)
        visit.audit(page, problems)
        page.get_by_label("Note for the new version").fill("one word answers")
        page.get_by_label("Move label production to it").check()
        page.get_by_role("button", name="Push the edit as a new version").click()
        page.get_by_role("status").filter(
            has_text="Pushed the edit as version 2. Label production now points at it."
        ).wait_for()
        visit.audit(page, problems)

    with sessions() as s:
        v2 = resolve(s, "support@production").version
        assert (v2.version, v2.template, v2.note) == (2, V2, "one word answers")
