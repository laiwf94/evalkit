"""One person's afternoon in the evalkit console, in a real browser.

    uv run python examples/console/walkthrough.py --console http://127.0.0.1:8080

``examples/console/demo.sh`` seeds the project and starts ``evalkit serve``
without tokens, so this browser on loopback is the operator, as it is for
anyone who runs the server on their own machine. Playwright's Chromium (from
``playwright install chromium``) does what a person does: it follows links,
fills in forms and presses keys, and reads only what the pages show. Four
journeys, each checked as it goes, exit 1 at the first expectation that fails:

1. **Browse a run, with JavaScript off.** From the overview to the runs list,
   the cheaper model's run, its comparison against production, sliced by tag,
   and the eight cases it got worse, each with its text diff.
2. **Label ten answers.** The labelling workspace of queue ``answers``: five
   with the number keys, then five with JavaScript off, by the buttons. Each
   answer is judged from the page: right when it gives the reference's steps.
3. **Investigate the drift incident, with JavaScript off.** The firing alert
   on the drift page, the spans of the window it fired in, a failed booking's
   trace, a refined search for every failed booking since the drop, promotion
   of those spans to drafts of dataset ``booking-regressions``, and approval
   of the drafts as its first version, whose cases it then opens.
4. **Promote a playground prompt.** The ``support`` prompt's editor: the
   billing section added to the help centre, a trial on the cases production
   scored below full marks, its progress streamed while the worker runs both
   sides, and the edit pushed as version 2 with label production moved to it.

``--summary`` writes what the journeys saw as JSON; ``HEADED=1`` shows the
browser.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Error, Locator, Page, expect, sync_playwright

HERE = Path(__file__).parent
PROJECT = "/console/p/default"
QUEUE = "answers"
DATASET = "booking-regressions"
TO_LABEL = 10
# Every failed booking: the regex the ``booked`` evaluator applies found no
# confirmation code, and the agent said so.
FAILED = 'name = "invoke_agent booker" and score.booked < 1 and output ~ "did not go through"'


class Walkthrough:
    def __init__(self, browser: Browser, origin: str) -> None:
        self.browser = browser
        self.origin = origin
        self.summary: dict[str, Any] = {}

    @contextmanager
    def page(self, *, javascript: bool, width: int = 1280) -> Iterator[Page]:
        context = self.browser.new_context(
            base_url=self.origin,
            java_script_enabled=javascript,
            viewport={"width": width, "height": 900},
        )
        context.set_default_timeout(15_000)
        page = context.new_page()
        failures: list[str] = []
        page.on("pageerror", lambda e: failures.append(f"page error: {e}"))
        page.on(
            "response",
            lambda r: failures.append(f"{r.status} for {r.url}") if r.status >= 400 else None,
        )
        try:
            yield page
        finally:
            context.close()
        if failures:
            raise AssertionError("; ".join(failures))

    def browse_a_run(self) -> None:
        say("Browse the cheaper model's run and compare it with production (JavaScript off)")
        with self.page(javascript=False) as page:
            page.goto("/console")
            page.get_by_role("link", name="Default", exact=True).click()
            page.get_by_role("link", name="Runs", exact=True).click()
            expect(page.get_by_role("heading", name="Runs", level=1)).to_be_visible()
            rows = page.get_by_role("region", name="Runs").get_by_role("row")
            row = rows.filter(has=page.get_by_role("cell", name="helper-2", exact=True))
            row.get_by_role("link").click()
            expect(page.get_by_role("heading", level=1)).to_contain_text("helper-2")
            page.get_by_label("Compare with baseline").select_option(
                label=option(page, "production")
            )
            page.get_by_role("button", name="Compare", exact=True).click()
            expect(page.get_by_role("heading", name="The gate fails")).to_be_visible()
            exact = metric_row(page, "Per metric", "exact")
            say(f"  exact: {exact}")
            page.get_by_label("Slice by").fill("tag")
            page.get_by_role("button", name="Compare", exact=True).click()
            expect(page.get_by_role("heading", name="Per slice, by tag")).to_be_visible()
            slices = {
                name: metric_row(page, "Slices by exact", name)
                for name in ("account", "billing", "workspace")
            }
            for name, cells in slices.items():
                say(f"  {name}: {cells}")
            page.get_by_label("Show").select_option("worse")
            page.get_by_role("button", name="Show", exact=True).click()
            cases = page.locator("details.case")
            worse = cases.count()
            first = cases.first
            first.locator("summary").click()
            block = first.locator(".block").first
            diff = block.inner_text()
            size = block.locator("p.muted").first.inner_text()
            say(f"  {worse} cases got worse; the first, {first_id(first)}: {size}")
            check(worse == 8, f"expected the 8 'remove a team member' cases worse, saw {worse}")
            check("Remove" in diff and "Invite" in diff, "the diff does not show the mix-up")
            self.summary["browse"] = {"exact": exact, "slices": slices, "worse": worse}

    def label_ten(self) -> None:
        say(f"Label {TO_LABEL} answers in queue {QUEUE}")
        labelled: list[tuple[str, str]] = []
        half = TO_LABEL // 2
        with self.page(javascript=True) as page:
            page.goto(f"{PROJECT}/queues")
            page.get_by_role("link", name=QUEUE, exact=True).click()
            page.get_by_role("link", name="Label items").click()
            page.get_by_role("button", name="Start labelling").click()
            for _ in range(half):
                case_id, verdict = read_item(page)
                page.keyboard.press("1" if verdict == "right" else "2")
                notice = page.get_by_role("status").filter(has_text=f"You labelled {case_id}")
                expect(notice).to_contain_text(verdict)
                labelled.append((case_id, verdict))
        with self.page(javascript=False) as page:
            # The item claimed after the last key press is still this operator's.
            page.goto(f"{PROJECT}/queues/{QUEUE}/label")
            for _ in range(TO_LABEL - half):
                case_id, verdict = read_item(page)
                page.locator("form.labelling").get_by_role("button", name=verdict).click()
                notice = page.get_by_role("status").filter(has_text=f"You labelled {case_id}")
                expect(notice).to_contain_text(verdict)
                labelled.append((case_id, verdict))
            expect(page.get_by_text(f"you have labelled {TO_LABEL} of")).to_be_visible()
        for case_id, verdict in labelled:
            say(f"  {case_id}: {verdict}")
        check(len({c for c, _ in labelled}) == TO_LABEL, "an item was labelled twice")
        self.summary["labels"] = dict(labelled)

    def investigate_drift(self) -> None:
        say("Investigate the drift incident and promote the failures (JavaScript off)")
        with self.page(javascript=False) as page:
            page.goto(PROJECT)
            page.get_by_role("navigation").get_by_role("link", name="Drift").click()
            alert = page.get_by_role("alert").filter(has_text="Firing since")
            expect(alert).to_be_visible()
            say(f"  {one_line(alert.inner_text())}")
            alert.get_by_role("link", name="See the spans").click()
            window = page.get_by_role("region", name="Spans")
            failed = window.get_by_role("row").filter(has_text="booked 0")
            in_window = failed.count()
            scored = window.get_by_role("row").count() - 1
            say(f"  {in_window} of the {scored} scored conversations in the window failed")
            failed.first.get_by_role("link").first.click()
            output = page.get_by_role("heading", name="Output").locator("xpath=..")
            expect(output).to_contain_text("did not go through")
            tools = page.get_by_role("link", name="execute_tool book")
            say(f"  one of them: {one_line(output.inner_text())} ({tools.count()} book calls)")

            # Every failed booking from the start of the window on.
            page.go_back()
            page.get_by_label("To").fill("")
            page.get_by_label("Span filter").fill(FAILED)
            page.get_by_role("button", name="Search").click()
            expect(page.get_by_role("status").filter(has_text="Read")).to_be_visible()
            page.get_by_role("link", name="Promote these spans to a dataset").click()
            page.get_by_label("Dataset").fill(DATASET)
            page.get_by_label("Tags").fill("drift, booking")
            page.get_by_role("button", name="Preview").click()
            plan = page.get_by_role("status").filter(has_text="match")
            say(f"  preview: {one_line(plan.inner_text())}")
            create = page.get_by_role("button", name=re.compile(r"^Create \d+ drafts? for review$"))
            create.click()
            approve = page.get_by_role("button", name=re.compile(r"^Approve all \d+ pending$"))
            approve.click()
            done = page.get_by_role("status").filter(has_text="Approved")
            expect(done).to_contain_text(f"into {DATASET} version 1")
            say(f"  {one_line(done.inner_text())}")
            drafts = int(re.findall(r"Approved (\d+) draft", done.inner_text())[0])
            page.get_by_role("link", name=DATASET, exact=True).click()
            page.get_by_role("link", name="v1", exact=True).click()
            expect(page.get_by_role("heading", level=1)).to_contain_text(f"{DATASET} v1")
            count = page.get_by_text(re.compile(r"^[\d,]+ cases, in dataset order\.$"))
            say(f"  {DATASET} v1: {count.inner_text()}")
            check(count.inner_text() == f"{drafts} cases, in dataset order.", "cases went missing")
            check(drafts > in_window, f"only {drafts} drafts from every failure since the drop")
            self.summary["drift"] = {"failed_in_window": in_window, "drafts": drafts}

    def promote_a_prompt(self) -> None:
        say("Add the billing section in the playground, try it and promote it")
        billing = (HERE / "billing.txt").read_text().strip()
        with self.page(javascript=True) as page:
            page.goto(PROJECT)
            page.get_by_role("navigation").get_by_role("link", name="Playground").click()
            page.get_by_role("link", name="support", exact=True).click()
            system = page.get_by_label("System prompt")
            system.fill(system.input_value().rstrip() + "\n" + billing)
            page.get_by_label("Cases the run scored below full marks").check()
            page.get_by_role("button", name=re.compile(r"^Run the edit next to v1$")).click()
            page.wait_for_url(re.compile(r"/trials/[0-9a-f]+/[0-9a-f]+"))
            say("  the trial is queued; the page follows its progress")
            # The stream's "done" reloads the page with the results.
            push = page.get_by_role("button", name="Push the edit as a new version")
            expect(push).to_be_enabled(timeout=60_000)
            scores = page.get_by_role("region", name="Scores")
            exact = metric_row(page, "Scores", "exact")
            say(f"  exact on {exact[3]} cases: v1 {exact[0]}, the edit {exact[1]} ({exact[2]})")
            check(exact[:2] == ["0", "1"], f"unexpected trial scores {exact}")
            check(scores.count() == 1, "no scores table")
            page.get_by_label("Note for the new version").fill("add the billing section")
            page.get_by_label("Move label production to it").check()
            push.click()
            pushed = page.get_by_role("status").filter(has_text="Pushed the edit as version 2")
            expect(pushed).to_contain_text("Label production now points at it.")
            say(f"  {one_line(pushed.inner_text())}")
            self.summary["playground"] = {"exact": exact}


def option(page: Page, label: str) -> str:
    """The text of the baseline option for the run labelled ``label``."""
    texts = page.get_by_label("Compare with baseline").locator("option").all_inner_texts()
    found = [t for t in texts if f" · {label} " in t]
    check(len(found) == 1, f"no single run labelled {label} among {texts}")
    return found[0]


def metric_row(page: Page, region: str, name: str) -> list[str]:
    """The cells after the row header ``name`` in the table of ``region``."""
    table = page.get_by_role("region", name=region, exact=True)
    row = table.get_by_role("row").filter(has=page.get_by_role("rowheader", name=name, exact=True))
    return [c.strip() for c in row.get_by_role("cell").all_inner_texts() if c.strip()]


def read_item(page: Page) -> tuple[str, str]:
    """The item on screen and the label a reviewer gives it: right when the
    output gives the reference's steps, word for word, else wrong."""
    heading = page.get_by_role("heading", name=re.compile(r"^Item "))
    case_id = heading.locator("code").inner_text()
    blocks = {
        name: page.get_by_role("heading", name=name, exact=True, level=3)
        .locator("xpath=following-sibling::*[1]")
        .inner_text()
        .strip()
        for name in ("Expected", "Output")
    }
    return case_id, "right" if blocks["Output"] == blocks["Expected"] else "wrong"


def first_id(case: Locator) -> str:
    return str(case.locator("summary code").first.inner_text())


def one_line(text: str) -> str:
    return " ".join(text.split())


def check(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def say(text: str) -> None:
    print(text, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--console", required=True, help="the server, e.g. http://127.0.0.1:8080")
    parser.add_argument("--summary", help="write what the journeys saw here as JSON")
    args = parser.parse_args(argv)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=not os.environ.get("HEADED"))
        walk = Walkthrough(browser, args.console.rstrip("/"))
        try:
            walk.browse_a_run()
            walk.label_ten()
            walk.investigate_drift()
            walk.promote_a_prompt()
        except (AssertionError, Error) as e:
            print(f"FAILED: {e}", file=sys.stderr)
            return 1
        finally:
            browser.close()
    if args.summary:
        Path(args.summary).write_text(json.dumps(walk.summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
