"""A real browser on a real server, for the console's page tests.

``live`` serves an app built by ``create_app`` with uvicorn on a free
loopback port in a thread, so the browser is the loopback operator exactly
as it is for ``evalkit serve`` without tokens. ``Visit.check`` loads a page
at a viewport width and fails it if the page

* has any axe-core violation of WCAG 2.2 A or AA or of axe's best practices
  (the vendored axe file is checked against its pinned digest first);
* scrolls sideways (the document is wider than the viewport);
* logs an error, such as a policy violation or a script failing, or a
  request for something that does not answer 2xx or 3xx.

Chromium is Playwright's own (``playwright install chromium``); without it the
tests are skipped, except under CI, where a missing browser is a failure.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import httpx2
import pytest
import uvicorn
from fastapi import FastAPI
from playwright.sync_api import (
    Browser,
    ConsoleMessage,
    Error,
    Page,
    Playwright,
    Response,
    sync_playwright,
)

VENDOR: Final = Path(__file__).parent / "vendor"
AXE_FILE: Final = "axe-4.14.1.min.js"
# sha384 of axe-core 4.14.1's axe.min.js, from the npm tarball whose sha512
# integrity matched the registry's.
AXE_SHA384: Final = "xt1SFg49QaDwsyt0Xfs2XAyBtYPClXl3X2q5OOLeGAUmq9jZTYIMdztpF99WdhiH"
AXE_TAGS: Final = ("wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice")

DESKTOP: Final = 1440
PHONE: Final = 390
WIDTHS: Final = (DESKTOP, PHONE)


def axe_source() -> str:
    body = (VENDOR / AXE_FILE).read_bytes()
    digest = base64.b64encode(hashlib.sha384(body).digest()).decode()
    if digest != AXE_SHA384:
        raise AssertionError(f"{AXE_FILE} is not the pinned axe-core release")
    return body.decode()


@contextmanager
def live(app: FastAPI) -> Iterator[str]:
    """Serve ``app`` on a free loopback port until the block ends; yields its origin."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    config = uvicorn.Config(
        app, log_level="warning", lifespan="on", access_log=False, timeout_graceful_shutdown=2
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise AssertionError("the console server did not start")
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()


@dataclass
class Problems:
    """What went wrong on a page while it was open."""

    errors: list[str] = field(default_factory=list)

    def console(self, message: ConsoleMessage) -> None:
        if message.type in ("error", "warning"):
            self.errors.append(f"console {message.type}: {message.text}")

    def response(self, response: Response) -> None:
        if response.status >= 400:
            self.errors.append(f"{response.status} for {response.url}")


@dataclass
class Visit:
    """Pages of one server in one browser, at one width at a time.

    The browser starts at the first page, not before: Playwright's sync API
    keeps an event loop running in this thread while it is open, and the
    seeding helpers run their own with ``asyncio.run``. Seed first, then visit;
    work that needs a loop afterwards runs in another thread."""

    origin: str
    axe: str
    stack: ExitStack
    app: FastAPI
    checked: list[tuple[str, int]] = field(default_factory=list)
    _browser: Browser | None = None

    @property
    def browser(self) -> Browser:
        if self._browser is None:
            playwright: Playwright = self.stack.enter_context(sync_playwright())
            try:
                self._browser = playwright.chromium.launch()
            except Error as e:
                if browser_required():
                    raise
                pytest.skip(f"no Chromium for Playwright here ({e.message.splitlines()[0]})")
            self.stack.callback(self._browser.close)
        return self._browser

    @contextmanager
    def page(self, width: int) -> Iterator[tuple[Page, Problems]]:
        context = self.browser.new_context(
            viewport={"width": width, "height": 900}, base_url=self.origin
        )
        context.set_default_timeout(10_000)
        page = context.new_page()
        problems = Problems()
        page.on("console", problems.console)
        page.on("response", problems.response)
        page.on("pageerror", lambda e: problems.errors.append(f"page error: {e}"))
        try:
            yield page, problems
        finally:
            context.close()

    def audit(self, page: Page, problems: Problems, *, expect_status: int = 200) -> None:
        """Check the page that is open now; see the module's description."""
        width = page.viewport_size["width"] if page.viewport_size else 0
        where = f"{page.url} at {width} px"
        page.wait_for_load_state("load")
        overflow = page.evaluate(
            "() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]"
        )
        assert overflow[0] <= overflow[1], f"{where} scrolls sideways: {overflow}"
        violations = run_axe(page, self.axe)
        assert not violations, f"{where} has accessibility violations:\n" + "\n".join(violations)
        errors = [
            e for e in problems.errors if not (expect_status != 200 and str(expect_status) in e)
        ]
        assert not errors, f"{where}: " + "; ".join(errors)
        self.checked.append((page.url.removeprefix(self.origin).split("?")[0], width))

    def check(self, path: str, *, expect_status: int = 200) -> None:
        """Load ``path`` at each width and audit it."""
        for width in WIDTHS:
            with self.page(width) as (page, problems):
                response = page.goto(path)
                assert response is not None
                assert response.status == expect_status, f"{path}: {response.status}"
                self.audit(page, problems, expect_status=expect_status)

    def check_html(self, path: str, response: httpx2.Response) -> None:
        """Audit a page the live server cannot show, such as one that needs a
        sign-in provider: ``response`` (from an in-process client) is served at
        ``path`` on the live origin with its own headers, so its stylesheet and
        script come from the live server and its policy applies."""
        headers = {
            k: v
            for k, v in response.headers.items()
            if k.lower() not in ("content-length", "content-encoding", "set-cookie")
        }
        for width in WIDTHS:
            with self.page(width) as (page, problems):
                page.route(
                    self.origin + path,
                    lambda route: route.fulfill(
                        status=response.status_code, headers=headers, body=response.content
                    ),
                )
                shown = page.goto(path)
                assert shown is not None
                assert shown.status == response.status_code
                self.audit(page, problems, expect_status=response.status_code)


def run_axe(page: Page, source: str) -> list[str]:
    """Run axe on the open page and describe each violation and its nodes.

    The source is evaluated through the DevTools protocol, which the page's
    content security policy does not govern, so nothing is loosened for it."""
    page.evaluate(source)
    result: dict[str, Any] = page.evaluate(
        """async (tags) => {
            const r = await axe.run(document, {runOnly: {type: 'tag', values: tags},
                                               resultTypes: ['violations']});
            return {violations: r.violations.map(v => ({
                id: v.id, impact: v.impact, help: v.help,
                nodes: v.nodes.map(n => ({target: n.target, summary: n.failureSummary}))}))};
        }""",
        list(AXE_TAGS),
    )
    out = []
    for v in result["violations"]:
        nodes = "; ".join(
            f"{json.dumps(n['target'])}: {(n['summary'] or '').splitlines()[-1].strip()}"
            for n in v["nodes"][:5]
        )
        out.append(f"  {v['id']} ({v['impact']}): {v['help']} [{len(v['nodes'])}] {nodes}")
    return out


def browser_required() -> bool:
    return bool(os.environ.get("CI"))
