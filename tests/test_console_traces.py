"""The console's trace, drift and promotion pages (``evalkit.console.traces``
and ``evalkit.console.drift``): trace search, the span tree, a span's stored
content and scores, drift charts with links to the spans behind each window,
and promotion of spans into drafts. Every list is checked against the
database or the module the API uses, and every change against what the
database then holds."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import authz
from evalkit.authz import Permission
from evalkit.console import ProjectView, charts
from evalkit.console import drift as drift_pages
from evalkit.console import traces as trace_pages
from evalkit.db.models import Alert, AuditEntry, CaseDraft, DriftWindow, Generation, TraceSpan
from evalkit.drift import InputMonitor
from evalkit.online import SpanFilter
from evalkit.promote import PromoteSpec, evaluate, parse_filter, preview, span_record
from evalkit.redaction import Redactor
from tests.fake_oidc import FakeProvider
from tests.otlp_payloads import NOW_NS, chat_span, span, traffic
from tests.test_alerts import Clock
from tests.test_console import (
    HOSTILE,
    VIC,
    assert_safe_page,
    form_token,
    form_token_or_header,
    loopback,
    parse,
)
from tests.test_console_review import main_text, post
from tests.test_drift import (
    at_hour,
    config,
    env_files,
    score_traffic,
    watcher,
)
from tests.test_oidc import ORIGIN, api, browser_sign_in
from tests.test_promote import ingest, score

P = "/console/p/default"
DEFAULT = ProjectView("default", "default", "Default", "operator")
MS = 1_000_000


def tid(n: int) -> str:
    return f"{n:032x}"


def sid(n: int) -> str:
    return f"{n:016x}"


def trace_ids(r: httpx2.Response) -> list[str]:
    return re.findall(r'href="/console/p/default/traces/([0-9a-f]{32})"', r.text)


def span_links(r: httpx2.Response) -> list[tuple[str, str]]:
    return re.findall(r"/traces/([0-9a-f]{32})\?span=([0-9a-f]{16})#span", r.text)


@pytest.fixture
def shop(sessions: sessionmaker[Session]) -> None:
    """Two services. Trace 1 is an agent with two model calls, one failing,
    and a tool call under the first; trace 2 is a single good model call from
    another service, a minute later; trace 3 has a span whose parent was not
    stored, and a hostile name."""
    ingest(
        sessions,
        span(1, 1, name="invoke_agent support", kind=2, duration_ns=900 * MS),
        chat_span(1, 2, parent=1, start_ns=NOW_NS + 10 * MS, question="Where is ORD-12345?"),
        span(1, 3, parent=2, name="tool lookup", start_ns=NOW_NS + 20 * MS, duration_ns=5 * MS),
        chat_span(
            1,
            4,
            parent=1,
            start_ns=NOW_NS + 400 * MS,
            status=2,
            message="overloaded",
            question="Refund my order",
            answer="Sorry, I cannot help.",
        ),
    )
    ingest(
        sessions,
        chat_span(2, 5, start_ns=NOW_NS + 60_000 * MS, question="Do you ship to Oslo?"),
        service="shipping-bot",
    )
    ingest(
        sessions,
        span(3, 7, parent=0xDEAD, name=HOSTILE, start_ns=NOW_NS - 60_000 * MS),
    )


# Search ----------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_trace_search_lists_traces_newest_first_and_narrows_them(
    sessions: sessionmaker[Session], shop: None
) -> None:
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/traces")
        assert r.status_code == 200
        page = assert_safe_page(r)
        assert trace_ids(r) == [tid(2), tid(1), tid(3)]
        nav = [a["href"] for a in page.all("a") if a.get("aria-current") == "page"]
        assert nav == [f"{P}/traces"]
        # The row's numbers are the trace's: 4 spans, 1 error, 40 tokens in.
        row = re.search(rf"{tid(1)}</code></td>(.*?)</tr>", r.text, re.S)
        assert row is not None
        cells = [text_of_cell(x) for x in re.findall(r"<td[^>]*>(.*?)</td>", row[1], re.S)]
        assert cells[0] == "support-bot"
        assert cells[2] == "900 ms"
        assert cells[3:5] == ["4", "1"]
        assert cells[5] == "40 in · 14 out"
        # Trace 3's root was not stored, so it has no name to show.
        assert "(root not stored)" in main_text(r)
        assert HOSTILE not in r.text
        # The service list offers both services.
        options = [o["value"] for o in page.all("option")]
        assert options == ["", "shipping-bot", "support-bot"]

        r = await c.get(f"{P}/traces", params={"service": "shipping-bot"})
        assert trace_ids(r) == [tid(2)]
        r = await c.get(f"{P}/traces", params={"errors": "true"})
        assert trace_ids(r) == [tid(1)]
        r = await c.get(f"{P}/traces", params={"q": "invoke_agent"})
        assert trace_ids(r) == [tid(1)]
        r = await c.get(f"{P}/traces", params={"q": tid(2).upper()})
        assert trace_ids(r) == [tid(2)]
        # A wildcard in the search box is a character, not a pattern.
        assert "No trace matches." in (await c.get(f"{P}/traces?q=%25")).text
        # The time window: only the minute after NOW holds trace 2.
        start = datetime.fromtimestamp(NOW_NS / 1e9 + 30, UTC)
        r = await c.get(f"{P}/traces", params={"since": start.strftime("%Y-%m-%dT%H:%M:%S")})
        assert trace_ids(r) == [tid(2)]
        r = await c.get(f"{P}/traces", params={"until": start.isoformat()})
        assert trace_ids(r) == [tid(1), tid(3)]
        # Bad times are a 400 page saying why.
        r = await c.get(f"{P}/traces", params={"since": "yesterday"})
        assert r.status_code == 400
        assert "is not a time" in r.text
        r = await c.get(f"{P}/traces", params={"since": start.isoformat(), "until": "2020-01-01"})
        assert r.status_code == 400
        assert "must be after its start" in r.text


def text_of_cell(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


@pytest.mark.anyio
async def test_an_empty_project_says_how_to_send_traces(sessions: sessionmaker[Session]) -> None:
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/traces")
        assert r.status_code == 200
        assert "POST /v1/traces" in main_text(r)


def test_trace_search_pages_through_every_trace_once(sessions: sessionmaker[Session]) -> None:
    ingest(sessions, *traffic(120, spans_per_trace=1))
    seen: list[str] = []
    with sessions() as s:
        expected = [
            t
            for (t,) in s.execute(
                select(TraceSpan.trace_id)
                .group_by(TraceSpan.trace_id)
                .order_by(func.min(TraceSpan.start_ns).desc(), TraceSpan.trace_id.desc())
            )
        ]
        page = 1
        while True:
            result = trace_pages.search_traces(s, DEFAULT, page=page)
            seen += [t.trace_id for t in result.traces]
            assert len(result.traces) <= trace_pages.TRACES_PER_PAGE
            if not result.has_more:
                break
            page += 1
    assert page == 3
    assert seen == expected


@pytest.mark.anyio
async def test_a_span_filter_finds_exactly_the_spans_it_selects(
    sessions: sessionmaker[Session], shop: None
) -> None:
    score(sessions, 1, 2, 0.9)
    score(sessions, 1, 4, 0.1)
    score(sessions, 1, 4, 1.0, evaluator="polite")
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/traces", params={"filter": "score.helpful < 0.5"})
        assert r.status_code == 200
        assert_safe_page(r)
        assert span_links(r) == [(tid(1), sid(4))]
        # Every score of a found span is shown, not only those the filter reads.
        text = main_text(r)
        assert "helpful 0.1" in text
        assert "polite 1" in text
        assert "Read 6 spans" in text
        # The search offers to promote what it found, with the same filter.
        promote = next(
            a["href"] or "" for a in parse(r.text).all("a") if "/promote?" in (a["href"] or "")
        )
        assert parse_qs(urlsplit(promote).query)["filter"] == ["score.helpful < 0.5"]

        r = await c.get(f"{P}/traces", params={"filter": 'status = "error" or name ~ "TOOL"'})
        expected = []
        with sessions() as s:
            expr = parse_filter('status = "error" or name ~ "TOOL"')
            for row in s.scalars(
                select(TraceSpan).order_by(
                    TraceSpan.start_ns.desc(), TraceSpan.trace_id.desc(), TraceSpan.span_id.desc()
                )
            ):
                if evaluate(expr, span_record(row)):
                    expected.append((row.trace_id, row.span_id))
        assert span_links(r) == expected
        assert len(expected) >= 2

        r = await c.get(f"{P}/traces", params={"filter": "service = "})
        assert r.status_code == 400
        assert "position" in r.text or "expected" in r.text


def test_a_span_filter_pages_and_stops_at_the_scan_limit(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    ingest(sessions, *traffic(40, spans_per_trace=3))  # 40 roots, 80 model calls
    monkeypatch.setattr(trace_pages, "SPANS_PER_PAGE", 30)
    with sessions() as s:
        first = trace_pages.search_spans(s, DEFAULT, 'operation = "chat"')
        second = trace_pages.search_spans(s, DEFAULT, 'operation = "chat"', page=2)
        third = trace_pages.search_spans(s, DEFAULT, 'operation = "chat"', page=3)
        assert [len(x.spans) for x in (first, second, third)] == [30, 30, 20]
        assert [first.has_more, second.has_more, third.has_more] == [True, True, False]
        keys = [(x.trace_id, x.span_id) for r in (first, second, third) for x in r.spans]
        assert len(set(keys)) == 80
        monkeypatch.setattr(trace_pages, "FILTER_SCAN", 50)
        limited = trace_pages.search_spans(s, DEFAULT, 'operation = "chat"', page=2)
        assert limited.scan_limited
        assert limited.scanned == 50
        # 50 spans read, newest first: about two thirds are model calls.
        assert 0 < len(limited.spans) < 30


# One trace ---------------------------------------------------------------------------------


def tree_ids(nodes: list[trace_pages.SpanNode]) -> list[Any]:
    return [(n.span_id, tree_ids(n.children)) if n.children else n.span_id for n in nodes]


@pytest.mark.anyio
async def test_a_trace_is_a_tree_of_its_spans_with_a_waterfall(
    sessions: sessionmaker[Session], shop: None
) -> None:
    score(sessions, 1, 4, 0.1)
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/traces/{tid(1)}")
        assert r.status_code == 200
        page = assert_safe_page(r)
        # Nested lists: the root, then call 2 with the tool under it, then call 4.
        tree = r.text.split('class="span-tree"', 1)[1].split("</nav>", 1)[0]
        assert "".join(re.findall(r"</?(?:ul|li)>", tree)) == (
            "<ul><li><ul><li><ul><li></li></ul></li><li></li></ul></li></ul>"
        )
        assert [s for _, s in span_links(r)] == [sid(1), sid(2), sid(3), sid(4)]
        bars = [svg for svg in page.all("svg") if "waterfall" in (svg["class"] or "")]
        assert len(bars) == 4
        assert "tone-error" in (bars[3]["class"] or "")
        assert bars[2]["aria-label"] == "starts at 20 ms, lasts 5.0 ms"
        assert "Choose a span" in main_text(r)

        r = await c.get(f"{P}/traces/{tid(1)}", params={"span": sid(4)})
        assert r.status_code == 200
        assert_safe_page(r)
        detail = main_text(r).split("Span chat claude", 1)[1]
        assert "overloaded" in detail
        assert "Refund my order" in detail
        assert "Sorry, I cannot help." in detail
        assert "helpful scored 0.1" in detail
        assert 'aria-current="true"' in r.text

        # A span whose parent was not stored is a root, and says so.
        r = await c.get(f"{P}/traces/{tid(3)}")
        assert "parent not stored" in main_text(r)
        assert HOSTILE not in r.text

        for url in (
            f"{P}/traces/{tid(99)}",
            f"{P}/traces/nothex",
            f"{P}/traces/{tid(1)}?span={sid(99)}",
            f"{P}/traces/{tid(1)}?span=zz",
        ):
            assert (await c.get(url)).status_code == 404, url


def stored(sessions: sessionmaker[Session], trace: int) -> list[TraceSpan]:
    with sessions() as s:
        return list(
            s.scalars(
                select(TraceSpan)
                .where(TraceSpan.trace_id == tid(trace))
                .order_by(TraceSpan.start_ns, TraceSpan.span_id)
            )
        )


def test_cycles_and_deep_chains_cannot_hide_or_nest_spans_without_bound(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Spans 1 and 2 name each other as parent; 3 names itself; 4 is under 1.
    ingest(
        sessions,
        span(8, 1, parent=2),
        span(8, 2, parent=1, start_ns=NOW_NS + 1),
        span(8, 3, parent=3, start_ns=NOW_NS + 2),
        span(8, 4, parent=1, start_ns=NOW_NS + 3),
    )
    roots = trace_pages.build_tree(stored(sessions, 8), "u", None, NOW_NS, NOW_NS + 10**9)
    assert tree_ids(roots) == [sid(3), (sid(1), [sid(2), sid(4)])]
    # A chain of 12 spans, capped at depth 4: the rest hang at depth 4.
    ingest(sessions, *[span(9, i + 1, parent=i or None, start_ns=NOW_NS + i) for i in range(12)])
    monkeypatch.setattr(trace_pages, "MAX_DEPTH", 4)
    (root,) = trace_pages.build_tree(stored(sessions, 9), "u", None, NOW_NS, NOW_NS + 100)
    depth, node = 0, root
    while node.children:
        if len(node.children) > 1:
            break
        node, depth = node.children[0], depth + 1
    assert depth == 3
    assert [n.span_id for n in node.children] == [sid(i) for i in range(5, 13)]
    assert trace_pages._flat([root]) == 12


@pytest.mark.anyio
async def test_a_large_trace_is_drawn_up_to_the_cap(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    ingest(
        sessions, *[span(5, i + 1, parent=1 if i else None, start_ns=NOW_NS + i) for i in range(30)]
    )
    monkeypatch.setattr(trace_pages, "MAX_TREE_SPANS", 10)
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/traces/{tid(5)}")
        assert "Showing the first 10 of 30 spans" in main_text(r)
        assert len(span_links(r)) == 10
        # A span past the drawn part can still be opened.
        r = await c.get(f"{P}/traces/{tid(5)}", params={"span": sid(30)})
        assert r.status_code == 200
        assert f"<code>{sid(30)}</code>" in r.text


# Charts ------------------------------------------------------------------------------------


def test_span_bars_by_hand() -> None:
    usable = charts.WIDTH - 2 * charts.PAD  # 224
    bar = charts.span_bar(250, 750, 0, 1000, error=False)
    assert (bar.x, bar.width) == (charts.PAD + 56.0, 112.0)
    assert bar.tone == "plain"
    tiny = charts.span_bar(999, 999, 0, 1000, error=True)
    assert tiny.width == charts.MIN_SPAN_WIDTH
    assert tiny.x + tiny.width <= charts.WIDTH - charts.PAD
    assert tiny.tone == "error"
    # Clock skew: a span before the trace starts is clamped to its start.
    early = charts.span_bar(-500, 500, 0, 1000, error=False)
    assert (early.x, early.width) == (charts.PAD, usable / 2)
    assert charts.duration(0.25) == "250 µs"
    assert charts.duration(5) == "5.0 ms"
    assert charts.duration(250) == "250 ms"
    assert charts.duration(2500) == "2.50 s"


def test_a_line_chart_by_hand() -> None:
    c = charts.line_chart(
        [0.0, 1.0, None, 0.5, 0.5],
        tones=["ok", "ok", "skipped", "alarm", "alarm"],
        titles=list("abcde"),
        x_labels=list("ABCDE"),
        rules=[(0.75, "threshold", "h")],
        low=0.0,
        high=1.0,
        label="x",
    )
    left, right = charts.LINE_LEFT, charts.LINE_WIDTH - charts.LINE_RIGHT
    top, bottom = charts.LINE_TOP, charts.LINE_HEIGHT - charts.LINE_BOTTOM
    step = (right - left) / 4
    # The gap breaks the line in two; the skipped window has no marker.
    assert c.paths == (
        f"{left},{bottom} {left + step},{top}",
        f"{left + 3 * step},{(top + bottom) / 2} {right},{(top + bottom) / 2}",
    )
    assert [p.title for p in c.points] == ["a", "b", "d", "e"]
    assert [p.tone for p in c.points] == ["ok", "ok", "alarm", "alarm"]
    assert c.rules == ((bottom - 0.75 * (bottom - top), "threshold", "h"),)
    assert [t.text for t in c.x_ticks] == ["A", "C", "E"]
    assert [t.text for t in c.y_ticks] == ["0", "0.25", "0.5", "0.75", "1"]
    # Without bounds the range covers the values and the rules, padded.
    auto = charts.line_chart(
        [2.0, 4.0],
        tones=["ok"] * 2,
        titles=["", ""],
        x_labels=["", ""],
        rules=[(5, "r", "")],
        label="",
    )
    assert float(auto.y_ticks[0].text) < 2.0
    assert float(auto.y_ticks[-1].text) > 5.0
    flat = charts.line_chart([0.3], tones=["ok"], titles=[""], x_labels=["only"], label="")
    assert flat.points[0].x == round((left + right) / 2, 2)
    assert flat.paths == ()
    with pytest.raises(ValueError, match="for every point"):
        charts.line_chart([1.0], tones=[], titles=[], x_labels=[], label="")


# Drift ---------------------------------------------------------------------------------------


@pytest.fixture
def drifted(sessions: sessionmaker[Session]) -> None:
    """The planted drop of tests/test_drift.py: hours 24 to 47 processed,
    the drop from hour 36 raising one alert."""
    import asyncio

    score_traffic(sessions, range(36), 0.8, seed=1)
    score_traffic(sessions, range(36, 48), 0.65, seed=2)
    clock = Clock(at_hour(48) + timedelta(minutes=2))
    asyncio.run(watcher(sessions, config(), clock).run_once())


@pytest.mark.anyio
async def test_drift_charts_show_what_the_detector_saw(
    sessions: sessionmaker[Session], drifted: None, tmp_path: Path
) -> None:
    with sessions() as s:
        windows = list(s.scalars(select(DriftWindow).order_by(DriftWindow.start)))
        (alert,) = s.scalars(select(Alert))
    alarms = sum(w.status == "alarm" for w in windows)
    assert len(windows) == 24
    assert alarms > 0
    async with loopback(sessions, **env_files(tmp_path)) as c:
        r = await c.get(f"{P}/drift")
        assert r.status_code == 200
        page = assert_safe_page(r)
        text = main_text(r)
        assert "helpful_drop alarm" in text
        assert alert.summary in text
        value, cusum = (s for s in page.all("svg") if "line-chart" in (s["class"] or ""))
        assert "24 windows" in (value["aria-label"] or "")
        assert f"{alarms} in alarm" in (value["aria-label"] or "")
        assert "against the threshold 5" in (cusum["aria-label"] or "")
        # One marker per window with a value, coloured by status.
        assert r.text.count("pt pt-alarm") == 2 * alarms
        assert r.text.count('class="rule rule-threshold"') == 1

        r = await c.get(f"{P}/drift/helpful_drop")
        assert r.status_code == 200
        assert_safe_page(r)
        rows = re.findall(r'<th scope="row">([^<]+ UTC)</th>\s*<td class="num">(\d+)</td>', r.text)
        assert [n for _, n in rows] == [str(w.n) for w in reversed(windows)]
        # Each window links to the spans the evaluator scored in it.
        table = r.text.split("<h2>Windows</h2>", 1)[1].split("<h2>Alerts</h2>", 1)[0]
        links = [a["href"] or "" for a in parse(table).all("a")]
        searches = [urlsplit(h) for h in links if "/traces?" in h]
        assert len(searches) == len(windows)
        newest = parse_qs(searches[0].query)
        assert newest["filter"] == ["has score.helpful"]
        last = windows[-1]
        assert newest["since"] == [last.start.strftime("%Y-%m-%dT%H:%M")]
        assert newest["until"] == [last.end.strftime("%Y-%m-%dT%H:%M")]
        # The alert is listed with its window's search.
        assert "This monitor has raised no alert." not in r.text
        assert r.text.count("status-firing") >= 1

        assert (await c.get(f"{P}/drift/nowhere")).status_code == 404
        assert (await c.get(f"{P}/drift/helpful_drop?page=2")).status_code == 200


@pytest.mark.anyio
async def test_drift_without_monitors_says_how_to_add_them(
    sessions: sessionmaker[Session],
) -> None:
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/drift")
        assert r.status_code == 200
        assert "EVALKIT_DRIFT_FILE" in main_text(r)


def test_an_input_monitors_filter_selects_the_spans_it_samples(
    sessions: sessionmaker[Session],
) -> None:
    ingest(sessions, *traffic(30, seed=4))
    ingest(
        sessions,
        chat_span(77, 1, question="", attributes={"tier": "gold"}),
        chat_span(77, 2, start_ns=NOW_NS + 5, attributes={"tier": "gold"}),
        service="other",
    )
    filters = [
        SpanFilter(),
        SpanFilter(services=("other",), require_output=False),
        SpanFilter(names=("chat*",), models=("claude-sonnet-*", "gpt-4o"), statuses=("unset",)),
        SpanFilter(operations=("chat",), attributes={"tier": "gold"}),
    ]
    with sessions() as s:
        rows = list(s.scalars(select(TraceSpan)))
        for f in filters:
            monitor = InputMonitor(kind="input", name="m", model="m", filter=f)
            expr = parse_filter(drift_pages.investigate_filter(monitor))
            for row in rows:
                columns = {
                    c: getattr(row, c)
                    for c in (
                        "output_text",
                        "service",
                        "name",
                        "operation",
                        "request_model",
                        "response_model",
                        "status",
                        "attributes",
                    )
                }
                want = f.matches(columns) and bool(row.input_text)
                assert evaluate(expr, span_record(row)) == want, (f, row.span_id)
            assert any(evaluate(expr, span_record(r)) for r in rows), f


# Promotion ------------------------------------------------------------------------------------


def console_audit(sessions: sessionmaker[Session]) -> list[str]:
    with sessions() as s:
        return [e.action for e in s.scalars(select(AuditEntry).where(AuditEntry.via == "console"))]


@pytest.mark.anyio
async def test_promoting_spans_previews_then_stores_drafts_for_review(
    sessions: sessionmaker[Session], shop: None
) -> None:
    fields = {"dataset": "regressions", "filter": 'operation = "chat"', "tags": "production, bad"}
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/promote", params=fields)
        assert r.status_code == 200
        assert_safe_page(r)
        assert "Preview" in r.text
        assert "Create" not in main_text(r)  # nothing previewed yet

        r = await c.get(f"{P}/promote", params={**fields, "preview": "1"})
        assert r.status_code == 200
        assert_safe_page(r)
        with sessions() as s:
            spec = PromoteSpec(
                dataset="regressions",
                filter='operation = "chat"',
                tags=("production", "bad"),
                limit=50,
            )
            plan = preview(s, spec, Redactor())
        text = main_text(r)
        assert f"{plan.matched} match" in text
        assert f"{plan.pending} new drafts" in text
        assert re.findall(r"<code>(trace-[0-9a-f]{12})</code>", r.text) == [
            d.id for d in plan.drafts
        ]
        assert "Create 3 drafts for review" in text
        assert generations(sessions) == 0  # a preview stores nothing

        token = form_token(r)
        r = await post(c, f"{P}/promote", token, **fields)
        assert r.status_code == 303
        location = r.headers["location"]
        gid = re.fullmatch(rf"{P}/generations/([0-9a-f]+)\?status=pending", location)
        assert gid is not None
        with sessions() as s:
            drafts = list(s.scalars(select(CaseDraft).where(CaseDraft.generation_id == gid[1])))
            assert sorted(d.case_id for d in drafts) == sorted(d.id for d in plan.drafts)
            assert all(d.case["tags"] == ["production", "bad"] for d in drafts)
        r = await c.get(location)
        assert "promoted from traces" in main_text(r)
        assert console_audit(sessions) == ["POST /console/p/{project}/promote"]

        # Again: every span is already a draft of the dataset.
        r = await post(c, f"{P}/promote", token, **fields)
        assert r.status_code == 200
        assert "already a draft of regressions" in main_text(r)
        assert generations(sessions) == 1


def generations(sessions: sessionmaker[Session]) -> int:
    with sessions() as s:
        return int(s.scalar(select(func.count()).select_from(Generation)) or 0)


@pytest.mark.anyio
async def test_a_span_page_promotes_that_span(sessions: sessionmaker[Session], shop: None) -> None:
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/traces/{tid(1)}", params={"span": sid(4)})
        link = next(
            a["href"] or ""
            for a in parse(r.text).all("a")
            if "Promote this span" in r.text
            and "/promote?" in (a["href"] or "")
            and "span_id" in (a["href"] or "")
        )
        query = parse_qs(urlsplit(link).query)
        assert query["filter"] == [f'trace_id = "{tid(1)}" and span_id = "{sid(4)}"']
        r = await c.get(link + "&dataset=one&preview=1")
        assert "Create 1 draft for review" in main_text(r)


@pytest.mark.anyio
async def test_promotion_refusals_come_back_with_the_reason(
    sessions: sessionmaker[Session], shop: None
) -> None:
    async with loopback(sessions) as c:
        token = form_token_or_header(await c.get(f"{P}/promote"))
        cases: list[tuple[dict[str, str], int, str]] = [
            ({"dataset": "", "filter": "has input"}, 400, "name the dataset"),
            ({"dataset": "d", "filter": ""}, 400, "give a filter"),
            ({"dataset": "d", "filter": "service ="}, 400, "filter"),
            ({"dataset": "bad name!", "filter": "has input"}, 400, "dataset"),
            ({"dataset": "d", "filter": "has input", "limit": "many"}, 400, "whole number"),
            ({"dataset": "d", "filter": "has input", "since": "soon"}, 400, "not a time"),
        ]
        for fields, status, words in cases:
            r = await post(c, f"{P}/promote", token, **fields)
            assert r.status_code == status, fields
            assert words in r.text, fields
            r = await c.get(f"{P}/promote", params={**fields, "preview": "1"})
            assert r.status_code == status, fields
        r = await post(c, f"{P}/promote", "forged", dataset="d", filter="has input")
        assert r.status_code == 403
        r = await post(
            c, f"{P}/promote", token, origin="https://evil.example", dataset="d", filter="has input"
        )
        assert r.status_code == 403
        r = await post(c, f"{P}/promote", token, dataset="d", filter='service = "nobody"')
        assert r.status_code == 200
        assert "No draft would be made" in main_text(r)
    assert generations(sessions) == 0


@pytest.mark.anyio
async def test_a_viewer_reads_traces_and_drift_but_cannot_promote(
    sessions: sessionmaker[Session], shop: None
) -> None:
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        r = await c.get(f"{P}/traces")
        assert r.status_code == 200
        assert trace_ids(r) == [tid(2), tid(1), tid(3)]
        r = await c.get(f"{P}/traces", params={"filter": "has input"})
        assert "/promote" not in r.text
        assert "Promote" not in main_text(r)
        r = await c.get(f"{P}/traces/{tid(1)}", params={"span": sid(2)})
        assert r.status_code == 200
        assert "Promote" not in main_text(r)
        assert (await c.get(f"{P}/drift")).status_code == 200
        r = await c.get(f"{P}/promote")
        assert r.status_code == 403
        token = form_token(await c.get(f"{P}/traces"))
        r = await post(c, f"{P}/promote", token, origin=ORIGIN, dataset="d", filter="has input")
        assert r.status_code == 403
    assert generations(sessions) == 0


# Permissions ----------------------------------------------------------------------------------


def test_the_pages_need_the_same_permissions_as_their_api_routes() -> None:
    table = authz.CONSOLE_ROUTES
    for path in ("/traces", "/traces/{trace_id}", "/drift", "/drift/{monitor}"):
        assert table[("GET", "/console/p/{project}" + path)] is Permission.TRACES_READ
    for method in ("GET", "POST"):
        assert table[(method, "/console/p/{project}/promote")] is Permission.GENERATIONS_REVIEW
    assert authz.ROUTES[("POST", "/v1/promotions")] is Permission.GENERATIONS_REVIEW
    assert Permission.TRACES_READ in authz.ROLE_PERMISSIONS[authz.Role.VIEWER]
    assert Permission.GENERATIONS_REVIEW not in authz.ROLE_PERMISSIONS[authz.Role.VIEWER]


@pytest.mark.anyio
async def test_a_role_without_the_permission_is_refused_every_new_page(
    sessions: sessionmaker[Session], shop: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stricter = dict.fromkeys(authz.CONSOLE_ROUTES, Permission.BUDGET_ADMIN)
    monkeypatch.setattr(authz, "CONSOLE_ROUTES", stricter)
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        for url in (
            f"{P}/traces",
            f"{P}/traces/{tid(1)}",
            f"{P}/drift",
            f"{P}/drift/anything",
            f"{P}/promote",
        ):
            r = await c.get(url)
            assert r.status_code == 403, url
            assert "cannot open this page" in r.text
            assert "invoke_agent" not in main_text(r)


def test_every_new_template_parses() -> None:
    from evalkit.console import env

    for name in ("traces.html", "trace.html", "promote.html", "drift.html", "drift_monitor.html"):
        env.get_template(name)


def test_moments_from_forms() -> None:
    assert trace_pages.parse_moment("", "from") is None
    assert trace_pages.parse_moment("2026-12-14T10:00", "from") == datetime(
        2026, 12, 14, 10, tzinfo=UTC
    )
    assert trace_pages.parse_moment("2026-12-14T12:00+02:00", "from") == datetime(
        2026, 12, 14, 10, tzinfo=UTC
    )
    assert trace_pages.parse_moment("2026-12-14T10:00:00Z", "from") == datetime(
        2026, 12, 14, 10, tzinfo=UTC
    )
    assert trace_pages.moment_value(datetime(2026, 12, 14, 10, 5, 59, tzinfo=UTC)) == (
        "2026-12-14T10:05"
    )
    assert trace_pages.filter_quote('a "b" \\c') == '"a \\"b\\" \\\\c"'


def test_drift_helpers_for_the_rarer_shapes() -> None:
    f = SpanFilter(attributes={"vip": True, "tier": 2, "ratio": 0.5}, require_output=False)
    assert drift_pages.span_filter_text(f) == (
        'attr["vip"] = true and attr["tier"] = 2 and attr["ratio"] = 0.5'
        ' and has input and input != ""'
    )
    assert drift_pages._literal(False) == "false"
    window = DriftWindow(cusum_hi=1.0, cusum_lo=3.0)
    assert drift_pages._side(window, "both") == 3.0
    assert drift_pages._side(window, "increase") == 1.0
    alert = Alert(
        id="a1",
        monitor="m",
        state="resolved",
        summary="s",
        details={"window_start": "not a time", "window_end": 7},
        opened_at=datetime(2026, 12, 14, tzinfo=UTC),
        resolved_at=None,
        resolved_by=None,
    )
    row = drift_pages._alert_row(DEFAULT, alert, "has input")
    # Without a readable window the search covers all time.
    assert row.search_url == f"{P}/traces?filter=has+input"
    assert row.resolved == ""


@pytest.mark.anyio
async def test_a_promotion_that_fails_while_storing_says_why(
    sessions: sessionmaker[Session], shop: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evalkit.errors import ConflictError

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise ConflictError("another promotion is writing these drafts")

    monkeypatch.setattr(trace_pages, "promote", refuse)
    async with loopback(sessions) as c:
        token = form_token_or_header(await c.get(f"{P}/promote"))
        r = await post(c, f"{P}/promote", token, dataset="d", filter="has input")
        assert r.status_code == 409
        assert "another promotion is writing these drafts" in r.text
    assert generations(sessions) == 0
