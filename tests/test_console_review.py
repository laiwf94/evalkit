"""The console's dataset, labelling and draft-review pages
(``evalkit.console.datasets``, ``.labels`` and ``.drafts``): dataset versions
and their diffs, the annotation workspace and adjudication, and bulk review of
drafts. Every number and label on a page is checked against the module that
the API uses, and every change against what the database then holds."""

from __future__ import annotations

import re
from typing import Any

import httpx2
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import authz
from evalkit.annotation import QueueSpec, claim_next, create_queue, submit
from evalkit.authz import Permission
from evalkit.console import ProjectView, Viewer, annotator_of, labels
from evalkit.console import datasets as dataset_pages
from evalkit.console import drafts as draft_pages
from evalkit.console.assets import FILES, SCRIPT_FILE
from evalkit.dataset_edits import CaseUpdate, DatasetEdit, apply_edit, diff_versions
from evalkit.datasets import Case, get_dataset, import_dataset, load_cases
from evalkit.db.models import AnnotationAssignment, AnnotationTask, AuditEntry, CaseDraft
from evalkit.db.scoped import ALL_PROJECTS, using
from evalkit.generate import list_drafts
from tests.fake_oidc import FakeProvider, Person
from tests.test_console import HOSTILE, VIC, assert_safe_page, form_token, loopback, parse
from tests.test_console_runs import text_of
from tests.test_generate import drafted
from tests.test_oidc import ORIGIN, api, browser_sign_in

P = "/console/p/default"
DEFAULT = ProjectView("default", "default", "Default", "operator")
ED = Person("sub-ed", "ed@example.com", name="Ed", groups=["ml-team"])


def main_text(r: httpx2.Response) -> str:
    return text_of(r.text.split("<main", 1)[1])


async def post(
    c: httpx2.AsyncClient,
    url: str,
    token: str,
    origin: str = "http://127.0.0.1:8080",
    **fields: Any,
) -> httpx2.Response:
    data: dict[str, Any] = {"csrf_token": token, **fields}
    return await c.post(url, data=data, headers={"Origin": origin})


async def token_of(c: httpx2.AsyncClient, url: str) -> str:
    r = await c.get(url)
    assert r.status_code == 200, r.text
    return form_token(r)


# Datasets ---------------------------------------------------------------------------


def base_cases() -> list[Case]:
    return [
        Case(
            id=f"c{n:02d}",
            input={"question": f"{HOSTILE} question {n}"},
            expected=f"The answer is {n}.",
            tags=("billing",) if n % 2 else ("shipping",),
            split="test" if n % 3 else "dev",
            metadata={"source": "seed"} if n == 1 else {},
        )
        for n in range(30)
    ]


@pytest.fixture
def two_versions(sessions: sessionmaker[Session]) -> None:
    """Version 1 with 30 cases; version 2 changes c00's expected text and c01's
    metadata, adds c99 and removes c02."""
    with sessions() as s:
        import_dataset(s, "support", base_cases())
        v1 = get_dataset(s, "support", 1)
        apply_edit(
            s,
            "support",
            DatasetEdit(
                base=v1.content_hash,
                update=(
                    CaseUpdate(id="c00", expected="The answer is <zero> now."),
                    CaseUpdate(id="c01", metadata={"source": "review", "owner": HOSTILE}),
                ),
                upsert=(Case(id="c99", input={"question": "new"}, expected="added"),),
                delete=("c02",),
                note="second pass",
            ),
        )


@pytest.mark.anyio
async def test_the_datasets_list_and_a_datasets_versions(
    sessions: sessionmaker[Session], two_versions: None
) -> None:
    with sessions() as s:
        import_dataset(s, "other", [Case(id="x", input="x")])
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/datasets")
        assert r.status_code == 200
        page = assert_safe_page(r)
        links = [a["href"] for a in page.all("a")]
        assert f"{P}/datasets/support" in links
        assert f"{P}/datasets/support/versions/2" in links
        assert f"{P}/datasets/other/versions/1" in links
        row = re.search(r"support</a></td>(.*?)</tr>", r.text, re.S)
        assert row is not None
        assert [x.strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", row[1], re.S)[1:3]] == [
            "2",
            "30",
        ]
        nav = [a["href"] for a in page.all("a") if a.get("aria-current") == "page"]
        assert nav == [f"{P}/datasets"]
        r = await c.get(f"{P}/datasets", params={"name": "oth"})
        assert "other" in main_text(r)
        assert "support" not in main_text(r)
        assert "No dataset matches." in (await c.get(f"{P}/datasets?name=%25")).text

        r = await c.get(f"{P}/datasets/support")
        assert r.status_code == 200
        page = assert_safe_page(r)
        text = main_text(r)
        assert "second pass" in text
        # The newest version first, with its changes against its parent.
        assert text.index("v2") < text.index("v1")
        assert "+1 ~2 &minus;1" in text
        assert f"{P}/datasets/support/diff?from=1&to=2" in [a["href"] for a in page.all("a")]
        assert (await c.get(f"{P}/datasets/nowhere")).status_code == 404
        assert (await c.get(f"{P}/datasets/{'x' * 200}")).status_code == 404


@pytest.mark.anyio
async def test_a_versions_cases_are_filtered_and_paged(
    sessions: sessionmaker[Session], two_versions: None
) -> None:
    async with loopback(sessions) as c:
        url = f"{P}/datasets/support/versions/1"
        r = await c.get(url)
        assert r.status_code == 200
        assert_safe_page(r)
        assert HOSTILE not in r.text
        assert "&lt;script&gt;" in r.text
        ids = re.findall(r"<summary><code>(c\d\d)</code>", r.text)
        assert ids == [f"c{n:02d}" for n in range(dataset_pages.CASES_PER_PAGE)]
        assert "This is not the newest version" in r.text
        assert "Page 1 of 2" in r.text
        r = await c.get(url, params={"page": 2})
        assert re.findall(r"<summary><code>(c\d\d)</code>", r.text) == [
            f"c{n:02d}" for n in range(dataset_pages.CASES_PER_PAGE, 30)
        ]
        r = await c.get(url, params={"split": "dev"})
        assert re.findall(r"<summary><code>(c\d\d)</code>", r.text) == [
            f"c{n:02d}" for n in range(0, 30, 3)
        ]
        r = await c.get(url, params={"tag": "billing", "split": "test"})
        expected = [f"c{n:02d}" for n in range(30) if n % 2 and n % 3]
        assert re.findall(r"<summary><code>(c\d\d)</code>", r.text) == expected
        assert f"{len(expected)} cases match" in main_text(r)
        r = await c.get(url, params={"q": "c1"})
        assert re.findall(r"<summary><code>(c\d\d)</code>", r.text) == [
            f"c{n:02d}" for n in range(10, 20)
        ]
        assert "No case matches." in (await c.get(url, params={"tag": "nope"})).text
        # A tag filter pages like the others.
        with sessions() as s:
            view = dataset_pages.version_view(s, DEFAULT, "support", 1, tag="shipping", page=1)
            assert view.total == 15
            assert view.pages == 1
        r = await c.get(f"{P}/datasets/support/versions/2")
        assert "This is not the newest version" not in r.text
        assert (await c.get(f"{P}/datasets/support/versions/9")).status_code == 404
        assert (await c.get(f"{P}/datasets/support/versions/0")).status_code == 400


@pytest.mark.anyio
async def test_the_diff_of_two_versions_field_by_field(
    sessions: sessionmaker[Session], two_versions: None
) -> None:
    with sessions() as s:
        truth = diff_versions(s, "support", 1, 2)
    async with loopback(sessions) as c:
        # Without versions, the newest is compared with its parent.
        r = await c.get(f"{P}/datasets/support/diff")
        assert r.status_code == 200
        page = assert_safe_page(r)
        text = main_text(r)
        assert "support: v1 to v2" in text
        for n, what in ((1, "added"), (1, "removed"), (2, "changed"), (27, "unchanged")):
            assert f"{n} {what}" in text
        assert truth.unchanged == 27
        assert [c.id for c in truth.changed] == ["c00", "c01"]
        sections = re.findall(r'<section class="case-change">\s*<h2><code>(\w+)</code>', r.text)
        assert sections == ["c00", "c01"]
        # A changed string is a word diff; the old and new words are marked.
        assert (
            '<pre class="diff">The answer is <del>0</del><ins>&lt;zero&gt; now</ins>.</pre>'
            in r.text
        )
        # A changed object is diffed key by key, each value shown as JSON.
        assert "metadata.owner" in text
        assert "metadata.source" in text
        assert HOSTILE not in r.text
        tabs = [
            a
            for a in page.all("a")
            if (a.get("href") or "").startswith(f"{P}/datasets/support/diff?")
        ]
        assert [a.get("aria-current") for a in tabs][:3] == ["page", None, None]

        r = await c.get(f"{P}/datasets/support/diff", params={"from": 1, "to": 2, "show": "added"})
        assert re.findall(r"<summary><code>(\w+)</code>", r.text) == ["c99"]
        r = await c.get(
            f"{P}/datasets/support/diff", params={"from": 1, "to": 2, "show": "removed"}
        )
        assert re.findall(r"<summary><code>(\w+)</code>", r.text) == ["c02"]
        # The other way round, an addition is a removal.
        r = await c.get(
            f"{P}/datasets/support/diff", params={"from": 2, "to": 1, "show": "removed"}
        )
        assert re.findall(r"<summary><code>(\w+)</code>", r.text) == ["c99"]
        r = await c.get(f"{P}/datasets/support/diff", params={"from": 2, "to": 2})
        assert "The two versions have the same content." in r.text
        assert "No case changed." in r.text
        # The first version has nothing to be compared with by default.
        r = await c.get(f"{P}/datasets/other/diff")
        assert r.status_code == 404
        with sessions() as s:
            import_dataset(s, "single", [Case(id="x", input="x")])
        r = await c.get(f"{P}/datasets/single/diff")
        assert r.status_code == 400
        assert "is the first" in r.text
        r = await c.get(f"{P}/datasets/support/diff", params={"from": 7})
        assert r.status_code == 404


def test_a_large_diff_is_read_a_page_at_a_time(sessions: sessionmaker[Session]) -> None:
    """Only the changed cases on the page are read; the pages together list
    every change in the order the API gives."""
    with sessions() as s:
        cases = [Case(id=f"k{n:03d}", input=str(n), expected=str(n)) for n in range(120)]
        import_dataset(s, "big", cases)
        v1 = get_dataset(s, "big", 1)
        apply_edit(
            s,
            "big",
            DatasetEdit(
                base=v1.content_hash,
                update=tuple(
                    CaseUpdate(id=f"k{n:03d}", expected=f"{n}!") for n in range(0, 120, 2)
                ),
            ),
        )
        truth = [c.id for c in diff_versions(s, "big", 1, 2).changed]
        seen: list[str] = []
        page = 1
        while True:
            view = dataset_pages.diff_view(s, DEFAULT, "big", 1, 2, page=page)
            assert len(view.changed_cases) <= dataset_pages.CASES_PER_PAGE
            assert all(
                len(c.fields) == 1 and c.fields[0].path == "expected" for c in view.changed_cases
            )
            seen += [c.id for c in view.changed_cases]
            if page == view.pages:
                break
            page += 1
        assert seen == truth
        assert view.pages == 3
        assert view.changed == 60


# Labelling ---------------------------------------------------------------------------


def make_queue(sessions: sessionmaker[Session], *, overlap: int = 1, limit: int = 4) -> str:
    with sessions() as s:
        import_dataset(s, "support", base_cases())
        summary, _ = create_queue(
            s,
            QueueSpec(
                name="tone",
                dataset="support",
                labels=("good", "bad", 3),
                overlap=overlap,
                limit=limit,
                instructions=f"Is the answer polite? {HOSTILE}",
            ),
        )
        return summary.name


def my_labels(sessions: sessionmaker[Session], annotator: str) -> dict[str, Any]:
    with sessions() as s:
        rows = s.execute(
            select(AnnotationTask.case_id, AnnotationAssignment.label)
            .join(AnnotationTask, AnnotationTask.id == AnnotationAssignment.task_id)
            .where(
                AnnotationAssignment.annotator == annotator,
                AnnotationAssignment.submitted_at.is_not(None),
            )
        ).all()
        return {str(c): label for c, label in rows}


def held_ids(sessions: sessionmaker[Session]) -> list[tuple[str, str]]:
    with sessions() as s:
        rows = s.execute(
            select(AnnotationAssignment.annotator, AnnotationTask.case_id)
            .join(AnnotationTask, AnnotationTask.id == AnnotationAssignment.task_id)
            .where(AnnotationAssignment.slot >= 0, AnnotationAssignment.submitted_at.is_(None))
        ).all()
        return [(str(a), str(c)) for a, c in rows]


def item_on(r: httpx2.Response) -> str | None:
    found = re.search(r'<h2 id="item-title">Item <code>([^<]+)</code>', r.text)
    return None if found is None else found[1]


def assert_keyed(r: httpx2.Response) -> None:
    """One numbered button per label, a skip key and a note key, each named
    for assistive technology, and the script that makes them keys."""
    page = assert_safe_page(r)
    buttons = [b for b in page.all("button") if b.get("name") == "label"]
    assert [(b["value"], b.get("data-key")) for b in buttons] == [
        ("0", "1"),
        ("1", "2"),
        ("2", "3"),
    ]
    assert all(b.get("aria-keyshortcuts") == b.get("data-key") for b in buttons)
    assert [b.get("data-key") for b in page.all("button") if b.get("data-key")][-1] == "s"
    assert [t.get("data-key") for t in page.all("textarea")] == ["n"]
    assert FILES[SCRIPT_FILE].url in [s["src"] for s in page.all("script")]


def console_audit(sessions: sessionmaker[Session]) -> list[AuditEntry]:
    with using(ALL_PROJECTS), sessions() as s:
        return list(
            s.scalars(select(AuditEntry).where(AuditEntry.via == "console").order_by(AuditEntry.id))
        )


@pytest.mark.anyio
async def test_labelling_with_the_keyboard_buttons_end_to_end(
    sessions: sessionmaker[Session],
) -> None:
    make_queue(sessions)
    url = f"{P}/queues/tone/label"
    async with loopback(sessions) as c:
        r = await c.get(url)
        assert r.status_code == 200
        assert_safe_page(r)
        assert item_on(r) is None
        assert "4 items waiting for you" in main_text(r)
        # Showing the workspace claims nothing.
        assert held_ids(sessions) == []
        assert HOSTILE not in r.text
        token = form_token(r)

        r = await post(c, url, token, action="next")
        assert r.status_code == 303
        assert r.headers["location"] == url
        assert r.headers["cache-control"] == "no-store"
        r = await c.get(url)
        assert item_on(r) == "c00"
        assert held_ids(sessions) == [("operator", "c00")]
        assert_keyed(r)
        # Reloading shows the same item, still claimed once.
        assert item_on(await c.get(url)) == "c00"

        # Label 3 (a number label) with a note: saved, and the next item is up.
        r = await post(c, url, token, action="submit", case_id="c00", label="2", note="close call")
        assert r.status_code == 303
        assert r.headers["location"] == f"{url}?last=c00"
        r = await c.get(r.headers["location"])
        assert item_on(r) == "c01"
        assert "You labelled c00 3 ." in main_text(r)
        assert my_labels(sessions, "operator") == {"c00": 3}

        # Change it from the notice: the same submit again.
        r = await post(c, url, token, action="submit", case_id="c00", label="0")
        assert r.status_code == 303
        assert my_labels(sessions, "operator") == {"c00": "good"}
        r = await c.get(r.headers["location"])
        # The held item did not change.
        assert item_on(r) == "c01"

        # Skip c01: it is given back and never offered again.
        r = await post(c, url, token, action="skip", case_id="c01")
        assert r.status_code == 303
        r = await c.get(r.headers["location"])
        assert item_on(r) == "c02"
        r = await post(c, url, token, action="submit", case_id="c02", label="1")
        r = await post(c, url, token, action="submit", case_id="c03", label="0")
        r = await c.get(r.headers["location"])
        assert item_on(r) is None
        assert "Nothing is waiting for you" in main_text(r)
        assert my_labels(sessions, "operator") == {"c00": "good", "c02": "bad", "c03": "good"}

        # Every change was audited as the operator's, made in the console.
        entries = console_audit(sessions)
        assert {e.action for e in entries} == {"POST /console/p/{project}/queues/{queue}/label"}
        assert len(entries) >= 5
        assert {e.actor_kind for e in entries} == {"operator"}


@pytest.mark.anyio
async def test_the_workspace_refuses_bad_forms_and_says_why(
    sessions: sessionmaker[Session],
) -> None:
    make_queue(sessions)
    url = f"{P}/queues/tone/label"
    async with loopback(sessions) as c:
        token = await token_of(c, url)
        # No token, another site, or a token for another browser: nothing changes.
        r = await c.post(url, data={"action": "next"}, headers={"Origin": "http://127.0.0.1:8080"})
        assert r.status_code == 403
        r = await post(c, url, token, origin="https://elsewhere.test", action="next")
        assert r.status_code == 403
        r = await post(c, url, "x" * 43, action="next")
        assert r.status_code == 403
        assert held_ids(sessions) == []

        r = await post(c, url, token, action="next")
        assert r.status_code == 303
        for fields, status, message in (
            ({"action": "submit", "case_id": "c00", "label": "7"}, 400, "choose one of the queue"),
            ({"action": "submit", "case_id": "c00", "label": "x"}, 400, "choose one of the queue"),
            ({"action": "submit", "label": "0"}, 400, "the form names no item"),
            ({"action": "dance"}, 400, "asks for nothing"),
            ({"action": "submit", "case_id": "c03", "label": "0"}, 409, "does not hold item"),
            ({"action": "submit", "case_id": "nope", "label": "0"}, 404, "has no item"),
        ):
            r = await post(c, url, token, **fields)
            assert r.status_code == status, fields
            assert_safe_page(r)
            assert message in r.text
            # The page still shows the item held, ready to label.
            assert item_on(r) == "c00"
        assert my_labels(sessions, "operator") == {}
        r = await post(c, f"{P}/queues/nowhere/label", token, action="next")
        assert r.status_code == 404
        assert (await c.get(f"{P}/queues/nowhere/label")).status_code == 404


@pytest.mark.anyio
async def test_a_queue_page_shows_agreement_and_disputes_are_adjudicated(
    sessions: sessionmaker[Session],
) -> None:
    make_queue(sessions, overlap=2, limit=3)
    # Bob labels through the API's functions; the operator in the console.
    with sessions() as s:
        for _ in range(3):
            claim = claim_next(s, "tone", "bob")
            assert claim is not None
            submit(s, "tone", "bob", claim.case_id, "good")
    url = f"{P}/queues/tone/label"
    async with loopback(sessions) as c:
        token = await token_of(c, url)
        await post(c, url, token, action="next")
        for case_id, label in (("c00", "0"), ("c01", "1"), ("c02", "1")):
            r = await post(c, url, token, action="submit", case_id=case_id, label=label)
            assert r.status_code == 303
        r = await c.get(f"{P}/queues")
        assert r.status_code == 200
        assert_safe_page(r)
        row = main_text(r)
        assert "tone" in row
        assert "good, bad, 3" in row

        r = await c.get(f"{P}/queues/tone")
        assert r.status_code == 200
        page = assert_safe_page(r)
        text = main_text(r)
        assert "All (3)" in text
        assert "Agreed (1)" in text
        assert "Disputed (2)" in text
        assert "4 labels on 3 items" not in text
        assert "6 labels on 3 items" in text
        assert "bob" in text
        assert HOSTILE not in r.text
        # Only disputed items carry the adjudication form.
        forms = [f for f in page.all("form") if (f.get("action") or "").endswith("/adjudicate")]
        assert len(forms) == 2

        r = await c.get(f"{P}/queues/tone", params={"status": "disputed"})
        assert re.findall(r"<summary><code>(c\d\d)</code>", r.text) == ["c01", "c02"]
        assert (await c.get(f"{P}/queues/tone", params={"status": "nope"})).status_code == 400

        adjudicate = f"{P}/queues/tone/adjudicate"
        r = await post(
            c, adjudicate, token, case_id="c01", label="1", note="bad tone", status="disputed"
        )
        assert r.status_code == 303
        assert r.headers["location"] == f"{P}/queues/tone?status=disputed"
        r = await c.get(r.headers["location"])
        assert re.findall(r"<summary><code>(c\d\d)</code>", r.text) == ["c02"]
        r = await c.get(f"{P}/queues/tone", params={"status": "adjudicated"})
        assert "Adjudicated by operator: bad tone" in main_text(r)
        assert "final: bad" in main_text(r)
        # An agreed item is not adjudicated, and the page says why.
        r = await post(c, adjudicate, token, case_id="c00", label="1")
        assert r.status_code == 409
        assert "only disputed items are adjudicated" in r.text
        r = await post(c, adjudicate, token, case_id="c02", label="9")
        assert r.status_code == 400
        # Labelling an adjudicated item is refused in the workspace.
        r = await post(c, url, token, action="submit", case_id="c01", label="0")
        assert r.status_code == 409
        assert "adjudicated" in r.text


@pytest.mark.anyio
async def test_a_signed_in_editor_labels_as_their_email_and_a_viewer_cannot(
    sessions: sessionmaker[Session],
) -> None:
    make_queue(sessions)
    url = f"{P}/queues/tone/label"
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        r = await c.get(f"{P}/queues/tone")
        assert r.status_code == 200
        assert "Label items" not in r.text
        assert not [f for f in parse(r.text).all("form") if "adjudicate" in (f.get("action") or "")]
        token = form_token(r)
        r = await c.get(url)
        assert r.status_code == 403
        r = await post(c, url, token, origin=ORIGIN, action="next")
        assert r.status_code == 403
        assert held_ids(sessions) == []

    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, ED)).status_code == 303
        token = await token_of(c, url)
        r = await post(c, url, token, origin=ORIGIN, action="next")
        assert r.status_code == 303
        r = await post(c, url, token, origin=ORIGIN, action="submit", case_id="c00", label="1")
        assert r.status_code == 303
        assert my_labels(sessions, "ed@example.com") == {"c00": "bad"}
        with using(ALL_PROJECTS), sessions() as s:
            entry = s.scalars(
                select(AuditEntry).where(AuditEntry.via == "console").order_by(AuditEntry.id.desc())
            ).first()
            assert entry is not None
            assert (entry.actor_kind, entry.actor) == ("person", "ed@example.com")


def test_annotator_names() -> None:
    from datetime import UTC, datetime

    from evalkit.accounts import UserInfo

    now = datetime.now(UTC)
    assert annotator_of(Viewer(None)) == "operator"
    person = UserInfo("u1", "person", "ann@example.com", "Ann", None, now, None)
    assert annotator_of(Viewer(person)) == "ann@example.com"
    odd = UserInfo("abc123", "person", "a b@example.com", "Odd", None, now, None)
    assert annotator_of(Viewer(odd)) == "user-abc123"
    none = UserInfo("abc124", "person", None, "None", None, now, None)
    assert annotator_of(Viewer(none)) == "user-abc124"


def test_label_choices_are_numbered_to_nine() -> None:
    found = labels.choices(list(range(12)))
    assert [c.key for c in found] == [str(n) for n in range(1, 10)] + ["", "", ""]
    assert labels.label_text("yes") == "yes"
    assert labels.label_text(0.5) == "0.5"


# Draft review ---------------------------------------------------------------------------


def drafts_by_status(sessions: sessionmaker[Session], gid: str) -> dict[str, list[str]]:
    with sessions() as s:
        out: dict[str, list[str]] = {}
        for d in list_drafts(s, gid):
            out.setdefault(d.status, []).append(d.id)
        return out


@pytest.mark.anyio
async def test_reviewing_drafts_in_bulk(sessions: sessionmaker[Session]) -> None:
    gid = await drafted(sessions)
    before = drafts_by_status(sessions, gid)
    pending = before["pending"]
    assert len(pending) == 4
    url = f"{P}/generations/{gid}"
    async with loopback(sessions) as c:
        r = await c.get(f"{P}/generations")
        assert r.status_code == 200
        page = assert_safe_page(r)
        assert url in [a["href"] for a in page.all("a")]
        assert "generated" in main_text(r)

        r = await c.get(url)
        assert r.status_code == 200
        page = assert_safe_page(r)
        boxes = [i["value"] for i in page.all("input") if i.get("name") == "id"]
        assert boxes == pending
        # "Select all" is hidden until the script shows it.
        select_all = [i for i in page.all("input") if i.get("data-check-all") == "id"]
        assert len(select_all) == 1
        assert "Approve all 4 pending" in r.text
        token = form_token(r)
        review = f"{url}/review"

        r = await c.post(
            review,
            data={
                "csrf_token": token,
                "action": "approve",
                "id": pending[:2],
                "status": "pending",
                "page": "1",
            },
            headers={"Origin": "http://127.0.0.1:8080"},
        )
        assert r.status_code == 303
        assert (
            r.headers["location"]
            == f"{url}?status=pending&page=1&approved=2&version=2&already=0&duplicates=0"
        )
        r = await c.get(r.headers["location"])
        assert "Approved 2 drafts into support version 2." in main_text(r)
        with sessions() as s:
            ds = get_dataset(s, "support")
            assert ds.version == 2
            assert {c.id for c in load_cases(s, ds)} >= set(pending[:2])

        r = await c.post(
            review,
            data={"csrf_token": token, "action": "reject", "id": [pending[2]], "note": "off topic"},
            headers={"Origin": "http://127.0.0.1:8080"},
        )
        assert r.status_code == 303
        r = await c.get(r.headers["location"])
        assert "Rejected 1 draft." in main_text(r)

        r = await post(c, review, token, action="approve_pending")
        assert r.status_code == 303
        after = drafts_by_status(sessions, gid)
        assert sorted(after["approved"]) == sorted([*pending[:2], pending[3]])
        assert after["rejected"] == [pending[2]]
        with sessions() as s:
            assert get_dataset(s, "support").version == 3
            note = s.scalar(select(CaseDraft.note).where(CaseDraft.case_id == pending[2]))
            assert note == "off topic"

        # Only approved drafts are left on the "approved" tab: no checkboxes.
        r = await c.get(url, params={"status": "approved"})
        assert not [i for i in parse(r.text).all("input") if i.get("name") == "id"]

        actions = [e.action for e in console_audit(sessions)]
        # One entry per transaction: an approval commits more than once.
        assert set(actions) == {"POST /console/p/{project}/generations/{generation_id}/review"}
        assert len(actions) >= 3


@pytest.mark.anyio
async def test_review_refusals_come_back_with_the_reason(sessions: sessionmaker[Session]) -> None:
    gid = await drafted(sessions)
    pending = drafts_by_status(sessions, gid)["pending"]
    url = f"{P}/generations/{gid}"
    review = f"{url}/review"
    async with loopback(sessions) as c:
        token = await token_of(c, url)
        r = await post(c, review, token, action="approve", id=pending[0])
        assert r.status_code == 303
        # Refusals come back on the page with the reason.
        r = await post(c, review, token, action="reject", id=pending[0])
        assert r.status_code == 409
        assert "already in version 2" in r.text
        r = await post(c, review, token, action="approve")
        assert r.status_code == 400
        assert "tick at least one draft" in r.text
        r = await post(c, review, token, action="explode", id=pending[0])
        assert r.status_code == 400
        r = await post(c, review, token, action="reject", id="nope")
        assert r.status_code == 404
        r = await post(c, f"{P}/generations/nowhere/review", token, action="approve_pending")
        assert r.status_code == 404
        assert console_audit(sessions) != []
        assert drafts_by_status(sessions, gid)["approved"] == [pending[0]]


@pytest.mark.anyio
async def test_a_viewer_sees_drafts_but_cannot_review_them(
    sessions: sessionmaker[Session],
) -> None:
    gid = await drafted(sessions)
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        r = await c.get(f"{P}/generations/{gid}")
        assert r.status_code == 200
        assert not [
            f for f in parse(r.text).all("form") if (f.get("action") or "").endswith("/review")
        ]
        r = await post(
            c,
            f"{P}/generations/{gid}/review",
            form_token(r),
            origin=ORIGIN,
            action="approve_pending",
        )
        assert r.status_code == 403
    assert "approved" not in drafts_by_status(sessions, gid)


def test_a_review_form_names_at_most_a_page_of_drafts(sessions: sessionmaker[Session]) -> None:
    import asyncio

    gid = asyncio.run(drafted(sessions))
    with sessions() as s, pytest.raises(Exception, match="at most"):
        draft_pages.review(
            s, gid, "reject", [f"d{n}" for n in range(draft_pages.DRAFTS_PER_PAGE + 1)], ""
        )
    with sessions() as s, pytest.raises(Exception, match="longer than"):
        draft_pages.review(s, gid, "approve_pending", [], "x" * 2001)


# Permissions and routes ---------------------------------------------------------------------


def test_the_pages_need_the_same_permissions_as_their_api_routes() -> None:
    table = authz.CONSOLE_ROUTES
    for path in (
        "/datasets",
        "/datasets/{name}",
        "/datasets/{name}/versions/{version}",
        "/datasets/{name}/diff",
    ):
        assert table[("GET", "/console/p/{project}" + path)] is Permission.DATASETS_READ
    assert authz.ROUTES[("GET", "/v1/datasets/{name}/diff")] is Permission.DATASETS_READ
    for path in ("/queues", "/queues/{queue}"):
        assert table[("GET", "/console/p/{project}" + path)] is Permission.ANNOTATIONS_READ
    for method in ("GET", "POST"):
        assert (
            table[(method, "/console/p/{project}/queues/{queue}/label")]
            is Permission.ANNOTATIONS_WRITE
        )
    assert (
        table[("POST", "/console/p/{project}/queues/{queue}/adjudicate")]
        is Permission.ANNOTATIONS_WRITE
    )
    assert (
        authz.ROUTES[("POST", "/v1/annotation-queues/{queue}/submit")]
        is Permission.ANNOTATIONS_WRITE
    )
    for path in ("/generations", "/generations/{generation_id}"):
        assert table[("GET", "/console/p/{project}" + path)] is Permission.GENERATIONS_READ
    assert table[("POST", "/console/p/{project}/generations/{generation_id}/review")] is (
        Permission.GENERATIONS_REVIEW
    )
    assert (
        authz.ROUTES[("POST", "/v1/generations/{generation_id}/approve")]
        is Permission.GENERATIONS_REVIEW
    )


@pytest.mark.anyio
async def test_a_role_without_the_permission_is_refused_every_new_page(
    sessions: sessionmaker[Session], two_versions: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    gid = await drafted(sessions)
    with sessions() as s:
        create_queue(s, QueueSpec(name="tone", dataset="support", labels=("a", "b")))
    stricter = dict.fromkeys(authz.CONSOLE_ROUTES, Permission.BUDGET_ADMIN)
    monkeypatch.setattr(authz, "CONSOLE_ROUTES", stricter)
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, VIC)).status_code == 303
        for url in (
            f"{P}/datasets",
            f"{P}/datasets/support",
            f"{P}/datasets/support/versions/1",
            f"{P}/datasets/support/diff",
            f"{P}/queues",
            f"{P}/queues/tone",
            f"{P}/queues/tone/label",
            f"{P}/generations",
            f"{P}/generations/{gid}",
        ):
            r = await c.get(url)
            assert r.status_code == 403, url
            assert "cannot open this page" in r.text
            assert "support" not in main_text(r)


def test_every_new_template_parses() -> None:
    from evalkit.console import env

    for name in (
        "datasets.html",
        "dataset.html",
        "dataset_version.html",
        "dataset_diff.html",
        "queues.html",
        "queue.html",
        "label.html",
        "generations.html",
        "generation.html",
    ):
        env.get_template(name)


def test_the_console_script_is_served_with_its_digest() -> None:
    script = FILES[SCRIPT_FILE]
    assert script.content_type == "text/javascript; charset=utf-8"
    body = script.body.decode()
    # It never evaluates text, and only clicks or focuses elements a page marked.
    for banned in ("eval(", "new Function", "innerHTML", "document.write", "setTimeout("):
        assert banned not in body
    assert "data-key" in body
    assert "data-check-all" in body
