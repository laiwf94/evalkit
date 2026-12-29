"""The console's dataset pages: the project's datasets, a dataset's versions
with their lineage, one version's cases, and the diff between two versions.

The version log and the diff come from :mod:`evalkit.dataset_edits`, the same
code as ``evalkit dataset log`` and ``GET /v1/datasets/{name}/diff``. The diff
page reads each version's (case id, case hash) pairs to find what was added,
removed and changed, and reads in full only the cases on the page, so a diff
of two large versions costs two narrow scans and one page of cases.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Annotated, Any, Final, Literal
from urllib.parse import urlencode

from fastapi import Path, Query, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalkit.console import ProjectView, _Page, _services, diffs, open_project, render, viewer_of
from evalkit.console.runs import MAX_PAGE, _pages, _shown, _when
from evalkit.dataset_edits import (
    FieldChange,
    VersionInfo,
    cases_by_id,
    dataset_log,
    diff_cases,
)
from evalkit.datasets import Case, case_hashes, get_dataset
from evalkit.db.models import Dataset, DatasetCase
from evalkit.db.scoped import using
from evalkit.errors import InvalidInputError, NotFoundError

DATASETS_PER_PAGE: Final = 50
CASES_PER_PAGE: Final = 25
DiffShow = Literal["changed", "added", "removed"]
Page = Annotated[int, Query(ge=1, le=MAX_PAGE)]
Version = Annotated[int | None, Query(ge=1, le=10_000_000)]


# The datasets list ------------------------------------------------------------


@dataclass(frozen=True)
class DatasetRow:
    name: str
    versions: int
    latest: int
    cases: int
    description: str
    updated: str
    url: str


@dataclass(frozen=True)
class DatasetList:
    datasets: list[DatasetRow]
    page: int
    has_more: bool


def list_datasets(
    session: Session, project: ProjectView, *, name: str = "", page: int = 1
) -> DatasetList:
    """The project's datasets by name, each with its newest version."""
    newest = select(
        Dataset.name.label("name"),
        func.max(Dataset.version).label("latest"),
        func.count(Dataset.id).label("versions"),
    ).group_by(Dataset.name)
    if name:
        newest = newest.where(Dataset.name.contains(name, autoescape=True))
    grouped = newest.subquery()
    rows = session.execute(
        select(Dataset, grouped.c.versions)
        .join(grouped, (Dataset.name == grouped.c.name) & (Dataset.version == grouped.c.latest))
        .order_by(Dataset.name)
        .offset((page - 1) * DATASETS_PER_PAGE)
        .limit(DATASETS_PER_PAGE + 1)
    ).all()
    return DatasetList(
        [
            DatasetRow(
                name=ds.name,
                versions=int(versions),
                latest=ds.version,
                cases=ds.case_count,
                description=ds.description,
                updated=_when(ds.created_at),
                url=f"{project.url}/datasets/{ds.name}",
            )
            for ds, versions in rows[:DATASETS_PER_PAGE]
        ],
        page,
        len(rows) > DATASETS_PER_PAGE,
    )


# A dataset's versions ------------------------------------------------------------


@dataclass(frozen=True)
class VersionRow:
    info: VersionInfo
    created: str
    url: str
    diff_url: str  # from its parent (or the version before), "" for the first


@dataclass(frozen=True)
class DatasetView:
    name: str
    url: str
    versions: list[VersionRow]


def dataset_view(session: Session, project: ProjectView, name: str) -> DatasetView:
    url = f"{project.url}/datasets/{name}"
    rows = []
    for info in dataset_log(session, name):
        parent = info.parent_version
        if parent is None and info.version > 1:
            parent = info.version - 1
        diff_url = ""
        if parent is not None:
            diff_url = f"{url}/diff?" + urlencode({"from": parent, "to": info.version})
        rows.append(
            VersionRow(
                info=info,
                created=_when(info.created_at),
                url=f"{url}/versions/{info.version}",
                diff_url=diff_url,
            )
        )
    return DatasetView(name, url, rows)


# One version's cases ---------------------------------------------------------------


@dataclass(frozen=True)
class Shown:
    text: str
    cut: bool


def _show(value: Any) -> Shown:
    text, cut = _shown(value)
    return Shown(text, cut)


@dataclass(frozen=True)
class CaseRow:
    id: str
    input: Shown
    expected: Shown
    tags: list[str]
    split: str
    metadata: Shown


@dataclass(frozen=True)
class VersionView:
    name: str
    version: int
    latest: int
    content_hash: str
    case_count: int
    note: str
    description: str
    created: str
    url: str
    dataset_url: str
    splits: list[str]
    cases: list[CaseRow]
    total: int  # cases matching the filters
    page: int
    pages: int


def _row(case: Case) -> CaseRow:
    return CaseRow(
        id=case.id,
        input=_show(case.input),
        expected=_show(case.expected),
        tags=list(case.tags),
        split=case.split or "",
        metadata=_show(case.metadata or None),
    )


def _case_of(row: DatasetCase) -> Case:
    return Case(
        id=row.case_id,
        input=row.input,
        expected=row.expected,
        tags=tuple(row.tags),
        split=row.split,
        metadata=row.meta,
    )


def version_view(
    session: Session,
    project: ProjectView,
    name: str,
    version: int,
    *,
    search: str = "",
    split: str = "",
    tag: str = "",
    page: int = 1,
) -> VersionView:
    """One page of a version's cases in their order, filtered by part of the
    case id, an exact split and a tag the case carries."""
    ds = get_dataset(session, name, version)
    latest = get_dataset(session, name)
    where = DatasetCase.dataset_id == ds.id
    if search:
        where = where & DatasetCase.case_id.contains(search, autoescape=True)
    if split:
        where = where & (DatasetCase.split == split)
    start = (page - 1) * CASES_PER_PAGE
    if tag:
        # Tags are a JSON list, so the tag filter runs here: one pass over
        # (position, tags), keeping only the positions on the page.
        wanted: list[int] = []
        total = 0
        for position, tags in session.execute(
            select(DatasetCase.position, DatasetCase.tags)
            .where(where)
            .order_by(DatasetCase.position)
            .execution_options(yield_per=5_000)
        ):
            if tag in tags:
                if start <= total < start + CASES_PER_PAGE:
                    wanted.append(int(position))
                total += 1
        found = (
            list(
                session.scalars(
                    select(DatasetCase)
                    .where(DatasetCase.dataset_id == ds.id, DatasetCase.position.in_(wanted))
                    .order_by(DatasetCase.position)
                )
            )
            if wanted
            else []
        )
    else:
        total = int(session.scalar(select(func.count(DatasetCase.id)).where(where)) or 0)
        found = list(
            session.scalars(
                select(DatasetCase)
                .where(where)
                .order_by(DatasetCase.position)
                .offset(start)
                .limit(CASES_PER_PAGE)
            )
        )
    splits = sorted(
        s
        for s in session.scalars(
            select(DatasetCase.split).where(DatasetCase.dataset_id == ds.id).distinct()
        )
        if s is not None
    )
    dataset_url = f"{project.url}/datasets/{name}"
    return VersionView(
        name=ds.name,
        version=ds.version,
        latest=latest.version,
        content_hash=ds.content_hash,
        case_count=ds.case_count,
        note=ds.note,
        description=ds.description,
        created=_when(ds.created_at),
        url=f"{dataset_url}/versions/{ds.version}",
        dataset_url=dataset_url,
        splits=splits,
        cases=[_row(_case_of(r)) for r in found],
        total=total,
        page=page,
        pages=_pages(total, CASES_PER_PAGE),
    )


# The diff of two versions -------------------------------------------------------------


@dataclass(frozen=True)
class FieldView:
    path: str
    kind: str  # added, removed or changed
    before: Shown
    after: Shown
    diff: diffs.TextDiff | None  # for a changed string


@dataclass(frozen=True)
class ChangedCase:
    id: str
    fields: list[FieldView]


@dataclass(frozen=True)
class DiffView:
    name: str
    url: str
    dataset_url: str
    from_version: int
    to_version: int
    from_hash: str
    to_hash: str
    versions: list[int]
    added: int
    removed: int
    changed: int
    unchanged: int
    show: DiffShow
    changed_cases: list[ChangedCase]
    cases: list[CaseRow]  # the added or removed cases on the page
    page: int
    pages: int

    def query(self, **changes: Any) -> str:
        fields: dict[str, Any] = {
            "from": self.from_version,
            "to": self.to_version,
            "show": self.show,
            "page": self.page,
        }
        fields.update(changes)
        return urlencode({k: v for k, v in fields.items() if v is not None})


def _field(change: FieldChange) -> FieldView:
    text_diff = None
    if (
        change.kind == "changed"
        and isinstance(change.before, str)
        and isinstance(change.after, str)
    ):
        text_diff = diffs.diff(change.before, change.after)
    return FieldView(
        path=change.path,
        kind=change.kind,
        before=_show(change.before) if change.kind != "added" else Shown("", False),
        after=_show(change.after) if change.kind != "removed" else Shown("", False),
        diff=text_diff,
    )


def diff_view(
    session: Session,
    project: ProjectView,
    name: str,
    from_version: int | None,
    to_version: int | None,
    *,
    show: DiffShow = "changed",
    page: int = 1,
) -> DiffView:
    """What changed between two versions, one page of one kind of change at a
    time. Without ``to`` it is the newest version; without ``from``, the
    parent of ``to`` (or the version before it)."""
    new = get_dataset(session, name, to_version)
    if from_version is None:
        parent = None if new.parent_id is None else session.get(Dataset, new.parent_id)
        if parent is not None:
            from_version = parent.version
        elif new.version > 1:
            from_version = new.version - 1
        else:
            raise InvalidInputError(
                f"version {new.version} of {name!r} is the first; choose two versions to compare"
            )
    old = get_dataset(session, name, from_version)
    before, after = case_hashes(session, old.id), case_hashes(session, new.id)
    added = sorted(k for k in after if k not in before)
    removed = sorted(k for k in before if k not in after)
    changed = sorted(k for k, h in after.items() if k in before and before[k] != h)
    chosen = {"changed": changed, "added": added, "removed": removed}[show]
    start = (page - 1) * CASES_PER_PAGE
    on_page = chosen[start : start + CASES_PER_PAGE]
    changed_cases: list[ChangedCase] = []
    rows: list[CaseRow] = []
    if show == "changed":
        old_cases = cases_by_id(session, old, set(on_page))
        new_cases = cases_by_id(session, new, set(on_page))
        changed_cases = [
            ChangedCase(k, [_field(c) for c in diff_cases(old_cases[k], new_cases[k])])
            for k in on_page
        ]
    else:
        source = cases_by_id(session, new if show == "added" else old, set(on_page))
        rows = [_row(source[k]) for k in on_page]
    dataset_url = f"{project.url}/datasets/{name}"
    versions = sorted(
        session.scalars(select(Dataset.version).where(Dataset.name == name)), reverse=True
    )
    return DiffView(
        name=name,
        url=f"{dataset_url}/diff",
        dataset_url=dataset_url,
        from_version=old.version,
        to_version=new.version,
        from_hash=old.content_hash,
        to_hash=new.content_hash,
        versions=versions,
        added=len(added),
        removed=len(removed),
        changed=len(changed),
        unchanged=sum(1 for k, h in after.items() if before.get(k) == h),
        show=show,
        changed_cases=changed_cases,
        cases=rows,
        page=page,
        pages=_pages(len(chosen), CASES_PER_PAGE),
    )


# Pages --------------------------------------------------------------------------------


def _check_name(name: str) -> None:
    if len(name) > 128:
        raise NotFoundError(f"dataset {name[:128]!r} not found")


async def datasets_page(
    request: Request,
    project: str,
    *,
    name: Annotated[str, Query(max_length=128)] = "",
    page: Page = 1,
) -> Response:
    """The project's datasets, by name, with their newest versions."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    svc = _services(request)

    def load() -> DatasetList:
        with using(found.id), svc.sessions() as session:
            return list_datasets(session, found, name=name.strip(), page=page)

    listing = await asyncio.to_thread(load)
    return render(
        request,
        "datasets.html",
        {"project": found, "page": "datasets", "listing": listing, "name": name},
        viewer=viewer,
    )


async def dataset_page(request: Request, project: str, name: str) -> Response:
    """A dataset's versions, newest first, with how each changed its parent."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    _check_name(name)
    svc = _services(request)

    def load() -> DatasetView:
        with using(found.id), svc.sessions() as session:
            return dataset_view(session, found, name)

    view = await asyncio.to_thread(load)
    return render(
        request,
        "dataset.html",
        {"project": found, "page": "datasets", "dataset": view},
        viewer=viewer,
    )


async def version_page(
    request: Request,
    project: str,
    name: str,
    version: Annotated[int, Path(ge=1, le=10_000_000)],
    *,
    q: Annotated[str, Query(max_length=256)] = "",
    split: Annotated[str, Query(max_length=64)] = "",
    tag: Annotated[str, Query(max_length=64)] = "",
    page: Page = 1,
) -> Response:
    """One version's cases, a page at a time."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    _check_name(name)
    svc = _services(request)

    def load() -> VersionView:
        with using(found.id), svc.sessions() as session:
            return version_view(
                session,
                found,
                name,
                version,
                search=q.strip(),
                split=split,
                tag=tag.strip(),
                page=page,
            )

    view = await asyncio.to_thread(load)
    query = urlencode({k: v for k, v in (("q", q), ("split", split), ("tag", tag)) if v})
    return render(
        request,
        "dataset_version.html",
        {
            "project": found,
            "page": "datasets",
            "version": view,
            "q": q,
            "split": split,
            "tag": tag,
            "query": query,
        },
        viewer=viewer,
    )


async def diff_page(
    request: Request,
    project: str,
    name: str,
    *,
    from_version: Annotated[Version, Query(alias="from")] = None,
    to_version: Annotated[Version, Query(alias="to")] = None,
    show: DiffShow = "changed",
    page: Page = 1,
) -> Response:
    """Two versions of a dataset: the cases added, removed and changed, and
    each changed case field by field, with a word diff of changed text."""
    try:
        viewer = await viewer_of(request)
        found = await open_project(request, viewer, project)
    except _Page as stop:
        return stop.response
    _check_name(name)
    svc = _services(request)

    def load() -> DiffView:
        with using(found.id), svc.sessions() as session:
            return diff_view(session, found, name, from_version, to_version, show=show, page=page)

    view = await asyncio.to_thread(load)
    return render(
        request,
        "dataset_diff.html",
        {"project": found, "page": "datasets", "diff": view},
        viewer=viewer,
    )


__all__ = [
    "CASES_PER_PAGE",
    "DATASETS_PER_PAGE",
    "DatasetList",
    "DatasetView",
    "DiffView",
    "VersionView",
    "dataset_page",
    "dataset_view",
    "datasets_page",
    "diff_page",
    "diff_view",
    "list_datasets",
    "version_page",
    "version_view",
]
