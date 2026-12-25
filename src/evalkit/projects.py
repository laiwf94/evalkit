"""Projects: creating, listing and resolving them.

A project is a separate space of datasets, runs, prompts, traces and
everything derived from them (``evalkit.db.scoped``). People name a project by
its slug; its id is the slug it was created with, so the id stays fixed and
short enough for every key it leads. ``resolve`` accepts either.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from evalkit.db.models import Project, as_utc
from evalkit.db.scoped import find_project
from evalkit.errors import ConflictError, InvalidInputError, NotFoundError

SLUG = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?$")
MAX_NAME = 128


@dataclass(frozen=True)
class ProjectInfo:
    id: str
    slug: str
    name: str
    created_at: datetime


def info(project: Project) -> ProjectInfo:
    return ProjectInfo(project.id, project.slug, project.name, as_utc(project.created_at))


def validate_slug(slug: str) -> str:
    if not SLUG.fullmatch(slug):
        raise InvalidInputError(
            f"project slug {slug!r}: 1 to 32 lowercase letters, digits and inner hyphens"
        )
    return slug


def create_project(session: Session, slug: str, name: str = "") -> ProjectInfo:
    """Create a project whose id and slug are ``slug``. The caller commits."""
    validate_slug(slug)
    name = name.strip() or slug
    if len(name) > MAX_NAME:
        raise InvalidInputError(f"a project name is at most {MAX_NAME} characters")
    if find_project(session, slug) is not None:
        raise ConflictError(f"project {slug} already exists")
    project = Project(id=slug, slug=slug, name=name)
    session.add(project)
    try:
        session.flush()
    except IntegrityError:  # created by someone else meanwhile
        session.rollback()
        raise ConflictError(f"project {slug} already exists") from None
    return info(project)


def list_projects(session: Session) -> list[ProjectInfo]:
    return [info(p) for p in session.scalars(select(Project).order_by(Project.slug))]


def resolve(session: Session, ref: str) -> str:
    """The id of the project whose id or slug is ``ref``."""
    found = find_project(session, ref.strip())
    if found is None:
        raise NotFoundError(f"project {ref} not found")
    return found.id


__all__ = ["ProjectInfo", "create_project", "list_projects", "resolve", "validate_slug"]
