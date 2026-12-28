"""Users, memberships, service accounts and API keys.

A *person* is one ``users`` row, named by email, whatever projects they
belong to. A *service account* is a user for CI and scripts: it belongs to
one project, is named within it, and can only be a member of that project.
A *membership* gives a user one role in one project (``evalkit.authz``).

An API key works for one user in one project. Its token,
``ek_<id>_<secret>``, is shown once when it is issued; only the SHA-256 of the
secret is stored. The secret is 256 random bits, so a fast hash is enough: a
slow password hash protects guessable secrets, and these cannot be guessed.
The id in front lets a request find its key with one primary-key read, and
lets people name a key (to list or revoke it) without holding its secret.

Every key expires: after 90 days unless given another lifetime, and after a
year at most. A key stops working when it expires, is revoked, its user is
disabled, or its user stops being a member of its project (which also revokes
it). A key may carry a role lower than its user's, for a read-only CI job; it
never carries more, because each request takes the lower of the key's role
and the user's role in the project at that moment, so a demotion takes effect
on the next request.

Except :func:`authenticate`, which looks a key up across every project, and
the functions on ``users`` alone, every function works in the project of the
session it is given (``evalkit.db.scoped``). The caller commits.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from evalkit.authz import Role, at_most, outranks, parse_role
from evalkit.db.models import ApiKey, Membership, User, WebSession, as_utc, utcnow
from evalkit.db.scoped import project_of, scope_of
from evalkit.errors import ConflictError, InvalidInputError, NotFoundError, PreconditionError

PERSON: Final = "person"
SERVICE: Final = "service"

TOKEN_PREFIX: Final = "ek_"  # noqa: S105 - a prefix, not a secret
DEFAULT_KEY_DAYS: Final = 90
MAX_KEY_DAYS: Final = 365
# last_used_at is written at most this often per key, so a busy key does not
# turn every request into a write.
LAST_USED_RESOLUTION: Final = timedelta(minutes=1)

_TOKEN: Final = re.compile(r"^ek_([0-9a-f]{16})_([A-Za-z0-9_-]{43})$")
_EMAIL: Final = re.compile(r"^[^@\s]{1,64}@[^@\s.][^@\s]{0,188}\.[^@\s]+$")
_SERVICE_NAME: Final = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?$")
MAX_NAME: Final = 128
# Compared against when a key id is unknown, so a miss costs what a hit does.
_DUMMY_DIGEST: Final = hashlib.sha256(b"evalkit: no such key").digest()


@dataclass(frozen=True)
class UserInfo:
    id: str
    kind: str
    email: str | None
    name: str
    project: str | None
    created_at: datetime
    disabled_at: datetime | None


@dataclass(frozen=True)
class MemberInfo:
    user: UserInfo
    role: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class KeyInfo:
    id: str
    user_id: str
    project: str
    name: str
    role: str | None
    created_by: str | None
    created_at: datetime
    expires_at: datetime
    revoked_at: datetime | None
    last_used_at: datetime | None

    def active(self, now: datetime) -> bool:
        return self.revoked_at is None and now < self.expires_at


@dataclass(frozen=True)
class IssuedKey:
    key: KeyInfo
    # The whole token; never stored and never shown again.
    token: str


@dataclass(frozen=True)
class Identity:
    """Who a request with a valid key, or a signed-in browser
    (``evalkit.oidc``, ``key`` None), acts as, in which project and role.
    ``role`` is None when the user is not a member of the project."""

    user: UserInfo
    key: KeyInfo | None
    project: str
    role: Role | None


def user_info(user: User) -> UserInfo:
    return UserInfo(
        user.id,
        user.kind,
        user.email,
        user.name,
        user.service_project_id,
        as_utc(user.created_at),
        None if user.disabled_at is None else as_utc(user.disabled_at),
    )


def key_info(key: ApiKey) -> KeyInfo:
    return KeyInfo(
        key.id,
        key.user_id,
        key.project_id,
        key.name,
        key.role,
        key.created_by,
        as_utc(key.created_at),
        as_utc(key.expires_at),
        None if key.revoked_at is None else as_utc(key.revoked_at),
        None if key.last_used_at is None else as_utc(key.last_used_at),
    )


def _member_info(m: Membership, user: User) -> MemberInfo:
    return MemberInfo(user_info(user), m.role, as_utc(m.created_at), as_utc(m.updated_at))


def normalize_email(email: str) -> str:
    value = email.strip().lower()
    if len(value) > 254 or not _EMAIL.fullmatch(value):
        raise InvalidInputError(f"{email!r} is not an email address")
    return value


def _display_name(name: str, fallback: str) -> str:
    value = name.strip() or fallback
    if len(value) > MAX_NAME:
        raise InvalidInputError(f"a name is at most {MAX_NAME} characters")
    return value


def _role(value: str | Role) -> Role:
    try:
        return parse_role(value)
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from None


# People ----------------------------------------------------------------------


def create_person(session: Session, email: str, name: str = "") -> UserInfo:
    """Add a person, named by ``email``."""
    address = normalize_email(email)
    if session.scalars(select(User.id).where(User.email == address)).first() is not None:
        raise ConflictError(f"user {address} already exists")
    user = User(
        id=uuid.uuid4().hex,
        kind=PERSON,
        email=address,
        name=_display_name(name, address.split("@")[0]),
    )
    session.add(user)
    try:
        session.flush()
    except IntegrityError:  # added by someone else meanwhile
        session.rollback()
        raise ConflictError(f"user {address} already exists") from None
    return user_info(user)


def _person_by_email(session: Session, email: str) -> User | None:
    return session.scalars(select(User).where(User.email == normalize_email(email))).first()


def find_user(session: Session, ref: str) -> User:
    """The user whose id or email is ``ref``, or the service account of the
    session's project with that name."""
    ref = ref.strip()
    found = session.get(User, ref) if 0 < len(ref) <= 32 else None
    if found is None and "@" in ref:
        found = session.scalars(select(User).where(User.email == ref.lower())).first()
    if found is None and _SERVICE_NAME.fullmatch(ref):
        project = scope_of(session)
        if isinstance(project, str):
            found = session.scalars(
                select(User).where(
                    User.kind == SERVICE, User.service_project_id == project, User.name == ref
                )
            ).first()
    if found is None:
        raise NotFoundError(f"user {ref} not found")
    return found


def list_users(session: Session) -> list[UserInfo]:
    """Every user, people first by email, then service accounts by project."""
    rows = session.scalars(
        select(User).order_by(User.kind, User.service_project_id, User.email, User.name)
    )
    return [user_info(u) for u in rows]


def set_disabled(
    session: Session, ref: str, disabled: bool, now: datetime | None = None
) -> UserInfo:
    """Disable a user, which stops every key of theirs at once and ends their
    sign-in sessions for good, or enable them again (their keys that have not
    expired or been revoked work again; their sessions do not, so a browser
    signs in again)."""
    user = find_user(session, ref)
    if disabled and user.disabled_at is None:
        user.disabled_at = stamp = now or utcnow()
        session.execute(
            update(WebSession)
            .where(WebSession.user_id == user.id, WebSession.revoked_at.is_(None))
            .values(revoked_at=stamp)
        )
    elif not disabled:
        user.disabled_at = None
    session.flush()
    return user_info(user)


# Members ---------------------------------------------------------------------


def list_members(session: Session) -> list[MemberInfo]:
    rows = session.execute(
        select(Membership, User)
        .join(User, User.id == Membership.user_id)
        .order_by(User.kind, User.email, User.name)
    )
    return [_member_info(m, u) for m, u in rows]


def role_of(session: Session, user_id: str) -> Role | None:
    """The user's role in the session's project, if they are a member."""
    found = session.get(Membership, (project_of(session), user_id))
    return None if found is None else Role(found.role)


def _admins(session: Session) -> list[str]:
    return list(
        session.scalars(
            select(Membership.user_id).where(Membership.role == Role.ADMIN).with_for_update()
        )
    )


def _keep_an_admin(session: Session, user_id: str) -> None:
    """Refuse a change that would leave a project that has an admin without one."""
    if _admins(session) == [user_id]:
        raise PreconditionError("this is the project's last admin; make someone else admin first")


def set_role(
    session: Session, user_id: str, role: str | Role, now: datetime | None = None
) -> MemberInfo:
    """Make the user a member of the session's project with ``role``, or
    change their role there."""
    chosen = _role(role)
    project = project_of(session)
    user = session.get(User, user_id)
    if user is None:
        raise NotFoundError(f"user {user_id} not found")
    if user.kind == SERVICE and user.service_project_id != project:
        raise InvalidInputError(
            f"service account {user.name} belongs to project {user.service_project_id}"
        )
    member = session.get(Membership, (project, user_id))
    stamp = now or utcnow()
    if member is None:
        member = Membership(user_id=user_id, role=chosen, created_at=stamp, updated_at=stamp)
        session.add(member)
    elif member.role != chosen:
        if member.role == Role.ADMIN:
            _keep_an_admin(session, user_id)
        member.role = chosen
        member.updated_at = stamp
    try:
        session.flush()
    except IntegrityError:  # added by someone else meanwhile
        session.rollback()
        raise ConflictError(f"user {user_id} was added to this project meanwhile") from None
    return _member_info(member, user)


def change_role(
    session: Session, user_id: str, role: str | Role, now: datetime | None = None
) -> MemberInfo:
    """Change the role of a member of the session's project. Unlike
    :func:`set_role`, never adds anyone: a user who is not a member is not
    found, whatever other project they belong to, so an admin of one project
    cannot learn about or pull in a user of another by guessing their id.
    People join a project by email (:func:`add_person`)."""
    if session.get(Membership, (project_of(session), user_id)) is None:
        raise NotFoundError(f"user {user_id} is not a member of this project")
    return set_role(session, user_id, role, now)


def add_person(session: Session, email: str, role: str | Role, name: str = "") -> MemberInfo:
    """Make the person with ``email`` a member with ``role``, adding them as a
    user first if evalkit does not know them yet."""
    chosen = _role(role)
    user = _person_by_email(session, email)
    user_id = create_person(session, email, name).id if user is None else user.id
    return set_role(session, user_id, chosen)


def remove_member(session: Session, user_id: str, now: datetime | None = None) -> int:
    """Remove the user from the session's project and revoke their keys
    there. Returns how many keys were revoked."""
    member = session.get(Membership, (project_of(session), user_id))
    if member is None:
        raise NotFoundError(f"user {user_id} is not a member of this project")
    if member.role == Role.ADMIN:
        _keep_an_admin(session, user_id)
    stamp = now or utcnow()
    revoked = 0
    for key in session.scalars(
        select(ApiKey).where(ApiKey.user_id == user_id, ApiKey.revoked_at.is_(None))
    ):
        key.revoked_at = stamp
        revoked += 1
    session.delete(member)
    session.flush()
    return revoked


def create_service_account(session: Session, name: str, role: str | Role) -> MemberInfo:
    """A service account of the session's project, a member of it with
    ``role``. Its name is unique in the project."""
    chosen = _role(role)
    project = project_of(session)
    if not _SERVICE_NAME.fullmatch(name):
        raise InvalidInputError(
            f"service account {name!r}: 1 to 64 lowercase letters, digits, dots, hyphens "
            "and underscores, starting and ending with a letter or digit"
        )
    taken = session.scalars(
        select(User.id).where(User.service_project_id == project, User.name == name)
    ).first()
    if taken is not None:
        raise ConflictError(f"service account {name} already exists in this project")
    user = User(id=uuid.uuid4().hex, kind=SERVICE, name=name, service_project_id=project)
    session.add(user)
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        raise ConflictError(f"service account {name} already exists in this project") from None
    return set_role(session, user.id, chosen)


# Keys ------------------------------------------------------------------------


def _digest(secret: str) -> bytes:
    return hashlib.sha256(secret.encode()).digest()


def issue_key(
    session: Session,
    user_id: str,
    *,
    name: str = "",
    days: int = DEFAULT_KEY_DAYS,
    role: str | Role | None = None,
    created_by: str | None = None,
    now: datetime | None = None,
) -> IssuedKey:
    """Issue a key for the user in the session's project, which they must be
    a member of. ``role`` caps their role for requests made with the key and
    may not exceed it."""
    if not 1 <= days <= MAX_KEY_DAYS:
        raise InvalidInputError(f"a key lasts 1 to {MAX_KEY_DAYS} days")
    user = session.get(User, user_id)
    if user is None:
        raise NotFoundError(f"user {user_id} not found")
    held = role_of(session, user_id)
    if held is None:
        # Not found, as for an unknown id: a user of another project is not
        # this project's to know about, disabled or not.
        raise NotFoundError(f"user {user_id} is not a member of this project")
    if user.disabled_at is not None:
        raise PreconditionError(f"user {user_id} is disabled")
    cap = None if role is None else _role(role)
    if cap is not None and outranks(cap, held):
        raise InvalidInputError(f"a key cannot carry {cap}: the user is {held} in this project")
    stamp = now or utcnow()
    secret = secrets.token_urlsafe(32)
    key = ApiKey(
        id=secrets.token_hex(8),
        user_id=user_id,
        name=_display_name(name, "key"),
        digest=_digest(secret),
        role=cap,
        created_by=created_by,
        created_at=stamp,
        expires_at=stamp + timedelta(days=days),
    )
    session.add(key)
    session.flush()
    return IssuedKey(key_info(key), f"{TOKEN_PREFIX}{key.id}_{secret}")


def list_keys(session: Session, user_id: str | None = None) -> list[KeyInfo]:
    """The session's project's keys, newest first; only ``user_id``'s if given."""
    query = select(ApiKey).order_by(ApiKey.created_at.desc(), ApiKey.id)
    if user_id is not None:
        query = query.where(ApiKey.user_id == user_id)
    return [key_info(k) for k in session.scalars(query)]


def get_key(session: Session, key_id: str) -> KeyInfo:
    key = session.get(ApiKey, key_id) if 0 < len(key_id) <= 16 else None
    if key is None:
        raise NotFoundError(f"key {key_id} not found")
    return key_info(key)


def revoke_key(session: Session, key_id: str, now: datetime | None = None) -> KeyInfo:
    """Revoke a key of the session's project. Revoking it again changes nothing."""
    key = session.get(ApiKey, key_id) if 0 < len(key_id) <= 16 else None
    if key is None:
        raise NotFoundError(f"key {key_id} not found")
    if key.revoked_at is None:
        key.revoked_at = now or utcnow()
        session.flush()
    return key_info(key)


def looks_like_key(token: str) -> bool:
    return token.startswith(TOKEN_PREFIX)


def authenticate(session: Session, token: str, now: datetime | None = None) -> Identity | None:
    """The identity a key token stands for, or None when it is malformed,
    unknown, wrong, revoked, expired, or its user is disabled.

    ``session`` must be able to read every project (``ALL_PROJECTS``): the key
    names its own project. Records when the key was last used, at most once a
    minute; the caller commits."""
    match = _TOKEN.fullmatch(token)
    if match is None:
        return None
    key_id, secret = match.groups()
    key = session.get(ApiKey, key_id)
    known = _DUMMY_DIGEST if key is None else key.digest
    if not hmac.compare_digest(_digest(secret), known) or key is None:
        return None
    stamp = now or utcnow()
    if key.revoked_at is not None or as_utc(key.expires_at) <= stamp:
        return None
    user = session.get(User, key.user_id)
    if user is None or user.disabled_at is not None:
        return None
    member = session.get(Membership, (key.project_id, key.user_id))
    role = None
    if member is not None:
        role = at_most(Role(member.role), None if key.role is None else Role(key.role))
    if key.last_used_at is None or stamp - as_utc(key.last_used_at) >= LAST_USED_RESOLUTION:
        key.last_used_at = stamp
        session.flush()
    return Identity(user_info(user), key_info(key), key.project_id, role)


__all__ = [
    "DEFAULT_KEY_DAYS",
    "LAST_USED_RESOLUTION",
    "MAX_KEY_DAYS",
    "PERSON",
    "SERVICE",
    "Identity",
    "IssuedKey",
    "KeyInfo",
    "MemberInfo",
    "UserInfo",
    "add_person",
    "authenticate",
    "change_role",
    "create_person",
    "create_service_account",
    "find_user",
    "get_key",
    "issue_key",
    "key_info",
    "list_keys",
    "list_members",
    "list_users",
    "looks_like_key",
    "normalize_email",
    "remove_member",
    "revoke_key",
    "role_of",
    "set_disabled",
    "set_role",
    "user_info",
]
