"""Users, memberships, service accounts, API keys and the permission per
route (``evalkit.accounts``, ``evalkit.authz``), in the library, the API and
the CLI."""

import hashlib
import io
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import accounts, authz
from evalkit.accounts import (
    LAST_USED_RESOLUTION,
    add_person,
    authenticate,
    create_person,
    create_service_account,
    find_user,
    get_key,
    issue_key,
    list_keys,
    list_members,
    list_users,
    remove_member,
    revoke_key,
    role_of,
    set_disabled,
    set_role,
)
from evalkit.api import create_app
from evalkit.authz import ROUTES, Permission, Role, at_most, check_routes, parse_role
from evalkit.cli import main
from evalkit.config import ConfigError, Settings
from evalkit.db.models import ApiKey, Membership, utcnow
from evalkit.db.scoped import ALL_PROJECTS, Scope, using
from evalkit.errors import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    PreconditionError,
)
from evalkit.projects import create_project
from tests.fake_anthropic import FakeAnthropic

OPERATOR_TOKEN = "operator-token-0123456789"
CASES = "\n".join(
    json.dumps({"id": f"c{i}", "input": {"q": str(i)}, "expected": str(i)}) for i in range(3)
)


@pytest.fixture
def other(sessions: sessionmaker[Session]) -> str:
    with sessions() as s:
        create_project(s, "other")
        s.commit()
    return "other"


def opened(sessions: sessionmaker[Session], project: Scope = "default") -> Session:
    with using(project):
        return sessions()


# Roles and the route table ---------------------------------------------------


def test_roles_are_ordered_and_nested() -> None:
    assert parse_role(" Editor ") is Role.EDITOR
    with pytest.raises(ValueError, match="viewer, editor, admin"):
        parse_role("owner")
    assert at_most(Role.ADMIN, Role.VIEWER) is Role.VIEWER
    assert at_most(Role.VIEWER, Role.ADMIN) is Role.VIEWER
    assert at_most(Role.EDITOR, None) is Role.EDITOR
    viewer, editor, admin = (authz.ROLE_PERMISSIONS[r] for r in authz.ROLES)
    assert viewer < editor < admin
    assert Permission.METRICS_READ not in admin
    assert frozenset(Permission) == authz.OPERATOR_PERMISSIONS
    # Every write needs more than viewer; every GET is open to viewers.
    for (method, path), permission in ROUTES.items():
        if method == "GET" and path != "/metrics":
            assert permission in viewer, path
    assert {p for (m, _), p in ROUTES.items() if m != "GET"} & viewer <= {
        Permission.RUNS_READ,
        Permission.KEYS_OWN,
    }


def test_check_routes_refuses_gaps_both_ways() -> None:
    every = [
        *ROUTES,
        *authz.CONSOLE_ROUTES,
        *authz.CONSOLE_SIGNED_IN,
        *authz.PUBLIC,
        ("HEAD", "/healthz"),
    ]
    check_routes(every)
    with pytest.raises(RuntimeError, match=r"without a permission.*'/v1/new'"):
        check_routes([*every, ("POST", "/v1/new")])
    with pytest.raises(RuntimeError, match=r"does not have.*'/v1/plan'"):
        check_routes([r for r in every if r != ("POST", "/v1/plan")])
    assert authz.permission_for("get", "/v1/runs") is Permission.RUNS_READ
    assert authz.permission_for("GET", "/v1/nowhere") is None


def test_the_app_declares_exactly_the_routes_in_the_table(engine: Engine) -> None:
    app = create_app(Settings.from_env({"EVALKIT_API_TOKENS": OPERATOR_TOKEN}))
    from evalkit.api import _declared_routes

    declared = {(m, p) for m, p in _declared_routes(app)}
    # The sign-in routes, and the console's sign-out, are served only with
    # EVALKIT_OIDC_FILE (tests/test_oidc.py checks the app with them).
    with_sign_in = set(authz.SIGN_IN) | {("POST", "/console/sign-out")}
    assert declared == (
        set(ROUTES)
        | set(authz.CONSOLE_ROUTES)
        | authz.CONSOLE_SIGNED_IN
        | (set(authz.PUBLIC) - with_sign_in)
    )


# People, members, service accounts -------------------------------------------


def test_people_are_shared_and_named_by_email(sessions: sessionmaker[Session], other: str) -> None:
    with opened(sessions) as s:
        ann = create_person(s, "  Ann@Example.COM ", "Ann")
        assert (ann.email, ann.name, ann.kind, ann.project) == (
            "ann@example.com",
            "Ann",
            "person",
            None,
        )
        assert create_person(s, "bo@example.com").name == "bo"
        with pytest.raises(ConflictError):
            create_person(s, "ANN@example.com")
        for bad in ("ann", "a@b", "@example.com", "a b@example.com"):
            with pytest.raises(InvalidInputError, match="not an email"):
                create_person(s, bad)
        with pytest.raises(InvalidInputError, match="at most 128"):
            create_person(s, "long@example.com", "x" * 129)
        set_role(s, ann.id, "admin")
        s.commit()
    with opened(sessions, other) as s:
        # The same person joins another project with another role.
        assert add_person(s, "ann@example.com", Role.VIEWER).user.id == ann.id
        s.commit()
        assert role_of(s, ann.id) is Role.VIEWER
        assert find_user(s, ann.id).email == "ann@example.com"
        assert find_user(s, "ANN@example.com").id == ann.id
        with pytest.raises(NotFoundError):
            find_user(s, "nobody@example.com")
    with opened(sessions) as s:
        assert role_of(s, ann.id) is Role.ADMIN
        assert [u.email for u in list_users(s)] == ["ann@example.com", "bo@example.com"]


def test_service_accounts_belong_to_one_project(
    sessions: sessionmaker[Session], other: str
) -> None:
    with opened(sessions) as s:
        ci = create_service_account(s, "ci.github", "editor")
        s.commit()
        assert (ci.user.kind, ci.user.project, ci.role) == ("service", "default", "editor")
        assert find_user(s, "ci.github").id == ci.user.id
        with pytest.raises(ConflictError):
            create_service_account(s, "ci.github", "viewer")
        for bad in ("CI", "-ci", "ci-", "a" * 65, "c i"):
            with pytest.raises(InvalidInputError, match="service account"):
                create_service_account(s, bad, "viewer")
        with pytest.raises(InvalidInputError, match="viewer, editor, admin"):
            create_service_account(s, "x", "owner")
    with opened(sessions, other) as s:
        # Named within its project: the other project has none of that name,
        # can have its own, and cannot make the first one a member.
        with pytest.raises(NotFoundError):
            find_user(s, "ci.github")
        assert create_service_account(s, "ci.github", "viewer").user.id != ci.user.id
        s.commit()
        with pytest.raises(InvalidInputError, match="belongs to project default"):
            set_role(s, ci.user.id, "viewer")


def test_roles_change_and_a_project_keeps_an_admin(sessions: sessionmaker[Session]) -> None:
    with opened(sessions) as s:
        ann = add_person(s, "ann@example.com", "admin").user
        bo = add_person(s, "bo@example.com", "viewer").user
        s.commit()
        with pytest.raises(PreconditionError, match="last admin"):
            set_role(s, ann.id, "editor")
        with pytest.raises(PreconditionError, match="last admin"):
            remove_member(s, ann.id)
        before = list_members(s)[1].updated_at
        promoted = set_role(s, bo.id, Role.ADMIN, now=utcnow() + timedelta(seconds=5))
        assert promoted.updated_at > before
        assert set_role(s, ann.id, "editor").role == "editor"
        s.commit()
        assert [(m.user.email, m.role) for m in list_members(s)] == [
            ("ann@example.com", "editor"),
            ("bo@example.com", "admin"),
        ]
        # Setting the same role again changes nothing.
        assert set_role(s, ann.id, "editor").updated_at == list_members(s)[0].updated_at
        with pytest.raises(NotFoundError):
            set_role(s, "f" * 32, "viewer")
        with pytest.raises(NotFoundError, match="not a member"):
            remove_member(s, "f" * 32)
        assert remove_member(s, ann.id) == 0
        s.commit()
        assert role_of(s, ann.id) is None


# Keys ------------------------------------------------------------------------


def test_a_key_is_stored_as_a_hash_and_shown_once(sessions: sessionmaker[Session]) -> None:
    with opened(sessions) as s:
        ann = add_person(s, "ann@example.com", "editor").user
        issued = issue_key(s, ann.id, name="laptop", created_by=ann.id)
        s.commit()
    assert re.fullmatch(r"ek_[0-9a-f]{16}_[A-Za-z0-9_-]{43}", issued.token)
    key_id, secret = issued.token[3:19], issued.token[20:]
    assert issued.key.id == key_id
    assert issued.key.expires_at - issued.key.created_at == timedelta(days=90)
    with opened(sessions) as s:
        row = s.get(ApiKey, key_id)
        assert row is not None
        assert row.digest == hashlib.sha256(secret.encode()).digest()
        stored = [str(v) for v in vars(row).values()]
        assert not any(secret in v or issued.token in v for v in stored)
        assert [k.name for k in list_keys(s)] == ["laptop"]
        assert list_keys(s, "f" * 32) == []


def test_keys_need_membership_and_never_exceed_the_role(sessions: sessionmaker[Session]) -> None:
    with opened(sessions) as s:
        ann = add_person(s, "ann@example.com", "editor").user
        stranger = create_person(s, "zed@example.com")
        s.commit()
        for days in (0, 366):
            with pytest.raises(InvalidInputError, match="1 to 365 days"):
                issue_key(s, ann.id, days=days)
        with pytest.raises(NotFoundError):
            issue_key(s, "f" * 32)
        with pytest.raises(NotFoundError, match="not a member"):
            issue_key(s, stranger.id)
        with pytest.raises(InvalidInputError, match="cannot carry admin"):
            issue_key(s, ann.id, role="admin")
        assert issue_key(s, ann.id, role="viewer", days=365).key.role == "viewer"
        set_disabled(s, ann.id, True)
        with pytest.raises(PreconditionError, match="disabled"):
            issue_key(s, ann.id)


def test_authenticate_checks_every_way_a_key_stops(
    sessions: sessionmaker[Session], other: str
) -> None:
    now = utcnow()
    with opened(sessions) as s:
        ann = add_person(s, "ann@example.com", "editor").user
        add_person(s, "bo@example.com", "admin")
        good = issue_key(s, ann.id, now=now).token
        capped = issue_key(s, ann.id, role="viewer", now=now).token
        short = issue_key(s, ann.id, days=1, now=now).token
        revoked = issue_key(s, ann.id, now=now)
        revoke_key(s, revoked.key.id)
        assert revoke_key(s, revoked.key.id).revoked_at == get_key(s, revoked.key.id).revoked_at
        s.commit()

    def check(token: str, at: Any = now) -> accounts.Identity | None:
        with opened(sessions, ALL_PROJECTS) as s:
            found = authenticate(s, token, at)
            s.commit()
            return found

    identity = check(good)
    assert identity is not None
    assert (identity.user.email, identity.project, identity.role) == (
        "ann@example.com",
        "default",
        Role.EDITOR,
    )
    capped_identity = check(capped)
    assert capped_identity is not None
    assert capped_identity.role is Role.VIEWER
    # Malformed, unknown, wrong secret, revoked and expired keys are refused.
    assert check("ek_short") is None
    assert check("ek_" + "0" * 16 + "_" + "A" * 43) is None
    assert check(good[:-1] + ("A" if good[-1] != "A" else "B")) is None
    assert check(revoked.token) is None
    assert check(short, now + timedelta(days=1)) is None
    assert check(short, now + timedelta(days=1) - timedelta(seconds=1)) is not None
    # A demotion lowers the role at once; a key's cap still applies.
    with opened(sessions) as s:
        set_role(s, ann.id, "viewer")
        s.commit()
    assert getattr(check(good), "role", None) is Role.VIEWER
    # A disabled user's keys all stop, and work again when enabled.
    with opened(sessions) as s:
        assert set_disabled(s, "ann@example.com", True).disabled_at is not None
        s.commit()
    assert check(good) is None
    with opened(sessions) as s:
        assert set_disabled(s, "ann@example.com", False).disabled_at is None
        s.commit()
    assert check(good) is not None
    # Leaving the project revokes the user's keys there.
    with opened(sessions) as s:
        assert remove_member(s, ann.id) == 3
        s.commit()
        assert all(k.revoked_at is not None for k in list_keys(s, ann.id))
    assert check(good) is None


def test_a_key_of_a_former_member_has_no_role(sessions: sessionmaker[Session]) -> None:
    with opened(sessions) as s:
        ann = add_person(s, "ann@example.com", "viewer").user
        token = issue_key(s, ann.id).token
        s.commit()
    # Membership removed without going through remove_member (as a raw
    # delete would): the key authenticates but carries no role.
    with opened(sessions) as s:
        member = s.scalars(select(Membership)).one()
        s.delete(member)
        s.commit()
    with opened(sessions, ALL_PROJECTS) as s:
        identity = authenticate(s, token)
        assert identity is not None
        assert identity.role is None


def test_last_used_is_written_at_most_once_a_minute(sessions: sessionmaker[Session]) -> None:
    now = utcnow()
    with opened(sessions) as s:
        ann = add_person(s, "ann@example.com", "viewer").user
        issued = issue_key(s, ann.id, now=now)
        s.commit()
    seen = []
    for offset in (timedelta(0), timedelta(seconds=30), LAST_USED_RESOLUTION):
        with opened(sessions, ALL_PROJECTS) as s:
            assert authenticate(s, issued.token, now + offset) is not None
            s.commit()
        with opened(sessions) as s:
            seen.append(get_key(s, issued.key.id).last_used_at)
    assert seen == [now, now, now + LAST_USED_RESOLUTION]


# The API ---------------------------------------------------------------------


@asynccontextmanager
async def api(sessions: sessionmaker[Session], **env: str) -> AsyncIterator[httpx2.AsyncClient]:
    settings = Settings.from_env(
        {"EVALKIT_API_TOKENS": OPERATOR_TOKEN, "EVALKIT_MAX_ACTIVE_RUNS": "0", **env}
    )
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        yield c


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


OP = bearer(OPERATOR_TOKEN)


def key_for(
    sessions: sessionmaker[Session], email: str, role: str, project: str = "default", **kw: Any
) -> str:
    with opened(sessions, project) as s:
        user = add_person(s, email, role)
        token = issue_key(s, user.user.id, **kw).token
        s.commit()
        return token


def fill(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "x", path)


@pytest.mark.anyio
@pytest.mark.parametrize("role", authz.ROLES)
async def test_every_route_allows_exactly_its_roles(
    sessions: sessionmaker[Session], role: Role
) -> None:
    """Each route answers 403 to a role without its permission, and something
    else to one with it (a body the handler rejects, an id it cannot find)."""
    token = key_for(sessions, f"{role}@example.com", role)
    allowed = authz.ROLE_PERMISSIONS[role]
    async with api(sessions) as c:
        for (method, path), permission in sorted(ROUTES.items()):
            r = await c.request(method, fill(path), headers=bearer(token))
            if permission in allowed:
                assert r.status_code not in (401, 403), (method, path, r.text)
            else:
                assert r.status_code == 403, (method, path, r.status_code)
                assert r.json()["error"]["code"] == "permission_denied"


def service_key(sessions: sessionmaker[Session], role: str) -> str:
    with opened(sessions) as s:
        account = create_service_account(s, f"ci-{role}", role)
        token = issue_key(s, account.user.id).token
        s.commit()
        return token


@pytest.mark.anyio
@pytest.mark.parametrize("role", authz.ROLES)
@pytest.mark.parametrize("holder", ["service", "capped"])
async def test_service_accounts_and_capped_keys_have_exactly_their_roles_permissions(
    sessions: sessionmaker[Session], role: Role, holder: str
) -> None:
    """The role matrix for the other ways a key gets its role: a service
    account's membership, and an admin's key capped at a lower role."""
    if holder == "service":
        token = service_key(sessions, role)
    else:
        with opened(sessions) as s:
            boss = add_person(s, "boss@example.com", "admin")
            token = issue_key(s, boss.user.id, role=role).token
            s.commit()
    allowed = authz.ROLE_PERMISSIONS[role]
    async with api(sessions) as c:
        assert (await c.get("/v1/me", headers=bearer(token))).json()["role"] == role
        for (method, path), permission in sorted(ROUTES.items()):
            r = await c.request(method, fill(path), headers=bearer(token))
            if permission in allowed:
                assert r.status_code not in (401, 403), (method, path, r.text)
            else:
                assert r.status_code == 403, (method, path, r.status_code)


@pytest.mark.anyio
async def test_a_role_changes_only_for_a_member_of_the_project(
    sessions: sessionmaker[Session], other: str
) -> None:
    """PUT /v1/members/{id} changes a member's role and never adds anyone: a
    user of another project is not found, and nothing about them is shown."""
    admin = key_for(sessions, "admin@example.com", "admin")
    with opened(sessions, other) as s:
        outsider = add_person(s, "outsider@example.com", "viewer").user.id
        account = create_service_account(s, "their-ci", "editor").user.id
        s.commit()
    async with api(sessions) as c:
        for user_id in (outsider, account, "f" * 32):
            r = await c.put(f"/v1/members/{user_id}", json={"role": "admin"}, headers=bearer(admin))
            assert r.status_code == 404, r.text
            assert "outsider@example.com" not in r.text
            r = await c.post("/v1/keys", json={"user": user_id}, headers=bearer(admin))
            assert r.status_code == 404, r.text
    with opened(sessions) as s:
        assert [m.user.email for m in list_members(s)] == ["admin@example.com"]
        with pytest.raises(NotFoundError, match="not a member"):
            accounts.change_role(s, outsider, "viewer")
    with opened(sessions, other) as s:
        assert accounts.change_role(s, outsider, "editor").role == "editor"


@pytest.mark.anyio
async def test_keys_act_in_their_own_project(sessions: sessionmaker[Session], other: str) -> None:
    token = key_for(sessions, "ann@example.com", "editor", other)
    async with api(sessions) as c:
        me = (await c.get("/v1/me", headers=bearer(token))).json()
        assert (me["project"], me["kind"], me["role"]) == (other, "person", "editor")
        assert me["user"]["email"] == "ann@example.com"
        assert me["key"]["project"] == other
        created = await c.post("/v1/datasets/qa", content=CASES, headers=bearer(token))
        assert created.status_code == 201
        # The dataset is in the key's project, not the default one.
        assert (await c.get("/v1/datasets", headers=OP)).json()["datasets"] == []
        mine = await c.get("/v1/datasets", headers={**OP, "Evalkit-Project": other})
        assert [d["name"] for d in mine.json()["datasets"]] == ["qa"]
        # The header may name the key's project, by slug, but no other.
        same = {**bearer(token), "Evalkit-Project": other}
        assert (await c.get("/v1/datasets", headers=same)).status_code == 200
        elsewhere = await c.get(
            "/v1/datasets", headers={**bearer(token), "Evalkit-Project": "default"}
        )
        assert elsewhere.status_code == 403
        assert "belongs to project other" in elsewhere.json()["error"]["message"]
        # The operator is everything everywhere, metrics included; keys are not.
        op = (await c.get("/v1/me", headers=OP)).json()
        assert (op["kind"], op["role"], op["user"]) == ("operator", "operator", None)
        assert (await c.get("/metrics", headers=OP)).status_code == 200
        assert (await c.get("/metrics", headers=bearer(token))).status_code == 403


@pytest.mark.anyio
async def test_bad_keys_are_unauthenticated(sessions: sessionmaker[Session]) -> None:
    token = key_for(sessions, "ann@example.com", "viewer", days=1)
    async with api(sessions) as c:
        for bad in ("ek_nope", token[:-2] + "zz", "not-a-key-or-a-token"):
            r = await c.get("/v1/me", headers=bearer(bad))
            assert r.status_code == 401
            assert r.headers["www-authenticate"] == "Bearer"
        assert (await c.get("/v1/me")).status_code == 401
    with opened(sessions) as s:
        user = find_user(s, "ann@example.com")
        remove_member(s, user.id)
        s.commit()
    async with api(sessions) as c:
        assert (await c.get("/v1/me", headers=bearer(token))).status_code == 401


@pytest.mark.anyio
async def test_a_member_removed_by_hand_is_refused(sessions: sessionmaker[Session]) -> None:
    token = key_for(sessions, "ann@example.com", "viewer")
    with opened(sessions) as s:
        s.delete(s.scalars(select(Membership)).one())
        s.commit()
    async with api(sessions) as c:
        r = await c.get("/v1/datasets", headers=bearer(token))
        assert r.status_code == 403
        assert r.json()["error"]["message"] == "you are not a member of project default"


@pytest.mark.anyio
async def test_without_authentication_keys_are_still_checked(
    sessions: sessionmaker[Session], tmp_path: Path
) -> None:
    token = key_for(sessions, "ann@example.com", "viewer")
    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0"})
    assert not settings.auth_enabled
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as c:
        # No token, or a token that is not a key: the operator, as before.
        assert (await c.get("/v1/me")).json()["kind"] == "operator"
        anything = await c.get("/v1/me", headers=bearer("whatever-token-here"))
        assert anything.json()["kind"] == "operator"
        assert (await c.get("/v1/me", headers=bearer(token))).json()["role"] == "viewer"
        assert (await c.get("/v1/me", headers=bearer("ek_bad"))).status_code == 401
        assert (await c.post("/v1/runs", headers=bearer(token), json={})).status_code == 403


@pytest.mark.anyio
async def test_require_auth_without_operator_tokens(sessions: sessionmaker[Session]) -> None:
    token = key_for(sessions, "ann@example.com", "viewer")
    settings = Settings.from_env({"EVALKIT_REQUIRE_AUTH": "1", "EVALKIT_MAX_ACTIVE_RUNS": "0"})
    assert settings.auth_enabled
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as c:
        assert (await c.get("/v1/me")).status_code == 401
        assert (await c.get("/v1/me", headers=bearer("x" * 20))).status_code == 401
        assert (await c.get("/v1/me", headers=bearer(token))).status_code == 200


def test_require_auth_setting() -> None:
    assert Settings.from_env({"EVALKIT_REQUIRE_AUTH": "on"}).require_auth
    assert not Settings.from_env({"EVALKIT_REQUIRE_AUTH": "0"}).auth_enabled
    with pytest.raises(ConfigError, match="EVALKIT_REQUIRE_AUTH"):
        Settings.from_env({"EVALKIT_REQUIRE_AUTH": "maybe"})
    from evalkit.api import build

    build(Settings.from_env({"EVALKIT_HOST": "0.0.0.0", "EVALKIT_REQUIRE_AUTH": "1"}))[1].dispose()


@pytest.mark.anyio
async def test_admins_manage_members_and_service_accounts(
    sessions: sessionmaker[Session],
) -> None:
    admin = key_for(sessions, "ann@example.com", "admin")
    editor = key_for(sessions, "bo@example.com", "editor")
    async with api(sessions) as c:
        added = await c.post(
            "/v1/members",
            json={"email": "Cy@Example.com", "name": "Cy", "role": "viewer"},
            headers=bearer(admin),
        )
        assert added.status_code == 201
        cy = added.json()["user"]
        assert (cy["email"], cy["name"], added.json()["role"]) == ("cy@example.com", "Cy", "viewer")
        changed = await c.put(
            f"/v1/members/{cy['id']}", json={"role": "editor"}, headers=bearer(admin)
        )
        assert changed.json()["role"] == "editor"
        bad_role = await c.put(
            f"/v1/members/{cy['id']}", json={"role": "owner"}, headers=bearer(admin)
        )
        assert bad_role.status_code == 400
        # Editors read members but cannot change them.
        members = (await c.get("/v1/members", headers=bearer(editor))).json()["members"]
        assert [m["user"]["email"] for m in members] == [
            "ann@example.com",
            "bo@example.com",
            "cy@example.com",
        ]
        denied = await c.put(
            f"/v1/members/{cy['id']}", json={"role": "admin"}, headers=bearer(editor)
        )
        assert denied.status_code == 403
        sa = await c.post(
            "/v1/service-accounts", json={"name": "ci", "role": "editor"}, headers=bearer(admin)
        )
        assert sa.status_code == 201
        assert sa.json()["user"]["kind"] == "service"
        dup = await c.post(
            "/v1/service-accounts", json={"name": "ci", "role": "editor"}, headers=bearer(admin)
        )
        assert dup.status_code == 409
        # The last admin cannot demote or remove themselves.
        ann = next(m["user"]["id"] for m in members if m["user"]["email"] == "ann@example.com")
        last = await c.delete(f"/v1/members/{ann}", headers=bearer(admin))
        assert last.status_code == 412
        gone = await c.delete(f"/v1/members/{cy['id']}", headers=bearer(admin))
        assert gone.json() == {"user_id": cy["id"], "keys_revoked": 0}


@pytest.mark.anyio
async def test_who_may_issue_list_and_revoke_keys(sessions: sessionmaker[Session]) -> None:
    admin = key_for(sessions, "ann@example.com", "admin")
    viewer = key_for(sessions, "bo@example.com", "viewer")
    with opened(sessions) as s:
        create_service_account(s, "ci", "editor")
        s.commit()
    async with api(sessions) as c:
        # Anyone issues their own key, at most at their role.
        own = await c.post("/v1/keys", json={"name": "cli", "days": 7}, headers=bearer(viewer))
        assert own.status_code == 201
        assert own.json()["token"].startswith("ek_")
        assert own.json()["created_by"] == own.json()["user_id"]
        new_key = bearer(own.json()["token"])
        assert (await c.get("/v1/me", headers=new_key)).json()["role"] == "viewer"
        too_high = await c.post("/v1/keys", json={"role": "editor"}, headers=bearer(viewer))
        assert too_high.status_code == 400
        # Only admins issue keys for others, and only for service accounts.
        for_ci = await c.post(
            "/v1/keys", json={"user": "ci", "role": "viewer"}, headers=bearer(viewer)
        )
        assert for_ci.status_code == 403
        for_bo = await c.post("/v1/keys", json={"user": "bo@example.com"}, headers=bearer(admin))
        assert for_bo.status_code == 403
        assert "service accounts only" in for_bo.json()["error"]["message"]
        ci_key = await c.post("/v1/keys", json={"user": "ci", "name": "gh"}, headers=bearer(admin))
        assert ci_key.status_code == 201
        assert (await c.get("/v1/me", headers=bearer(ci_key.json()["token"]))).json()[
            "kind"
        ] == "service"
        # The operator has no user of its own, so names one, any one.
        assert (await c.post("/v1/keys", json={}, headers=OP)).status_code == 400
        by_op = await c.post("/v1/keys", json={"user": "bo@example.com"}, headers=OP)
        assert by_op.status_code == 201
        assert by_op.json()["created_by"] is None
        # Viewers list their own keys; admins list every key.
        theirs = (await c.get("/v1/keys", headers=bearer(viewer))).json()["keys"]
        assert {k["user_id"] for k in theirs} == {own.json()["user_id"]}
        assert len(theirs) == 3
        every = (await c.get("/v1/keys", headers=bearer(admin))).json()["keys"]
        assert len(every) == 5
        assert all("token" not in k and "digest" not in k for k in every)
        # Revoking: one's own key, or any key as admin.
        denied = await c.delete(f"/v1/keys/{ci_key.json()['id']}", headers=bearer(viewer))
        assert denied.status_code == 403
        mine = await c.delete(f"/v1/keys/{own.json()['id']}", headers=new_key)
        assert mine.json()["revoked_at"] is not None
        assert (await c.get("/v1/me", headers=new_key)).status_code == 401
        theirs_gone = await c.delete(f"/v1/keys/{ci_key.json()['id']}", headers=bearer(admin))
        assert theirs_gone.status_code == 200
        assert (await c.delete("/v1/keys/0123456789abcdef", headers=OP)).status_code == 404


# The CLI ---------------------------------------------------------------------


def cli(db: Path, *args: str) -> tuple[int, str]:
    out = io.StringIO()
    code = main(["--database-url", f"sqlite:///{db}", *args], out)
    return code, out.getvalue()


def test_cli_manages_users_members_and_keys(engine: Engine, tmp_path: Path) -> None:
    db = Path(str(engine.url.database))
    assert cli(db, "user", "create", "ann@example.com", "--name", "Ann")[0] == 0
    assert cli(db, "user", "create", "ann@example.com")[0] == 3
    code, out = cli(db, "member", "set", "ann@example.com", "admin")
    assert (code, out) == (0, "ann@example.com is admin\n")
    code, out = cli(db, "member", "set", "Bo@example.com", "viewer", "--name", "Bo")
    assert (code, out) == (0, "bo@example.com is viewer\n")
    assert cli(db, "member", "set", "nobody", "viewer")[0] == 2
    code, out = cli(db, "service-account", "create", "ci", "--role", "editor", "--json")
    ci = json.loads(out)
    assert (code, ci["user"]["kind"], ci["role"]) == (0, "service", "editor")
    code, out = cli(db, "member", "set", "ci", "viewer")
    assert out == "service account ci is viewer\n"
    code, out = cli(db, "member", "list")
    assert code == 0
    assert [line.split()[1:3] for line in out.splitlines()[1:]] == [
        ["admin", "person"],
        ["viewer", "person"],
        ["viewer", "service"],
    ]
    code, out = cli(db, "key", "create", "ci", "--name", "gh", "--days", "30")
    assert code == 0
    token = out.splitlines()[-1]
    assert token.startswith("ek_")
    assert "shown only now" in out
    code, out = cli(db, "key", "create", "ci", "--role", "admin")
    assert code == 2
    code, out = cli(db, "key", "create", "bo@example.com", "--json")
    issued = json.loads(out)
    assert issued["token"].startswith("ek_")
    assert issued["key"]["user_id"]
    code, out = cli(db, "key", "list", "--user", "ci")
    assert code == 0
    assert len(out.splitlines()) == 2
    assert " active " in out
    keys = json.loads(cli(db, "key", "list", "--json")[1])
    assert len(keys) == 2
    key_id = token[3:19]
    assert cli(db, "key", "revoke", key_id) == (0, f"revoked key {key_id}\n")
    assert " revoked " in cli(db, "key", "list")[1]
    code, out = cli(db, "user", "disable", "bo@example.com")
    assert (code, out.split()[:3]) == (0, ["disabled", "user", "bo@example.com"])
    assert " disabled " in cli(db, "user", "list")[1]
    assert cli(db, "user", "enable", "bo@example.com")[1].startswith("enabled")
    users = json.loads(cli(db, "user", "list", "--json")[1])
    assert [u["kind"] for u in users] == ["person", "person", "service"]
    # Removing a member revokes their keys; the last admin stays.
    code, out = cli(db, "member", "remove", "bo@example.com")
    assert (code, out) == (0, "removed bo@example.com; revoked 1 key(s)\n")
    assert cli(db, "member", "remove", "ann@example.com")[0] == 3
    # Keys and members belong to the chosen project.
    assert cli(db, "project", "create", "other")[0] == 0
    code, out = cli(db, "--project", "other", "key", "list")
    assert out.splitlines()[1:] == []
    # Ann is not a member of "other": not found there, as an unknown user is.
    assert cli(db, "--project", "other", "key", "create", "ann@example.com")[0] == 2


# Races and edges ---------------------------------------------------------------


def _insert_meanwhile(engine: Engine, session: Session, sql: str, **params: Any) -> None:
    """Have another connection commit ``sql`` just before ``session`` next
    flushes: the window between a function's check and its insert."""
    from sqlalchemy import event, text

    pending = [sql]

    def race(*_: Any) -> None:
        while pending:
            with engine.begin() as conn:
                conn.execute(text(pending.pop()), params)

    event.listen(session, "before_flush", race)


def test_inserts_that_lose_a_race_are_conflicts(
    engine: Engine, sessions: sessionmaker[Session]
) -> None:
    # As SQLAlchemy stores datetimes on SQLite.
    now = str(utcnow().replace(tzinfo=None))
    with opened(sessions) as s:
        _insert_meanwhile(
            engine,
            s,
            "INSERT INTO users (id, kind, email, name, created_at) "
            "VALUES ('a' || hex(randomblob(15)), 'person', 'ann@example.com', 'ann', :now)",
            now=now,
        )
        with pytest.raises(ConflictError, match="already exists"):
            create_person(s, "ann@example.com")
    with opened(sessions) as s:
        _insert_meanwhile(
            engine,
            s,
            "INSERT INTO users (id, kind, name, service_project_id, created_at) "
            "VALUES ('b' || hex(randomblob(15)), 'service', 'ci', 'default', :now)",
            now=now,
        )
        with pytest.raises(ConflictError, match="already exists in this project"):
            create_service_account(s, "ci", "viewer")
    with opened(sessions) as s:
        bo = create_person(s, "bo@example.com")
        s.commit()
        _insert_meanwhile(
            engine,
            s,
            "INSERT INTO memberships (project_id, user_id, role, created_at, updated_at) "
            "VALUES ('default', :user, 'viewer', :now, :now)",
            user=bo.id,
            now=now,
        )
        with pytest.raises(ConflictError, match="added to this project meanwhile"):
            set_role(s, bo.id, "editor")


def test_lookups_outside_one_project(sessions: sessionmaker[Session]) -> None:
    with opened(sessions) as s:
        create_service_account(s, "ci", "viewer")
        s.commit()
        with pytest.raises(NotFoundError):
            revoke_key(s, "0123456789abcdef")
        with pytest.raises(NotFoundError):
            get_key(s, "x" * 17)
        ann = create_person(s, "ann@example.com")
        # Enabling someone who is not disabled changes nothing.
        assert set_disabled(s, ann.id, False).disabled_at is None
        # Disabling twice keeps the first time.
        first = set_disabled(s, ann.id, True).disabled_at
        assert set_disabled(s, ann.id, True, utcnow() + timedelta(days=1)).disabled_at == first
    # A service account is named within a project; across projects it is not.
    with opened(sessions, ALL_PROJECTS) as s, pytest.raises(NotFoundError):
        find_user(s, "ci")


@pytest.mark.anyio
async def test_a_route_missing_from_the_table_is_refused() -> None:
    from types import SimpleNamespace

    from evalkit.api import OPERATOR, authorize
    from evalkit.errors import PermissionDeniedError

    request = SimpleNamespace(method="GET", scope={"route": SimpleNamespace(path="/v1/new")})
    with pytest.raises(PermissionDeniedError, match="has no permission"):
        await authorize(request, OPERATOR)  # type: ignore[arg-type]
