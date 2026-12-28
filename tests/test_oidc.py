"""OIDC sign-in (``evalkit.oidc``): discovery, the authorization code flow
with PKCE, state and nonce, ID token verification, JWKS caching, users and
group-to-role mapping, and server-side browser sessions, against the fake
provider in ``tests/fake_oidc.py``."""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import audit, authz
from evalkit.accounts import add_person, create_person, role_of, set_disabled, set_role
from evalkit.api import create_app
from evalkit.authz import Role
from evalkit.config import ConfigError, Settings
from evalkit.db.models import AuditEntry, OidcIdentity, OidcLogin, WebSession, utcnow
from evalkit.db.scoped import ALL_PROJECTS, Scope, using
from evalkit.errors import PermissionDeniedError
from evalkit.oidc import (
    LOGIN_COOKIE,
    SESSION_COOKIE,
    Claims,
    GroupRole,
    OidcClient,
    OidcConfig,
    OidcError,
    authenticate_session,
    claim_at,
    desired_roles,
    groups_of,
    pkce_challenge,
    revoke_session,
    revoke_user_sessions,
    safe_next,
    sign_in,
    start_login,
    take_login,
)
from evalkit.projects import create_project
from tests.fake_anthropic import FakeAnthropic
from tests.fake_oidc import (
    CLIENT_ID,
    CLIENT_SECRET,
    ISSUER,
    REDIRECT_URI,
    FakeProvider,
    Person,
    public_jwk,
    rsa_key,
)

ORIGIN = "https://evalkit.test"
ANN = Person("sub-ann", "ann@example.com", name="Ann", groups=["ml-admins"])


def config(**overrides: Any) -> OidcConfig:
    values: dict[str, Any] = {
        "issuer": ISSUER,
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "redirect_uri": REDIRECT_URI,
        "roles": [
            {"group": "ml-admins", "project": "default", "role": "admin"},
            {"group": "ml-team", "project": "default", "role": "editor"},
            {"group": "readers", "project": "default", "role": "viewer"},
        ],
    }
    values.update(overrides)
    return OidcConfig.model_validate(values)


def opened(sessions: sessionmaker[Session], project: Scope = "default") -> Session:
    with using(project):
        return sessions()


@pytest.fixture
def other(sessions: sessionmaker[Session]) -> str:
    """The id of a second project, ``other``."""
    with sessions() as s:
        project = create_project(s, "other")
        s.commit()
    return project.id


# Pieces ----------------------------------------------------------------------


def test_pkce_challenge_matches_rfc_7636() -> None:
    # RFC 7636 appendix B.
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    assert pkce_challenge(verifier) == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("/v1/runs?limit=5", "/v1/runs?limit=5"),
        (None, "/v1/me"),
        ("", "/v1/me"),
        ("https://evil.test/", "/v1/me"),
        ("//evil.test/x", "/v1/me"),
        ("/\\evil.test", "/v1/me"),
        ("/ok\r\nSet-Cookie: x=1", "/v1/me"),
        ("runs", "/v1/me"),
        ("/" + "a" * 2048, "/v1/me"),
    ],
)
def test_the_callback_only_redirects_to_this_server(given: str | None, expected: str) -> None:
    assert safe_next(given) == expected


def test_groups_come_from_a_dotted_claim() -> None:
    claims = {
        "groups": ["a", "b"],
        "realm_access": {"roles": ["x"]},
        "https://example.com/groups": "solo",
        "bad": [1, 2],
    }
    assert groups_of(claims, "groups") == ("a", "b")
    assert groups_of(claims, "realm_access.roles") == ("x",)
    assert groups_of(claims, "https://example.com/groups") == ("solo",)
    assert groups_of(claims, "missing.path") == ()
    assert claim_at(claims, "groups.x") is None
    with pytest.raises(OidcError, match="not a list of group names"):
        groups_of(claims, "bad")


def test_the_highest_role_a_group_gives_wins() -> None:
    roles = config(
        roles=[
            {"group": "ml-team", "project": "default", "role": "editor"},
            {"group": "readers", "project": "default", "role": "viewer"},
            {"group": "readers", "project": "other", "role": "viewer"},
            {"group": "ops", "project": "other", "role": "Admin"},
        ]
    ).roles
    assert desired_roles(roles, ("readers", "ml-team")) == {
        "default": Role.EDITOR,
        "other": Role.VIEWER,
    }
    assert desired_roles(roles, ("ops", "readers")) == {"default": Role.VIEWER, "other": Role.ADMIN}
    assert desired_roles(roles, ("nobody",)) == {}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"issuer": "http://idp.example.com"}, "issuer must use https"),
        ({"issuer": "idp.example.com"}, "absolute https URL"),
        ({"issuer": "https://u:p@idp.example.com"}, "credentials"),
        ({"redirect_uri": "https://evalkit.test/callback"}, "ending in /auth/callback"),
        ({"redirect_uri": "https://evalkit.test/auth/callback?x=1"}, "ending in /auth/callback"),
        ({"redirect_uri": "http://evalkit.example.com/auth/callback"}, "redirect_uri must use"),
        ({"scopes": ["email"]}, "must include openid"),
        ({"scopes": ["openid", "two words"]}, "printable word"),
        ({"client_auth": "none"}, "public client"),
        ({"client_secret": None}, "needs client_secret_env"),
        ({"roles": [{"group": "g", "project": "default", "role": "owner"}]}, "viewer, editor"),
        ({"groups_claim": "a..b"}, "groups_claim"),
    ],
)
def test_config_refuses_unsafe_or_incomplete_settings(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        config(**overrides)


def test_config_allows_http_on_loopback_or_when_asked() -> None:
    local = config(
        issuer="http://127.0.0.1:8081/realms/x", redirect_uri="http://localhost:8080/auth/callback"
    )
    assert not local.secure_cookies
    assert local.origin == "http://localhost:8080"
    assert config(issuer="http://keycloak:8081/r", allow_insecure_http=True).issuer.startswith(
        "http://"
    )
    public = config(client_auth="none", client_secret=None)
    assert public.client_secret is None
    assert config().secure_cookies


def test_settings_read_the_oidc_file_and_its_secret(tmp_path: Path) -> None:
    path = tmp_path / "oidc.toml"
    path.write_text(
        f"""
[oidc]
issuer = "{ISSUER}"
client_id = "{CLIENT_ID}"
client_secret_env = "OIDC_SECRET"
redirect_uri = "{REDIRECT_URI}"
groups_claim = "realm_access.roles"

[[oidc.roles]]
group = "ml-admins"
project = "default"
role = "admin"
"""
    )
    settings = Settings.from_env({"EVALKIT_OIDC_FILE": str(path), "OIDC_SECRET": CLIENT_SECRET})
    assert settings.oidc is not None
    assert settings.oidc.roles == (
        GroupRole(group="ml-admins", project="default", role=Role.ADMIN),
    )
    assert settings.auth_enabled  # sign-in turns authentication on
    assert CLIENT_SECRET in settings.secret_values()
    with pytest.raises(ConfigError, match="needs OIDC_SECRET or OIDC_SECRET_FILE"):
        Settings.from_env({"EVALKIT_OIDC_FILE": str(path)})
    inline = tmp_path / "inline.toml"
    inline.write_text(
        path.read_text().replace('client_secret_env = "OIDC_SECRET"', 'client_secret = "x"')
    )
    with pytest.raises(ConfigError, match="client_secret_env"):
        Settings.from_env({"EVALKIT_OIDC_FILE": str(inline)})
    broken = tmp_path / "broken.toml"
    broken.write_text(path.read_text().replace(REDIRECT_URI, "https://evalkit.test/x"))
    with pytest.raises(ConfigError, match="redirect_uri"):
        Settings.from_env({"EVALKIT_OIDC_FILE": str(broken), "OIDC_SECRET": CLIENT_SECRET})


# The provider: discovery, JWKS and ID tokens ---------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


@asynccontextmanager
async def client_for(
    idp: FakeProvider, cfg: OidcConfig | None = None, clock: Callable[[], float] = time.time
) -> AsyncIterator[OidcClient]:
    c = OidcClient(cfg or config(), transport=idp.transport(), clock=clock)
    try:
        yield c
    finally:
        await c.aclose()


@pytest.mark.anyio
async def test_a_good_id_token_verifies() -> None:
    idp = FakeProvider()
    async with client_for(idp) as c:
        claims = await c.verify(idp.id_token(ANN, "n-1"), "n-1")
    assert claims == Claims(ISSUER, "sub-ann", "ann@example.com", True, "Ann", ("ml-admins",))


@pytest.mark.anyio
async def test_an_es256_key_without_a_kid_verifies() -> None:
    key = ec.generate_private_key(ec.SECP256R1())
    idp = FakeProvider()
    jwks = {"keys": [public_jwk(key, None)]}

    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/certs"):
            return httpx2.Response(200, json=jwks)
        return idp.handle(request)

    c = OidcClient(config(), transport=httpx2.MockTransport(handle))
    token = idp.id_token(ANN, "n", key=key, algorithm="ES256", header={"kid": None})
    try:
        assert (await c.verify(token, "n")).subject == "sub-ann"
    finally:
        await c.aclose()


def _forged(idp: FakeProvider, kind: str) -> tuple[str, str]:
    """An ID token that must be refused, and the message that says why."""
    now = int(time.time())
    cases: dict[str, tuple[str, str]] = {
        "audience": (idp.id_token(ANN, "n", extra={"aud": "someone-else"}), "another client"),
        "issuer": (idp.id_token(ANN, "n", extra={"iss": "https://evil.test"}), "another issuer"),
        "expired": (idp.id_token(ANN, "n", extra={"exp": now - 120}), "expired"),
        "future": (idp.id_token(ANN, "n", extra={"iat": now + 600}), "in the future"),
        "old": (idp.id_token(ANN, "n", extra={"iat": now - 3600}), "too long ago"),
        "not_yet": (idp.id_token(ANN, "n", extra={"nbf": now + 600}), "not valid yet"),
        "nonce": (idp.id_token(ANN, "other-nonce"), "nonce does not match"),
        "no_nonce": (idp.id_token(ANN, "n", extra={"nonce": None}), "nonce does not match"),
        "signature": (idp.id_token(ANN, "n", key=rsa_key()), "signature does not verify"),
        "azp": (
            idp.id_token(ANN, "n", extra={"aud": [CLIENT_ID, "api"], "azp": "api"}),
            "authorized party",
        ),
        "azp_missing": (
            idp.id_token(ANN, "n", extra={"aud": [CLIENT_ID, "api"]}),
            "authorized party",
        ),
        "no_sub": (idp.id_token(ANN, "n", extra={"sub": None}), "no sub claim"),
        "exp_text": (idp.id_token(ANN, "n", extra={"exp": "soon"}), "exp is not a time"),
        "hmac": (
            jwt.encode({"iss": ISSUER, "sub": "x"}, CLIENT_SECRET * 2, algorithm="HS256"),
            "'HS256'",
        ),
        "none": (
            jwt.encode({"iss": ISSUER, "sub": "x"}, "", algorithm="none"),
            "'none'",
        ),
        "garbage": ("not.a.jwt", "not a JWT"),
        "unknown_kid": (idp.id_token(ANN, "n", header={"kid": "nope"}), "does not publish"),
        "groups": (idp.id_token(ANN, "n", extra={"groups": {"a": 1}}), "group names"),
        "email": (idp.id_token(ANN, "n", extra={"email": 7}), "email is not a string"),
    }
    return cases[kind]


FORGERIES = [
    "audience",
    "issuer",
    "expired",
    "future",
    "old",
    "not_yet",
    "nonce",
    "no_nonce",
    "signature",
    "azp",
    "azp_missing",
    "no_sub",
    "exp_text",
    "hmac",
    "none",
    "garbage",
    "unknown_kid",
    "groups",
    "email",
]


@pytest.mark.anyio
@pytest.mark.parametrize("kind", FORGERIES)
async def test_a_bad_id_token_is_refused(kind: str) -> None:
    idp = FakeProvider()
    token, message = _forged(idp, kind)
    async with client_for(idp) as c:
        with pytest.raises(OidcError, match=message):
            await c.verify(token, "n")


@pytest.mark.anyio
async def test_a_jwk_that_names_another_algorithm_is_refused() -> None:
    idp = FakeProvider()
    jwk = public_jwk(idp.keys["k1"], "k1") | {"alg": "PS256"}

    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/certs"):
            return httpx2.Response(200, json={"keys": [jwk]})
        return idp.handle(request)

    cfg = config()
    c = OidcClient(cfg, transport=httpx2.MockTransport(handle))
    try:
        with pytest.raises(OidcError, match="does not match its key"):
            await c.verify(idp.id_token(ANN, "n"), "n")
    finally:
        await c.aclose()


@pytest.mark.anyio
async def test_jwks_is_cached_and_refetched_for_a_rotated_key() -> None:
    clock = Clock()
    idp = FakeProvider(clock=clock)
    async with client_for(idp, clock=clock) as c:
        for nonce in ("a", "b", "c"):
            await c.verify(idp.id_token(ANN, nonce), nonce)
        assert idp.count("/realms/evalkit/certs") == 1
        assert idp.count("/realms/evalkit/.well-known/openid-configuration") == 1
        # A forged kid within a minute of the last fetch costs no fetch.
        with pytest.raises(OidcError, match="does not publish"):
            await c.verify(idp.id_token(ANN, "d", header={"kid": "forged"}), "d")
        assert idp.count("/realms/evalkit/certs") == 1
        # The provider rotates; a minute later the new kid is fetched once.
        idp.rotate("k2")
        clock.now += 61
        await c.verify(idp.id_token(ANN, "e"), "e")
        await c.verify(idp.id_token(ANN, "f"), "f")
        assert idp.count("/realms/evalkit/certs") == 2
        # After metadata_seconds both documents are fetched again.
        clock.now += 3600
        await c.verify(idp.id_token(ANN, "g"), "g")
        assert idp.count("/realms/evalkit/certs") == 3
        assert idp.count("/realms/evalkit/.well-known/openid-configuration") == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("discovery", "message"),
    [
        ({"issuer": "https://idp.test/other"}, "names another issuer"),
        ({"token_endpoint": "http://idp.test/token"}, "token_endpoint must use https"),
        ({"jwks_uri": None}, "has no jwks_uri"),
        ({"id_token_signing_alg_values_supported": ["HS256", "none"]}, "no algorithm"),
        ({"id_token_signing_alg_values_supported": "RS256"}, "is not a list"),
        ({"code_challenge_methods_supported": ["plain"]}, "PKCE with S256"),
    ],
)
async def test_a_bad_discovery_document_is_refused(discovery: dict[str, Any], message: str) -> None:
    idp = FakeProvider(discovery_extra=discovery)
    async with client_for(idp) as c:
        with pytest.raises(OidcError, match=message):
            await c.metadata()


@pytest.mark.anyio
async def test_provider_failures_become_oidc_errors() -> None:
    idp = FakeProvider(down=True)
    async with client_for(idp) as c:
        with pytest.raises(OidcError, match="cannot reach the provider's discovery document"):
            await c.metadata()

    def answer(status: int, body: bytes) -> httpx2.MockTransport:
        return httpx2.MockTransport(lambda r: httpx2.Response(status, content=body))

    for status, body, message in (
        (500, b'{"error": "boom"}', "answered HTTP 500: boom"),
        (302, b"", "answered HTTP 302"),
        (200, b"[1, 2]", "not a JSON object"),
        (200, b"{" + b" " * (1024 * 1024 + 10) + b"}", "larger than 1 MiB"),
    ):
        c = OidcClient(config(), transport=answer(status, body))
        try:
            with pytest.raises(OidcError, match=message):
                await c.metadata()
        finally:
            await c.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("client_auth", ["client_secret_basic", "client_secret_post", "none"])
async def test_the_code_exchange_authenticates_the_client_and_sends_the_verifier(
    client_auth: str,
) -> None:
    secret = None if client_auth == "none" else CLIENT_SECRET
    idp = FakeProvider(client_auth=client_auth, client_secret=secret)
    cfg = config(client_auth=client_auth, client_secret=secret)
    async with client_for(idp, cfg) as c:
        url = await c.authorization_url("st", "nonce-1", "v" * 64)
        query = idp.authorize(url, ANN)
        token = await c.exchange(query["code"], "v" * 64)
        assert (await c.verify(token, "nonce-1")).subject == "sub-ann"
        # A code is good once, and only with its verifier.
        with pytest.raises(OidcError, match="HTTP 400: invalid_grant"):
            await c.exchange(query["code"], "v" * 64)
        again = idp.authorize(await c.authorization_url("st", "n", "v" * 64), ANN)
        with pytest.raises(OidcError, match="invalid_grant"):
            await c.exchange(again["code"], "w" * 64)


@pytest.mark.anyio
async def test_a_wrong_client_secret_or_a_token_response_without_an_id_token_fails() -> None:
    idp = FakeProvider()
    async with client_for(idp, config(client_secret="wrong-secret-0123")) as c:
        query = idp.authorize(await c.authorization_url("s", "n", "v" * 64), ANN)
        with pytest.raises(OidcError, match="invalid_client"):
            await c.exchange(query["code"], "v" * 64)
    idp.token_body = {"access_token": "x"}
    async with client_for(idp) as c:
        query = idp.authorize(await c.authorization_url("s", "n", "v" * 64), ANN)
        with pytest.raises(OidcError, match="no ID token"):
            await c.exchange(query["code"], "v" * 64)


# Logins in progress ----------------------------------------------------------


def test_a_login_is_taken_once_by_the_browser_that_started_it(
    sessions: sessionmaker[Session],
) -> None:
    cfg = config()
    with opened(sessions, ALL_PROJECTS) as s:
        started = start_login(s, cfg, "/v1/runs")
        s.commit()
        stored = s.scalars(select(OidcLogin)).one()
        # Neither the state nor the browser's cookie is stored as such.
        assert started.state.encode() not in stored.state_digest
        pending = take_login(s, started.state, started.binding)
        s.commit()
        assert pending.next_path == "/v1/runs"
        assert pending.nonce == started.nonce
        with pytest.raises(OidcError, match="already used"):
            take_login(s, started.state, started.binding)
        other = start_login(s, cfg, "")
        with pytest.raises(OidcError, match="another browser"):
            take_login(s, other.state, "someone-elses-cookie")
        # ... and the failed try used it up.
        with pytest.raises(OidcError, match="already used"):
            take_login(s, other.state, other.binding)
        late = start_login(s, cfg, "")
        with pytest.raises(OidcError, match="took too long"):
            take_login(s, late.state, late.binding, now=utcnow() + timedelta(minutes=11))
        with pytest.raises(OidcError, match="not valid"):
            take_login(s, "", late.binding)
        with pytest.raises(OidcError, match="another browser"):
            take_login(s, start_login(s, cfg, "").state, None)


def test_starting_a_login_forgets_expired_ones(sessions: sessionmaker[Session]) -> None:
    cfg = config()
    with opened(sessions, ALL_PROJECTS) as s:
        start_login(s, cfg, "", now=utcnow() - timedelta(hours=1))
        start_login(s, cfg, "")
        s.commit()
        assert len(s.scalars(select(OidcLogin)).all()) == 1


# Users, roles and sessions ---------------------------------------------------


def claims_for(person: Person, issuer: str = ISSUER) -> Claims:
    return Claims(
        issuer, person.sub, person.email, person.email_verified, person.name, tuple(person.groups)
    )


def test_first_sign_in_creates_a_person_with_the_mapped_role(
    sessions: sessionmaker[Session],
) -> None:
    signed = sign_in(sessions, config(), claims_for(ANN))
    assert signed.user.email == "ann@example.com"
    assert signed.user.name == "Ann"
    assert signed.token.startswith("es_")
    with opened(sessions) as s:
        assert role_of(s, signed.user.id) is Role.ADMIN
        row = s.get(WebSession, signed.session.id)
        assert row is not None
        assert signed.token.split("_", 2)[2].encode() not in row.digest


def test_a_subject_keeps_its_user_when_its_email_changes(sessions: sessionmaker[Session]) -> None:
    first = sign_in(sessions, config(), claims_for(ANN))
    moved = Person("sub-ann", "ann.smith@example.com", groups=["ml-admins"])
    second = sign_in(sessions, config(), claims_for(moved))
    assert second.user.id == first.user.id
    assert second.user.email == "ann@example.com"


def test_a_verified_email_links_to_a_person_added_before_they_signed_in(
    sessions: sessionmaker[Session],
) -> None:
    with opened(sessions) as s:
        bob = add_person(s, "Bob@Example.com", "viewer").user
        s.commit()
    signed = sign_in(sessions, config(roles=[]), claims_for(Person("sub-bob", "bob@example.com")))
    assert signed.user.id == bob.id
    with opened(sessions, ALL_PROJECTS) as s:
        link = s.get(OidcIdentity, (ISSUER, "sub-bob"))
        assert link is not None
        assert link.user_id == bob.id


def test_an_unverified_email_never_takes_over_a_known_person(
    sessions: sessionmaker[Session],
) -> None:
    with opened(sessions) as s:
        add_person(s, "bob@example.com", "admin")
        s.commit()
    mallory = Person("sub-m", "bob@example.com", email_verified=False, groups=["readers"])
    with pytest.raises(PermissionDeniedError, match="did not verify"):
        sign_in(sessions, config(), claims_for(mallory))
    lax = config(require_verified_email=False)
    with pytest.raises(PermissionDeniedError, match="belongs to a user here"):
        sign_in(sessions, lax, claims_for(mallory))
    # Without the requirement an unverified, unknown address may sign in.
    newcomer = Person("sub-n", "new@example.com", email_verified=False, groups=["readers"])
    assert sign_in(sessions, lax, claims_for(newcomer)).user.email == "new@example.com"
    with pytest.raises(PermissionDeniedError, match="no usable email"):
        sign_in(sessions, lax, claims_for(Person("sub-x", "not-an-email", groups=["readers"])))


def test_roles_follow_groups_at_every_sign_in(sessions: sessionmaker[Session], other: str) -> None:
    cfg = config(
        roles=[
            {"group": "ml-team", "project": "default", "role": "editor"},
            {"group": "ml-admins", "project": "default", "role": "admin"},
            {"group": "readers", "project": "other", "role": "viewer"},
            {"group": "ghosts", "project": "no-such-project", "role": "admin"},
        ]
    )
    with opened(sessions) as s:
        add_person(s, "keeper@example.com", "admin")
        s.commit()
    other_id = other
    cara = Person("sub-cara", "cara@example.com", groups=["ml-team", "readers", "ghosts"])
    user = sign_in(sessions, cfg, claims_for(cara)).user
    with opened(sessions) as s:
        assert role_of(s, user.id) is Role.EDITOR
    with opened(sessions, other_id) as s:
        assert role_of(s, user.id) is Role.VIEWER
    cara.groups = ["ml-admins"]
    sign_in(sessions, cfg, claims_for(cara))
    with opened(sessions) as s:
        assert role_of(s, user.id) is Role.ADMIN
    with opened(sessions, other_id) as s:
        assert role_of(s, user.id) is None  # no group gives a role there any more
    cara.groups = []
    with pytest.raises(PermissionDeniedError, match="not a member of any project"):
        sign_in(sessions, cfg, claims_for(cara))
    with opened(sessions) as s:
        assert role_of(s, user.id) is None


def test_the_last_admin_is_kept_when_their_groups_drop_them(
    sessions: sessionmaker[Session],
) -> None:
    cfg = config()
    user = sign_in(sessions, cfg, claims_for(ANN)).user
    gone = Person("sub-ann", "ann@example.com", groups=[])
    sign_in(sessions, cfg, claims_for(gone))  # still signs in: still an admin
    with opened(sessions) as s:
        assert role_of(s, user.id) is Role.ADMIN


def test_projects_no_entry_names_are_left_alone(
    sessions: sessionmaker[Session], other: str
) -> None:
    with opened(sessions) as s:
        user = create_person(s, "dee@example.com")
        s.commit()
    with opened(sessions, other) as s:
        set_role(s, user.id, "editor")
        s.commit()
    dee = Person("sub-dee", "dee@example.com", groups=[])
    sign_in(sessions, config(), claims_for(dee))
    with opened(sessions, other) as s:
        assert role_of(s, user.id) is Role.EDITOR


def test_a_disabled_user_cannot_sign_in(sessions: sessionmaker[Session]) -> None:
    user = sign_in(sessions, config(), claims_for(ANN)).user
    with opened(sessions, ALL_PROJECTS) as s:
        set_disabled(s, user.id, True)
        s.commit()
    with pytest.raises(PermissionDeniedError, match="disabled"):
        sign_in(sessions, config(), claims_for(ANN))


def test_a_session_ends_when_expired_idle_revoked_or_its_user_is_disabled(
    sessions: sessionmaker[Session],
) -> None:
    cfg = config(session_seconds=3600, idle_seconds=600)
    signed = sign_in(sessions, cfg, claims_for(ANN))
    start = signed.session.created_at
    with opened(sessions, ALL_PROJECTS) as s:
        found = authenticate_session(s, signed.token, cfg, now=start + timedelta(seconds=30))
        assert found is not None
        assert found[0].id == signed.user.id
        # last_seen moves at most once a minute.
        assert found[1].last_seen_at == start
        found = authenticate_session(s, signed.token, cfg, now=start + timedelta(seconds=500))
        assert found is not None
        assert found[1].last_seen_at == start + timedelta(seconds=500)
        # Idle: 10 minutes without a request.
        assert (
            authenticate_session(s, signed.token, cfg, now=start + timedelta(seconds=1101)) is None
        )
        # Kept alive, it still ends at its absolute expiry.
        for minute in range(9, 60, 9):
            assert authenticate_session(s, signed.token, cfg, now=start + timedelta(minutes=minute))
        assert authenticate_session(s, signed.token, cfg, now=start + timedelta(minutes=60)) is None
        s.commit()
    with opened(sessions, ALL_PROJECTS) as s:
        assert authenticate_session(s, "es_nope", cfg) is None
        wrong = signed.token[:-4] + "AAAA"
        assert authenticate_session(s, wrong, cfg) is None
        assert authenticate_session(s, "es_0123456789abcdef_" + "A" * 43, cfg) is None
        assert not revoke_session(s, wrong)
        assert not revoke_session(s, "junk")
    again = sign_in(sessions, cfg, claims_for(ANN))
    with opened(sessions, ALL_PROJECTS) as s:
        set_disabled(s, again.user.id, True)
        s.commit()
        assert authenticate_session(s, again.token, cfg) is None
        # Enabling the user again does not bring the session back: it ended.
        set_disabled(s, again.user.id, False)
        s.commit()
        assert authenticate_session(s, again.token, cfg) is None
        assert not revoke_session(s, again.token)
        third = sign_in(sessions, cfg, claims_for(ANN))
        assert authenticate_session(s, third.token, cfg) is not None
        assert revoke_session(s, third.token)
        assert not revoke_session(s, third.token)
        s.commit()
        assert authenticate_session(s, third.token, cfg) is None
        fourth = sign_in(sessions, cfg, claims_for(ANN))
        fifth = sign_in(sessions, cfg, claims_for(ANN))
        assert revoke_user_sessions(s, fifth.user.id) == 2
        s.commit()
        assert authenticate_session(s, fourth.token, cfg) is None
        assert authenticate_session(s, fifth.token, cfg) is None


def test_disabling_a_user_ends_every_open_session_and_is_audited(
    sessions: sessionmaker[Session],
) -> None:
    cfg = config()
    first = sign_in(sessions, cfg, claims_for(ANN))
    second = sign_in(sessions, cfg, claims_for(ANN))
    other = sign_in(
        sessions, cfg, claims_for(Person("sub-bob", "bob@example.com", groups=["ml-admins"]))
    )
    with (
        audit.acting(audit.Context(audit.OPERATOR, "cli", "evalkit user disable", None)),
        opened(sessions, ALL_PROJECTS) as s,
    ):
        set_disabled(s, first.user.id, True)
        s.commit()
    with opened(sessions, ALL_PROJECTS) as s:
        rows = {r.id: r for r in s.scalars(select(WebSession))}
        assert rows[first.session.id].revoked_at is not None
        assert rows[second.session.id].revoked_at is not None
        assert rows[other.session.id].revoked_at is None
        # Disabling twice changes nothing more.
        stamp = rows[first.session.id].revoked_at
        set_disabled(s, first.user.id, True)
        s.commit()
        assert s.get(WebSession, first.session.id).revoked_at == stamp  # type: ignore[union-attr]
    with opened(sessions, ALL_PROJECTS) as s:
        entries = list(
            s.scalars(select(AuditEntry).where(AuditEntry.action == "evalkit user disable"))
        )
        assert len(entries) == 1  # the second disable wrote nothing
        assert entries[0].project_id is None
        assert entries[0].changes["web_sessions"]["update"] == 2
        assert entries[0].changes["users"]["update"] == 1


# The API ---------------------------------------------------------------------


@asynccontextmanager
async def api(
    sessions: sessionmaker[Session],
    idp: FakeProvider,
    cfg: OidcConfig | None = None,
    **env: str,
) -> AsyncIterator[httpx2.AsyncClient]:
    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0", **env})
    settings = settings.model_copy(update={"oidc": cfg or config()})
    client = OidcClient(settings.oidc or config(), transport=idp.transport())
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client(), oidc=client)
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=transport, base_url=ORIGIN) as c,
    ):
        yield c


async def browser_sign_in(
    c: httpx2.AsyncClient, idp: FakeProvider, person: Person, next_path: str = "", **extra: Any
) -> httpx2.Response:
    r = await c.get("/auth/login", params={"next": next_path} if next_path else None)
    assert r.status_code == 302, r.text
    assert r.headers["cache-control"] == "no-store"
    query = idp.authorize(r.headers["location"], person, **extra)
    return await c.get("/auth/callback", params=query)


def set_cookie(response: httpx2.Response, name: str) -> str:
    return next(h for h in response.headers.get_list("set-cookie") if h.startswith(name + "="))


@pytest.mark.anyio
async def test_a_browser_signs_in_works_and_signs_out(sessions: sessionmaker[Session]) -> None:
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        r = await c.get("/auth/login", params={"next": "/v1/datasets"})
        login_cookie = set_cookie(r, LOGIN_COOKIE)
        for attribute in ("HttpOnly", "Secure", "SameSite=lax", "Path=/auth", "Max-Age=600"):
            assert attribute.lower() in login_cookie.lower()
        location = urlsplit(r.headers["location"])
        query = {k: v[0] for k, v in parse_qs(location.query).items()}
        assert query["redirect_uri"] == REDIRECT_URI
        assert query["scope"] == "openid email profile"
        assert len(query["code_challenge"]) == 43
        r = await c.get("/auth/callback", params=idp.authorize(r.headers["location"], ANN))
        assert r.status_code == 303, r.text
        assert r.headers["location"] == "/v1/datasets"
        session_cookie = set_cookie(r, SESSION_COOKIE)
        assert "es_" in session_cookie
        assert "httponly" in session_cookie.lower()
        assert "max-age=43200" in session_cookie.lower()
        assert f'{LOGIN_COOKIE}=""' in set_cookie(r, LOGIN_COOKIE)

        me = (await c.get("/v1/me")).json()
        assert me["user"]["email"] == "ann@example.com"
        assert me["role"] == "admin"
        assert me["key"] is None
        assert me["session"]["issuer"] == ISSUER
        assert me["project"] == "default"

        # A write needs evalkit's own Origin.
        body = {"email": "zed@example.com", "role": "viewer"}
        r = await c.post("/v1/members", json=body, headers={"Origin": ORIGIN})
        assert r.status_code == 201, r.text
        for headers in ({}, {"Origin": "https://evil.test"}, {"Origin": "null"}):
            r = await c.post("/v1/members", json=body | {"email": "x@example.com"}, headers=headers)
            assert r.status_code == 403
            assert "evalkit's own pages" in r.json()["error"]["message"]

        r = await c.post("/auth/logout", headers={"Origin": ORIGIN})
        assert r.json() == {"signed_out": True}
        assert f'{SESSION_COOKIE}=""' in set_cookie(r, SESSION_COOKIE)
        token = session_cookie.split(";")[0].split("=", 1)[1]
        r = await c.get("/v1/me", headers={"Cookie": f"{SESSION_COOKIE}={token}"})
        assert r.status_code == 401
        r = await c.post("/auth/logout", headers={"Origin": ORIGIN})
        assert r.json() == {"signed_out": False}
        r = await c.post("/auth/logout")
        assert r.status_code == 403


@pytest.mark.anyio
async def test_a_session_works_in_the_project_its_header_names(
    sessions: sessionmaker[Session], other: str
) -> None:
    cfg = config(
        roles=[
            {"group": "ml-team", "project": "default", "role": "editor"},
            {"group": "ml-team", "project": "other", "role": "viewer"},
        ]
    )
    idp = FakeProvider()
    with opened(sessions) as s:
        add_person(s, "outsider@example.com", "viewer")
        s.commit()
    async with api(sessions, idp, cfg) as c:
        r = await browser_sign_in(c, idp, Person("sub-e", "eve@example.com", groups=["ml-team"]))
        assert r.status_code == 303
        assert (await c.get("/v1/me")).json()["role"] == "editor"
        r = await c.get("/v1/me", headers={"Evalkit-Project": "other"})
        assert r.json()["role"] == "viewer"
        assert r.json()["project"] != "default"
        # Viewer in other: a write there is refused, in default it is allowed.
        spec = {"name": "q", "dataset": "nope", "labels": ["a", "b"]}
        r = await c.post(
            "/v1/annotation-queues",
            json=spec,
            headers={"Origin": ORIGIN, "Evalkit-Project": "other"},
        )
        assert r.status_code == 403
        r = await c.post("/v1/annotation-queues", json=spec, headers={"Origin": ORIGIN})
        assert r.status_code not in (401, 403)
        r = await c.get("/v1/me", headers={"Evalkit-Project": "nowhere"})
        assert r.status_code == 404
        # A bearer token wins over the cookie.
        r = await c.get("/v1/me", headers={"Authorization": "Bearer ek_bad"})
        assert r.status_code == 401


@pytest.mark.anyio
async def test_a_member_of_no_project_is_refused_at_the_callback(
    sessions: sessionmaker[Session],
) -> None:
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        r = await browser_sign_in(c, idp, Person("sub-f", "finn@example.com", groups=["x"]))
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "permission_denied"
        assert SESSION_COOKIE not in r.headers.get("set-cookie", "")


@pytest.mark.anyio
async def test_a_callback_is_refused_on_any_broken_step(sessions: sessionmaker[Session]) -> None:
    idp = FakeProvider()
    async with api(sessions, idp) as c:
        # The provider reports an error: the state is used up.
        r = await c.get("/auth/login")
        state = parse_qs(urlsplit(r.headers["location"]).query)["state"][0]
        r = await c.get(
            "/auth/callback", params={"state": state, "error": "access_denied\x00\u2603"}
        )
        assert r.status_code == 401
        assert r.json()["error"]["message"].endswith("did not sign you in: access_denied")
        r = await c.get("/auth/callback", params={"state": state, "code": "x"})
        assert "already used" in r.json()["error"]["message"]
        # No code.
        r = await c.get("/auth/login")
        state = parse_qs(urlsplit(r.headers["location"]).query)["state"][0]
        r = await c.get("/auth/callback", params={"state": state})
        assert "no authorization code" in r.json()["error"]["message"]
        # Another browser: the login cookie is missing.
        r = await c.get("/auth/login")
        query = idp.authorize(r.headers["location"], ANN)
        c.cookies.clear()
        r = await c.get("/auth/callback", params=query)
        assert "another browser" in r.json()["error"]["message"]
        # A replayed callback.
        r = await browser_sign_in(c, idp, ANN)
        assert r.status_code == 303
        r = await c.get("/auth/login")
        query = idp.authorize(r.headers["location"], ANN)
        assert (await c.get("/auth/callback", params=query)).status_code == 303
        r = await c.get("/auth/callback", params=query)
        assert r.status_code == 401
        # The ID token's nonce is not this sign-in's.
        r = await browser_sign_in(c, idp, ANN, nonce="stolen")
        assert "nonce" in r.json()["error"]["message"]
        # No state at all.
        r = await c.get("/auth/callback", params={"code": "x"})
        assert r.status_code == 401


@pytest.mark.anyio
async def test_login_is_unavailable_while_the_provider_is_down(
    sessions: sessionmaker[Session],
) -> None:
    idp = FakeProvider(down=True)
    async with api(sessions, idp) as c:
        r = await c.get("/auth/login")
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "unavailable"
    with opened(sessions, ALL_PROJECTS) as s:
        assert s.scalars(select(OidcLogin)).first() is None


@pytest.mark.anyio
async def test_a_bad_or_idle_cookie_is_unauthenticated(sessions: sessionmaker[Session]) -> None:
    idp = FakeProvider()
    async with api(sessions, idp, config(idle_seconds=60)) as c:
        r = await c.get("/v1/me", headers={"Cookie": f"{SESSION_COOKIE}=es_forged"})
        assert r.status_code == 401
        r = await c.get("/v1/me")  # no cookie, no token: sign-in turns authentication on
        assert r.status_code == 401
        await browser_sign_in(c, idp, ANN)
        with opened(sessions, ALL_PROJECTS) as s:
            row = s.scalars(select(WebSession)).one()
            row.last_seen_at = utcnow() - timedelta(minutes=5)
            s.commit()
        assert (await c.get("/v1/me")).status_code == 401


GROUP_OF = {Role.ADMIN: "ml-admins", Role.EDITOR: "ml-team", Role.VIEWER: "readers"}


@pytest.mark.anyio
@pytest.mark.parametrize("role", authz.ROLES)
async def test_a_signed_in_browser_has_exactly_its_roles_permissions(
    sessions: sessionmaker[Session], role: Role
) -> None:
    """The role matrix for sign-in sessions: the role a group maps to opens
    exactly the routes the permission table gives it, as it does for keys."""
    idp = FakeProvider()
    person = Person(f"sub-{role}", f"{role}@example.com", groups=[GROUP_OF[role]])
    allowed = authz.ROLE_PERMISSIONS[role]
    async with api(sessions, idp) as c:
        assert (await browser_sign_in(c, idp, person)).status_code == 303
        assert (await c.get("/v1/me")).json()["role"] == role
        for (method, path), permission in sorted(authz.ROUTES.items()):
            filled = re.sub(r"\{[^}]+\}", "x", path)
            r = await c.request(method, filled, headers={"Origin": ORIGIN})
            if permission in allowed:
                assert r.status_code not in (401, 403), (method, path, r.text)
            else:
                assert r.status_code == 403, (method, path, r.status_code)
                assert r.json()["error"]["code"] == "permission_denied"


def test_with_sign_in_the_app_declares_exactly_the_routes_in_the_table(
    sessions: sessionmaker[Session],
) -> None:
    from evalkit.api import _declared_routes

    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0"})
    settings = settings.model_copy(update={"oidc": config()})
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    assert set(_declared_routes(app)) == (
        set(authz.ROUTES) | set(authz.CONSOLE_ROUTES) | authz.CONSOLE_SIGNED_IN | authz.PUBLIC
    )


@pytest.mark.anyio
async def test_auth_routes_exist_only_with_sign_in(sessions: sessionmaker[Session]) -> None:
    settings = Settings.from_env({"EVALKIT_MAX_ACTIVE_RUNS": "0"})
    app = create_app(settings, sessions=sessions, claude=FakeAnthropic().client())
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx2.AsyncClient(transport=transport, base_url=ORIGIN) as c:
        assert (await c.get("/auth/login")).status_code == 404
        # Without sign-in a cookie means nothing: the loopback operator.
        r = await c.get("/v1/me", headers={"Cookie": f"{SESSION_COOKIE}=es_x"})
        assert r.json()["kind"] == "operator"


@pytest.mark.anyio
async def test_only_usable_signing_keys_are_taken_from_the_jwks() -> None:
    idp = FakeProvider()
    good = public_jwk(idp.keys["k1"], "k1")
    jwks: dict[str, Any] = {
        "keys": [
            public_jwk(rsa_key(), "enc") | {"use": "enc"},
            {"kty": "oct", "kid": "mac", "k": "c2VjcmV0", "alg": "HS256"},
            {"kty": "XYZ", "kid": "odd"},
            "not a key",
            good,
        ]
    }

    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/certs"):
            return httpx2.Response(200, json=jwks)
        return idp.handle(request)

    c = OidcClient(config(), transport=httpx2.MockTransport(handle))
    try:
        assert (await c.verify(idp.id_token(ANN, "n"), "n")).subject == "sub-ann"
        for kid in ("enc", "mac", "odd"):
            with pytest.raises(OidcError, match="does not publish"):
                await c.verify(idp.id_token(ANN, "n", header={"kid": kid}), "n")
        # Without a kid the only usable key is chosen.
        assert await c.verify(idp.id_token(ANN, "n", header={"kid": None}), "n")
        jwks["keys"] = {"k1": good}
        c2 = OidcClient(config(), transport=httpx2.MockTransport(handle))
        with pytest.raises(OidcError, match="JWKS has no keys"):
            await c2.verify(idp.id_token(ANN, "n"), "n")
        await c2.aclose()
    finally:
        await c.aclose()


@pytest.mark.anyio
async def test_names_subjects_and_payloads_are_checked() -> None:
    idp = FakeProvider()
    async with client_for(idp) as c:
        token = idp.id_token(ANN, "n", extra={"name": None, "preferred_username": " ann.s "})
        assert (await c.verify(token, "n")).name == "ann.s"
        with pytest.raises(OidcError, match="1 to 255 characters"):
            await c.verify(idp.id_token(ANN, "n", extra={"sub": "x" * 256}), "n")
        with pytest.raises(OidcError, match="not a JWT"):
            await c.verify("e30.%%%.sig", "n")
        # The discovery document is cached between calls.
        await c.metadata()
        assert idp.count("/realms/evalkit/.well-known/openid-configuration") == 1
