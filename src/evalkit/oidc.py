"""Sign-in with an OpenID Connect provider, and the browser sessions it opens.

The flow is the authorization code flow with PKCE (RFC 7636), for a
confidential client (``client_secret_basic`` or ``client_secret_post``) or a
public one (``none``):

1. ``GET /auth/login`` stores a login in progress (:class:`OidcLogin`) under
   the SHA-256 of a random ``state``, with a random ``nonce`` and PKCE
   verifier, sets a short-lived cookie that ties the login to this browser,
   and redirects to the provider's authorization endpoint with the S256
   challenge.
2. ``GET /auth/callback`` takes the login back exactly once (a second callback
   with the same state finds nothing), refuses it without the browser's
   cookie, after ten minutes, or when the provider reports an error, then
   exchanges the code, with the verifier, at the token endpoint.
3. The ID token is verified here: its signature against the provider's JWKS
   (asymmetric algorithms only, never ``none`` or an HMAC whose key would be
   the client secret), ``iss`` equal to the configured issuer, ``aud``
   containing the client id (and ``azp`` naming it when there are several),
   ``exp``, ``nbf`` and ``iat`` against the clock with a small leeway, an
   ``iat`` no older than a login may last, and ``nonce`` equal to the one
   stored. PyJWT does the JOSE work; evalkit decides what is accepted.
4. The subject is mapped to a user (:func:`sign_in`), the user's roles are
   brought in line with their groups, and a server-side session
   (:class:`WebSession`) is opened. Its cookie, ``es_<id>_<secret>``, is
   HttpOnly, SameSite=Lax and Secure when evalkit is served over HTTPS; only
   the SHA-256 of the secret is stored, as for API keys.

The provider's discovery document and its JWKS are cached for
``metadata_seconds``. A token signed with a key id the cached JWKS does not
have fetches the JWKS again, at most once a minute, so a provider that rotates
its keys is followed without letting forged key ids turn every request into a
fetch. Every fetch follows no redirects, ignores proxy variables and reads at
most 1 MiB.

**Users.** A subject is linked to a user the first time it signs in, by
``(issuer, sub)``, and keeps that user even if its email changes at the
provider. A first sign-in with a verified email that evalkit already knows
links to that person, so an admin can add someone by email before they ever
sign in; any other first sign-in creates a person.

**Groups to roles.** Each ``[[oidc.roles]]`` entry gives a group a role in a
project. The projects the entries name are managed by the provider: at every
sign-in the user's role in each of them becomes the highest role their groups
give there, and they stop being a member of one where no group gives them a
role (unless they are its last admin, which is kept and logged). Projects no
entry names are left to evalkit's own member management. A sign-in that
leaves the user a member of no project is refused, because the session could
do nothing.

**Sessions.** A session belongs to a user, not a project, like a person: a
request with its cookie works in the project its ``Evalkit-Project`` header
names (``default`` without one), with the user's role there at that moment.
It ends after ``session_seconds``, after ``idle_seconds`` without a request,
at sign-out, or when the user is disabled (``accounts.set_disabled`` revokes
it, so enabling the user again does not bring it back). Requests that change
something with a cookie must come from evalkit's own origin (their ``Origin``
header), so another site cannot make a signed-in browser write.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Final, Literal
from urllib.parse import urlencode, urlsplit

import httpx2
import jwt
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from evalkit.accounts import (
    PERSON,
    UserInfo,
    create_person,
    normalize_email,
    remove_member,
    role_of,
    set_role,
    user_info,
)
from evalkit.authz import Role, outranks, parse_role
from evalkit.db.models import (
    Membership,
    OidcIdentity,
    OidcLogin,
    User,
    WebSession,
    as_utc,
    utcnow,
)
from evalkit.db.scoped import ALL_PROJECTS, find_project, using
from evalkit.errors import InvalidInputError, PermissionDeniedError, PreconditionError

log = logging.getLogger(__name__)

CALLBACK_PATH: Final = "/auth/callback"
SESSION_COOKIE: Final = "evalkit_session"
LOGIN_COOKIE: Final = "evalkit_login"
SESSION_PREFIX: Final = "es_"
MAX_DOCUMENT_BYTES: Final = 1024 * 1024
# A JWKS is fetched again for an unknown key id at most this often.
JWKS_MIN_REFRESH_SECONDS: Final = 60.0
# last_seen_at is written at most this often per session.
LAST_SEEN_RESOLUTION: Final = timedelta(minutes=1)
# Asymmetric signatures only: "none" proves nothing, and an HMAC would be
# keyed with the client secret, which evalkit holds too.
SIGNING_ALGORITHMS: Final = frozenset(
    {"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA"}
)

_SESSION_TOKEN: Final = re.compile(r"^es_([0-9a-f]{16})_([A-Za-z0-9_-]{43})$")
_DUMMY_DIGEST: Final = hashlib.sha256(b"evalkit: no such session").digest()
_SLUG_OR_ID: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class OidcError(Exception):
    """A sign-in that cannot go on: the provider failed or answered with
    something that does not verify. The message is safe to show the user."""


class GroupRole(BaseModel):
    """Members of ``group`` get ``role`` in ``project`` (a slug or id)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group: str = Field(min_length=1, max_length=256)
    project: str = Field(pattern=_SLUG_OR_ID.pattern)
    role: Role

    @field_validator("role", mode="before")
    @classmethod
    def _role(cls, value: object) -> Role:
        if isinstance(value, Role):
            return value
        return parse_role(str(value))


def _is_loopback(host: str) -> bool:
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")


def check_url(value: str, what: str, *, allow_http: bool) -> str:
    """``value`` if it is an absolute https URL (or http on a loopback host,
    or anywhere with ``allow_http``), without credentials or a fragment."""
    parts = urlsplit(value)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ValueError(f"{what} must be an absolute https URL")
    if parts.scheme == "http" and not (allow_http or _is_loopback(parts.hostname)):
        raise ValueError(f"{what} must use https (http only on a loopback host)")
    if parts.username or parts.password or parts.fragment:
        raise ValueError(f"{what} must not carry credentials or a fragment")
    return value


class OidcConfig(BaseModel):
    """The ``[oidc]`` table of ``EVALKIT_OIDC_FILE``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    issuer: str = Field(max_length=512)
    client_id: str = Field(min_length=1, max_length=256)
    client_secret: SecretStr | None = None
    client_auth: Literal["client_secret_basic", "client_secret_post", "none"] = (
        "client_secret_basic"
    )
    # Where the provider sends the browser back: evalkit's own address, ending
    # in /auth/callback. Its origin is the one cookie-authenticated writes
    # must come from.
    redirect_uri: str = Field(max_length=2048)
    scopes: tuple[str, ...] = ("openid", "email", "profile")
    # A dotted path into the ID token, e.g. "groups" or "realm_access.roles".
    groups_claim: str = Field(default="groups", pattern=r"^[A-Za-z0-9_:-]+(\.[A-Za-z0-9_:-]+)*$")
    require_verified_email: bool = True
    roles: tuple[GroupRole, ...] = ()
    session_seconds: float = Field(default=12 * 3600, ge=60, le=30 * 86400)
    idle_seconds: float = Field(default=2 * 3600, ge=60, le=30 * 86400)
    login_seconds: float = Field(default=600, ge=30, le=3600)
    metadata_seconds: float = Field(default=3600, ge=0, le=86400)
    leeway_seconds: float = Field(default=60, ge=0, le=300)
    timeout_seconds: float = Field(default=10, gt=0, le=120)
    # http:// to a provider that is not on a loopback host, for a provider on
    # a private network without TLS. Never needed with a public provider.
    allow_insecure_http: bool = False

    @model_validator(mode="after")
    def _check(self) -> OidcConfig:
        check_url(self.issuer, "issuer", allow_http=self.allow_insecure_http)
        check_url(self.redirect_uri, "redirect_uri", allow_http=self.allow_insecure_http)
        parts = urlsplit(self.redirect_uri)
        if parts.path != CALLBACK_PATH or parts.query:
            raise ValueError(f"redirect_uri must be evalkit's address ending in {CALLBACK_PATH}")
        if "openid" not in self.scopes:
            raise ValueError("scopes must include openid")
        if any(not re.fullmatch(r"[\x21\x23-\x5b\x5d-\x7e]+", s) for s in self.scopes):
            raise ValueError("each scope is one printable word")
        if self.client_auth == "none" and self.client_secret is not None:
            raise ValueError("client_auth none is for a public client, which has no secret")
        if self.client_auth != "none" and self.client_secret is None:
            raise ValueError(f"client_auth {self.client_auth} needs client_secret_env")
        return self

    @property
    def origin(self) -> str:
        parts = urlsplit(self.redirect_uri)
        return f"{parts.scheme}://{parts.netloc}".lower()

    @property
    def secure_cookies(self) -> bool:
        return urlsplit(self.redirect_uri).scheme == "https"


# The provider ----------------------------------------------------------------


@dataclass(frozen=True)
class ProviderMetadata:
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    algorithms: frozenset[str]


@dataclass(frozen=True)
class Claims:
    """What evalkit takes from a verified ID token."""

    issuer: str
    subject: str
    email: str | None
    email_verified: bool
    name: str
    groups: tuple[str, ...]


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def pkce_challenge(verifier: str) -> str:
    """The S256 code challenge for ``verifier`` (RFC 7636 section 4.2)."""
    return _b64url(hashlib.sha256(verifier.encode("ascii")).digest())


def claim_at(claims: Mapping[str, Any], path: str) -> Any:
    """The value at a dotted ``path`` in ``claims``, or None. A claim whose
    own name has a dot (``"https://example.com/groups"``) is found whole."""
    if path in claims:
        return claims[path]
    node: Any = claims
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def groups_of(claims: Mapping[str, Any], path: str) -> tuple[str, ...]:
    """The groups in the claim at ``path``: a list of strings, or one string."""
    value = claim_at(claims, path)
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and all(isinstance(g, str) for g in value):
        return tuple(value)
    raise OidcError(f"the {path} claim is not a list of group names")


@dataclass(frozen=True)
class _Key:
    jwk: jwt.PyJWK
    # The algorithm the JWK names, if it names one.
    alg: str | None


@dataclass
class _Cached[T]:
    value: T
    fetched: float


@dataclass
class OidcClient:
    """Talks to one provider: discovery, the token endpoint and the JWKS, each
    cached as the module describes. ``clock`` returns seconds since the epoch."""

    config: OidcConfig
    transport: httpx2.AsyncBaseTransport | None = None
    clock: Callable[[], float] = time.time
    _client: httpx2.AsyncClient = field(init=False)
    _metadata: _Cached[ProviderMetadata] | None = field(default=None, init=False)
    _jwks: _Cached[dict[str, _Key]] | None = field(default=None, init=False)
    _keyless: list[_Key] = field(default_factory=list, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    def __post_init__(self) -> None:
        self._client = httpx2.AsyncClient(
            timeout=httpx2.Timeout(self.config.timeout_seconds),
            follow_redirects=False,
            trust_env=False,
            transport=self.transport,
            headers={"accept": "application/json"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _url(self, value: object, what: str) -> str:
        if not isinstance(value, str):
            raise OidcError(f"the provider's discovery document has no {what}")
        try:
            return check_url(value, what, allow_http=self.config.allow_insecure_http)
        except ValueError as exc:
            raise OidcError(f"the provider's {exc}") from None

    async def _json(self, response_cm: Any, what: str) -> dict[str, Any]:
        try:
            async with response_cm as response:
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_DOCUMENT_BYTES:
                        raise OidcError(f"the provider's {what} is larger than 1 MiB")
                status = response.status_code
        except httpx2.HTTPError as exc:
            raise OidcError(f"cannot reach the provider's {what}: {type(exc).__name__}") from None
        try:
            document = json.loads(bytes(raw))
        except ValueError:
            document = None
        if status != 200:
            detail = ""
            if isinstance(document, dict) and isinstance(document.get("error"), str):
                detail = f": {document['error'][:100]}"
            raise OidcError(f"the provider's {what} answered HTTP {status}{detail}")
        if not isinstance(document, dict):
            raise OidcError(f"the provider's {what} is not a JSON object")
        return document

    def _fresh(self, cached: _Cached[Any] | None) -> bool:
        return cached is not None and self.clock() - cached.fetched < self.config.metadata_seconds

    async def metadata(self) -> ProviderMetadata:
        """The provider's discovery document, checked against the configured issuer."""
        if self._metadata is not None and self._fresh(self._metadata):
            return self._metadata.value
        async with self._lock:
            if self._metadata is not None and self._fresh(self._metadata):
                return self._metadata.value
            url = self.config.issuer.rstrip("/") + "/.well-known/openid-configuration"
            doc = await self._json(self._client.stream("GET", url), "discovery document")
            if doc.get("issuer") != self.config.issuer:
                raise OidcError(
                    "the provider's discovery document names another issuer than the configured "
                    f"{self.config.issuer}"
                )
            offered = doc.get("id_token_signing_alg_values_supported", ["RS256"])
            if not isinstance(offered, list):
                raise OidcError(
                    "the provider's id_token_signing_alg_values_supported is not a list"
                )
            algorithms = frozenset(a for a in offered if a in SIGNING_ALGORITHMS)
            if not algorithms:
                raise OidcError("the provider signs ID tokens with no algorithm evalkit accepts")
            methods = doc.get("code_challenge_methods_supported")
            if isinstance(methods, list) and "S256" not in methods:
                raise OidcError("the provider does not support PKCE with S256")
            meta = ProviderMetadata(
                issuer=self.config.issuer,
                authorization_endpoint=self._url(
                    doc.get("authorization_endpoint"), "authorization_endpoint"
                ),
                token_endpoint=self._url(doc.get("token_endpoint"), "token_endpoint"),
                jwks_uri=self._url(doc.get("jwks_uri"), "jwks_uri"),
                algorithms=algorithms,
            )
            self._metadata = _Cached(meta, self.clock())
            return meta

    async def _fetch_jwks(self, meta: ProviderMetadata) -> None:
        doc = await self._json(self._client.stream("GET", meta.jwks_uri), "JWKS")
        entries = doc.get("keys")
        if not isinstance(entries, list):
            raise OidcError("the provider's JWKS has no keys")
        keys: dict[str, _Key] = {}
        keyless: list[_Key] = []
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("use", "sig") != "sig":
                continue
            if entry.get("alg") is not None and entry["alg"] not in SIGNING_ALGORITHMS:
                continue
            try:
                key = _Key(jwt.PyJWK(entry), entry.get("alg"))
            except jwt.PyJWTError:
                continue  # a key type this build cannot use; others may do
            kid = entry.get("kid")
            if isinstance(kid, str):
                keys[kid] = key
            else:
                keyless.append(key)
        self._jwks = _Cached(keys, self.clock())
        self._keyless = keyless

    async def signing_key(self, kid: str | None) -> _Key:
        """The provider's key named ``kid`` (or its only key without a kid)."""
        meta = await self.metadata()
        async with self._lock:
            if not self._fresh(self._jwks):
                await self._fetch_jwks(meta)
            found = self._find(kid)
            stale = self._jwks is None or (
                self.clock() - self._jwks.fetched >= JWKS_MIN_REFRESH_SECONDS
            )
            if found is None and stale:
                await self._fetch_jwks(meta)  # perhaps rotated
                found = self._find(kid)
        if found is None:
            raise OidcError("the ID token is signed with a key the provider does not publish")
        return found

    def _find(self, kid: str | None) -> _Key | None:
        keys = {} if self._jwks is None else self._jwks.value
        if kid is not None:
            return keys.get(kid)
        candidates = [*keys.values(), *self._keyless]
        return candidates[0] if len(candidates) == 1 else None

    async def authorization_url(self, state: str, nonce: str, verifier: str) -> str:
        meta = await self.metadata()
        query = urlencode(
            {
                "response_type": "code",
                "client_id": self.config.client_id,
                "redirect_uri": self.config.redirect_uri,
                "scope": " ".join(self.config.scopes),
                "state": state,
                "nonce": nonce,
                "code_challenge": pkce_challenge(verifier),
                "code_challenge_method": "S256",
            }
        )
        sep = "&" if "?" in meta.authorization_endpoint else "?"
        return f"{meta.authorization_endpoint}{sep}{query}"

    async def exchange(self, code: str, verifier: str) -> str:
        """Trade the authorization code for tokens; return the ID token."""
        meta = await self.metadata()
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.config.redirect_uri,
            "code_verifier": verifier,
        }
        headers = {"content-type": "application/x-www-form-urlencoded"}
        secret = self.config.client_secret
        if self.config.client_auth == "client_secret_basic" and secret is not None:
            # RFC 6749 section 2.3.1: each part form-encoded, then Basic.
            pair = f"{_form(self.config.client_id)}:{_form(secret.get_secret_value())}"
            headers["authorization"] = "Basic " + base64.b64encode(pair.encode()).decode()
        else:
            form["client_id"] = self.config.client_id
            if secret is not None:
                form["client_secret"] = secret.get_secret_value()
        doc = await self._json(
            self._client.stream(
                "POST", meta.token_endpoint, content=urlencode(form).encode(), headers=headers
            ),
            "token endpoint",
        )
        id_token = doc.get("id_token")
        if not isinstance(id_token, str) or not id_token:
            raise OidcError("the provider's token response has no ID token")
        return id_token

    async def verify(self, id_token: str, nonce: str) -> Claims:
        """The claims of ``id_token`` once its signature and claims check out."""
        meta = await self.metadata()
        try:
            header = jwt.get_unverified_header(id_token)
        except jwt.PyJWTError:
            raise OidcError("the ID token is not a JWT") from None
        alg = header.get("alg")
        if alg not in meta.algorithms:
            raise OidcError(f"the ID token is signed with {alg!r}, which evalkit does not accept")
        kid = header.get("kid")
        key = await self.signing_key(kid if isinstance(kid, str) else None)
        if key.alg is not None and key.alg != alg:
            # A JWK that names its algorithm may only verify that algorithm.
            raise OidcError("the ID token's algorithm does not match its key")
        try:
            claims = jwt.decode(
                id_token,
                key.jwk.key,
                algorithms=[alg],
                audience=self.config.client_id,
                issuer=self.config.issuer,
                options={
                    "require": ["iss", "sub", "aud", "exp", "iat"],
                    # The times are checked below against evalkit's clock.
                    "verify_exp": False,
                    "verify_iat": False,
                    "verify_nbf": False,
                },
            )
        except jwt.InvalidAudienceError:
            raise OidcError("the ID token is for another client") from None
        except jwt.InvalidIssuerError:
            raise OidcError("the ID token is from another issuer") from None
        except jwt.InvalidSignatureError:
            raise OidcError("the ID token's signature does not verify") from None
        except jwt.MissingRequiredClaimError as exc:
            raise OidcError(f"the ID token has no {exc.claim} claim") from None
        except jwt.PyJWTError as exc:
            raise OidcError(f"the ID token does not verify: {type(exc).__name__}") from None
        self._check_times(claims)
        audience = claims["aud"]
        azp = claims.get("azp")
        several = isinstance(audience, list) and len(audience) > 1
        if (several or azp is not None) and azp != self.config.client_id:
            raise OidcError("the ID token's authorized party is another client")
        got = claims.get("nonce")
        if not isinstance(got, str) or not hmac.compare_digest(got.encode(), nonce.encode()):
            raise OidcError("the ID token's nonce does not match this sign-in")
        return self._claims(claims)

    def _check_times(self, claims: Mapping[str, Any]) -> None:
        now = self.clock()
        leeway = self.config.leeway_seconds

        def number(name: str) -> float:
            value = claims[name]
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise OidcError(f"the ID token's {name} is not a time")
            return float(value)

        if number("exp") <= now - leeway:
            raise OidcError("the ID token has expired")
        iat = number("iat")
        if iat > now + leeway:
            raise OidcError("the ID token was issued in the future")
        if iat < now - self.config.login_seconds - leeway:
            raise OidcError("the ID token was issued too long ago for this sign-in")
        if "nbf" in claims and number("nbf") > now + leeway:
            raise OidcError("the ID token is not valid yet")

    def _claims(self, claims: Mapping[str, Any]) -> Claims:
        subject = claims["sub"]
        if not isinstance(subject, str) or not 0 < len(subject) <= 255:
            raise OidcError("the ID token's subject is not a string of 1 to 255 characters")
        email = claims.get("email")
        verified = claims.get("email_verified") is True or claims.get("email_verified") == "true"
        if email is not None and not isinstance(email, str):
            raise OidcError("the ID token's email is not a string")
        name = claims.get("name")
        if not isinstance(name, str):
            name = claims.get("preferred_username")
        return Claims(
            issuer=self.config.issuer,
            subject=subject,
            email=email,
            email_verified=verified,
            name=name.strip()[:128] if isinstance(name, str) else "",
            groups=groups_of(claims, self.config.groups_claim),
        )


def _form(value: str) -> str:
    return urlencode({"": value})[1:]


# Logins in progress ----------------------------------------------------------


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode()).digest()


@dataclass(frozen=True)
class StartedLogin:
    state: str
    nonce: str
    verifier: str
    # The value of the login cookie, which the callback must bring back.
    binding: str


def safe_next(path: str | None, default: str = "/v1/me") -> str:
    """``path`` if it is a path on this server (``/...``, not ``//host`` or a
    backslash trick), else ``default``: the callback redirects only here."""
    if not path or len(path) > 2048 or not path.startswith("/") or path.startswith("//"):
        return default
    if "\\" in path or any(ord(c) < 0x21 or ord(c) == 0x7F for c in path):
        return default
    parts = urlsplit(path)
    if parts.scheme or parts.netloc:
        return default
    return path


def start_login(
    session: Session, config: OidcConfig, next_path: str, now: datetime | None = None
) -> StartedLogin:
    """Store a new login in progress and return its secrets. Also forgets
    logins that expired unused. The caller commits."""
    stamp = now or utcnow()
    session.execute(delete(OidcLogin).where(OidcLogin.expires_at < stamp))
    started = StartedLogin(
        state=secrets.token_urlsafe(32),
        nonce=secrets.token_urlsafe(32),
        verifier=secrets.token_urlsafe(48),
        binding=secrets.token_urlsafe(32),
    )
    session.add(
        OidcLogin(
            state_digest=_digest(started.state),
            binding_digest=_digest(started.binding),
            nonce=started.nonce,
            code_verifier=started.verifier,
            next_path=safe_next(next_path),
            created_at=stamp,
            expires_at=stamp + timedelta(seconds=config.login_seconds),
        )
    )
    session.flush()
    return started


@dataclass(frozen=True)
class PendingLogin:
    nonce: str
    verifier: str
    next_path: str


def take_login(
    session: Session, state: str, binding: str | None, now: datetime | None = None
) -> PendingLogin:
    """The login ``state`` names, removed so it cannot be used again. Raises
    :class:`OidcError` when it is unknown, used, expired, or comes from
    another browser than the one that started it. The caller commits."""
    if not state or len(state) > 256:
        raise OidcError("this sign-in link is not valid; start again")
    digest = _digest(state)
    found = session.get(OidcLogin, digest)
    if found is None:
        raise OidcError("this sign-in is unknown or was already used; start again")
    pending = PendingLogin(found.nonce, found.code_verifier, found.next_path)
    expires = as_utc(found.expires_at)
    binding_ok = binding is not None and hmac.compare_digest(_digest(binding), found.binding_digest)
    # Taken whatever happens next: a state is good for one try.
    taken = session.execute(delete(OidcLogin).where(OidcLogin.state_digest == digest))
    if getattr(taken, "rowcount", 0) != 1:
        raise OidcError("this sign-in is unknown or was already used; start again")
    if expires <= (now or utcnow()):
        raise OidcError("this sign-in took too long; start again")
    if not binding_ok:
        raise OidcError("this sign-in was started in another browser; start again")
    return pending


# Users and roles -------------------------------------------------------------


def desired_roles(roles: tuple[GroupRole, ...], groups: tuple[str, ...]) -> dict[str, Role]:
    """For each project the mapping names (by slug or id, as configured), the
    highest role the user's ``groups`` give there; absent when none does."""
    held = set(groups)
    best: dict[str, Role] = {}
    for entry in roles:
        if entry.group in held:
            current = best.get(entry.project)
            if current is None or outranks(entry.role, current):
                best[entry.project] = entry.role
    return best


def _link_user(session: Session, claims: Claims, config: OidcConfig, now: datetime) -> User:
    link = session.get(OidcIdentity, (claims.issuer, claims.subject))
    if link is not None:
        user = session.get(User, link.user_id)
        if user is None:  # the foreign key makes this unreachable
            raise OidcError("this sign-in's user is missing")
        link.last_login_at = now
        return user
    email = None
    if claims.email is not None:
        try:
            email = normalize_email(claims.email)
        except InvalidInputError:
            email = None
    if email is None:
        raise PermissionDeniedError("the identity provider gave no usable email address")
    if config.require_verified_email and not claims.email_verified:
        raise PermissionDeniedError("the identity provider did not verify your email address")
    user = session.scalars(select(User).where(User.email == email, User.kind == PERSON)).first()
    if user is not None and not claims.email_verified:
        # Only an address the provider vouches for may take over a known person.
        raise PermissionDeniedError(
            "your email belongs to a user here, and the identity provider did not verify it"
        )
    if user is None:
        user = session.get(User, create_person(session, email, claims.name).id)
        if user is None:  # just created
            raise OidcError("this sign-in's user is missing")
    session.add(
        OidcIdentity(
            issuer=claims.issuer,
            subject=claims.subject,
            user_id=user.id,
            created_at=now,
            last_login_at=now,
        )
    )
    session.flush()
    return user


def sync_roles(
    sessions: sessionmaker[Session], user_id: str, config: OidcConfig, claims: Claims
) -> None:
    """Bring the user's roles in the projects the mapping names in line with
    their groups (see the module's notes). Each project in its own
    transaction, so one project's refusal does not undo another's change."""
    wanted = desired_roles(config.roles, claims.groups)
    managed: dict[str, str] = {}  # project id -> the ref the config used
    with using(ALL_PROJECTS), sessions() as session:
        for ref in dict.fromkeys(entry.project for entry in config.roles):
            project = find_project(session, ref)
            if project is None:
                log.warning("oidc role mapping names an unknown project", extra={"project": ref})
                continue
            managed[project.id] = ref
    for project_id, ref in managed.items():
        role = wanted.get(ref)
        with using(project_id), sessions() as session:
            held = role_of(session, user_id)
            try:
                if role is not None and role != held:
                    set_role(session, user_id, role)
                elif role is None and held is not None:
                    remove_member(session, user_id)
                session.commit()
            except PreconditionError:
                session.rollback()
                log.warning(
                    "oidc sign-in kept the last admin of a project",
                    extra={"project": project_id, "user": user_id},
                )


@dataclass(frozen=True)
class SessionInfo:
    id: str
    user_id: str
    issuer: str
    created_at: datetime
    expires_at: datetime
    last_seen_at: datetime
    revoked_at: datetime | None


def session_info(row: WebSession) -> SessionInfo:
    return SessionInfo(
        row.id,
        row.user_id,
        row.issuer,
        as_utc(row.created_at),
        as_utc(row.expires_at),
        as_utc(row.last_seen_at),
        None if row.revoked_at is None else as_utc(row.revoked_at),
    )


@dataclass(frozen=True)
class SignedIn:
    user: UserInfo
    session: SessionInfo
    # The cookie's value; never stored and never shown again.
    token: str


def sign_in(
    sessions: sessionmaker[Session],
    config: OidcConfig,
    claims: Claims,
    now: datetime | None = None,
) -> SignedIn:
    """Map verified ``claims`` to a user, sync their roles and open a session.

    Raises :class:`PermissionDeniedError` when the provider vouched for no
    email (with ``require_verified_email``), the user is disabled, or the
    user ends up a member of no project."""
    stamp = now or utcnow()
    with using(ALL_PROJECTS), sessions() as session:
        user = _link_user(session, claims, config, stamp)
        user_id = user.id
        if user.disabled_at is not None:
            raise PermissionDeniedError("this user is disabled")
        session.commit()
    if config.roles:
        sync_roles(sessions, user_id, config, claims)
    with using(ALL_PROJECTS), sessions() as session:
        member = session.scalars(
            select(Membership.project_id).where(Membership.user_id == user_id)
        ).first()
        if member is None:
            raise PermissionDeniedError(
                "you are not a member of any project; ask an admin to add you"
            )
        session.execute(delete(WebSession).where(WebSession.expires_at < stamp - timedelta(days=1)))
        secret = secrets.token_urlsafe(32)
        row = WebSession(
            id=secrets.token_hex(8),
            user_id=user_id,
            digest=_digest(secret),
            issuer=claims.issuer,
            subject=claims.subject,
            created_at=stamp,
            expires_at=stamp + timedelta(seconds=config.session_seconds),
            last_seen_at=stamp,
        )
        session.add(row)
        found = session.get(User, user_id)
        session.commit()
        if found is None:  # the foreign key makes this unreachable
            raise OidcError("this sign-in's user is missing")
        return SignedIn(user_info(found), session_info(row), f"{SESSION_PREFIX}{row.id}_{secret}")


def authenticate_session(
    session: Session, token: str, config: OidcConfig, now: datetime | None = None
) -> tuple[UserInfo, SessionInfo] | None:
    """The user and session a cookie stands for, or None when it is
    malformed, unknown, wrong, revoked, expired, idle too long, or its user is
    disabled. Records when the session was last seen, at most once a minute;
    the caller commits. ``session`` needs no project: sessions and users are
    not project-owned."""
    match = _SESSION_TOKEN.fullmatch(token)
    if match is None:
        return None
    session_id, secret = match.groups()
    row = session.get(WebSession, session_id)
    known = _DUMMY_DIGEST if row is None else row.digest
    if not hmac.compare_digest(_digest(secret), known) or row is None:
        return None
    stamp = now or utcnow()
    if row.revoked_at is not None or as_utc(row.expires_at) <= stamp:
        return None
    if stamp - as_utc(row.last_seen_at) >= timedelta(seconds=config.idle_seconds):
        return None
    user = session.get(User, row.user_id)
    if user is None or user.disabled_at is not None:
        return None
    if stamp - as_utc(row.last_seen_at) >= LAST_SEEN_RESOLUTION:
        row.last_seen_at = stamp
        session.flush()
    return user_info(user), session_info(row)


def revoke_session(session: Session, token: str, now: datetime | None = None) -> bool:
    """End the session a cookie stands for. True if one was ended. The caller commits."""
    match = _SESSION_TOKEN.fullmatch(token)
    if match is None:
        return False
    session_id, secret = match.groups()
    row = session.get(WebSession, session_id)
    if row is None or not hmac.compare_digest(_digest(secret), row.digest):
        return False
    if row.revoked_at is not None:
        return False
    row.revoked_at = now or utcnow()
    session.flush()
    return True


def revoke_user_sessions(session: Session, user_id: str, now: datetime | None = None) -> int:
    """End every open session of the user. Returns how many. The caller commits."""
    stamp = now or utcnow()
    count = 0
    for row in session.scalars(
        select(WebSession).where(WebSession.user_id == user_id, WebSession.revoked_at.is_(None))
    ):
        row.revoked_at = stamp
        count += 1
    session.flush()
    return count


__all__ = [
    "CALLBACK_PATH",
    "LOGIN_COOKIE",
    "SESSION_COOKIE",
    "SIGNING_ALGORITHMS",
    "Claims",
    "GroupRole",
    "OidcClient",
    "OidcConfig",
    "OidcError",
    "PendingLogin",
    "ProviderMetadata",
    "SessionInfo",
    "SignedIn",
    "StartedLogin",
    "authenticate_session",
    "claim_at",
    "desired_roles",
    "groups_of",
    "pkce_challenge",
    "revoke_session",
    "revoke_user_sessions",
    "safe_next",
    "session_info",
    "sign_in",
    "start_login",
    "sync_roles",
    "take_login",
]
