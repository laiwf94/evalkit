"""A fake OpenID Connect provider behind an httpx2 MockTransport.

It serves discovery, a JWKS and a token endpoint, and plays the browser's
visit to the authorization endpoint through :meth:`FakeProvider.authorize`:
given the URL evalkit redirected to, it checks the request, signs the person
in and returns the callback query. The token endpoint checks the code, the
redirect URI, the PKCE verifier against the challenge and the client's
authentication, as a real provider would; every request is recorded.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import jwt
from cryptography.hazmat.primitives.asymmetric import ec, rsa

ISSUER = "https://idp.test/realms/evalkit"
CLIENT_ID = "evalkit-web"
CLIENT_SECRET = "client-secret-0123456789"
REDIRECT_URI = "https://evalkit.test/auth/callback"


def rsa_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def public_jwk(
    key: rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey, kid: str | None
) -> dict[str, Any]:
    if isinstance(key, rsa.RSAPrivateKey):
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    else:
        jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(key.public_key()))
    jwk["use"] = "sig"
    if kid is not None:
        jwk["kid"] = kid
    return dict(jwk)


@dataclass
class Person:
    sub: str
    email: str | None
    email_verified: bool = True
    name: str = ""
    groups: list[str] = field(default_factory=list)


@dataclass
class _Grant:
    person: Person
    nonce: str
    challenge: str
    redirect_uri: str
    extra: dict[str, Any]


@dataclass
class FakeProvider:
    issuer: str = ISSUER
    client_id: str = CLIENT_ID
    client_secret: str | None = CLIENT_SECRET
    client_auth: str = "client_secret_basic"
    clock: Callable[[], float] = time.time
    discovery_extra: dict[str, Any] = field(default_factory=dict)
    # Overrides for the token endpoint's answer (status, body) and for the
    # claims and header of the ID token it signs.
    token_status: int = 200
    token_body: dict[str, Any] | None = None
    keys: dict[str, rsa.RSAPrivateKey] = field(default_factory=dict)
    signing_kid: str = "k1"
    requests: list[httpx2.Request] = field(default_factory=list)
    grants: dict[str, _Grant] = field(default_factory=dict)
    down: bool = False

    def __post_init__(self) -> None:
        if not self.keys:
            self.keys = {"k1": rsa_key()}

    # What a test changes ----------------------------------------------------

    def rotate(self, kid: str) -> None:
        """Publish a new key and sign with it from now on."""
        self.keys[kid] = rsa_key()
        self.signing_kid = kid

    def count(self, path: str) -> int:
        return sum(1 for r in self.requests if r.url.path == path)

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)

    # The browser's visit -----------------------------------------------------

    def authorize(self, url: str, person: Person, **extra: Any) -> dict[str, str]:
        """Sign ``person`` in at the authorization endpoint ``url`` and return
        the query the provider sends the browser back with. ``extra`` goes
        into the ID token's claims (None removes a claim)."""
        parts = urlsplit(url)
        assert f"{parts.scheme}://{parts.netloc}{parts.path}" == f"{self.issuer}/auth"
        q = {k: v[0] for k, v in parse_qs(parts.query).items()}
        assert q["response_type"] == "code"
        assert q["client_id"] == self.client_id
        assert q["code_challenge_method"] == "S256"
        assert "openid" in q["scope"].split()
        code = secrets.token_urlsafe(16)
        self.grants[code] = _Grant(
            person, q["nonce"], q["code_challenge"], q["redirect_uri"], extra
        )
        return {"code": code, "state": q["state"]}

    def id_token(
        self,
        person: Person,
        nonce: str,
        *,
        extra: dict[str, Any] | None = None,
        header: dict[str, Any] | None = None,
        key: Any = None,
        algorithm: str = "RS256",
    ) -> str:
        now = int(self.clock())
        claims: dict[str, Any] = {
            "iss": self.issuer,
            "sub": person.sub,
            "aud": self.client_id,
            "exp": now + 300,
            "iat": now,
            "nonce": nonce,
            "email": person.email,
            "email_verified": person.email_verified,
            "name": person.name,
            "groups": person.groups,
        }
        for name, value in (extra or {}).items():
            if value is None:
                claims.pop(name, None)
            else:
                claims[name] = value
        if claims.get("email") is None:
            claims.pop("email", None)
        headers = {"kid": self.signing_kid, **(header or {})}
        if headers.get("kid") is None:
            headers.pop("kid")
        signing = key if key is not None else self.keys[self.signing_kid]
        return jwt.encode(claims, signing, algorithm=algorithm, headers=headers)

    # The provider's endpoints ------------------------------------------------

    def discovery(self) -> dict[str, Any]:
        return {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.issuer}/auth",
            "token_endpoint": f"{self.issuer}/token",
            "jwks_uri": f"{self.issuer}/certs",
            "id_token_signing_alg_values_supported": ["RS256", "ES256"],
            "code_challenge_methods_supported": ["S256"],
            **self.discovery_extra,
        }

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.down:
            raise httpx2.ConnectError("provider down", request=request)
        path = request.url.path
        base = urlsplit(self.issuer).path
        if path == f"{base}/.well-known/openid-configuration":
            return httpx2.Response(200, json=self.discovery())
        if path == f"{base}/certs":
            return httpx2.Response(
                200, json={"keys": [public_jwk(k, kid) for kid, k in self.keys.items()]}
            )
        if path == f"{base}/token" and request.method == "POST":
            return self._token(request)
        return httpx2.Response(404, json={"error": "not_found"})

    def _authenticated(self, request: httpx2.Request, form: dict[str, str]) -> bool:
        if self.client_auth == "client_secret_basic":
            header = request.headers.get("authorization", "")
            if not header.startswith("Basic "):
                return False
            user, _, password = base64.b64decode(header[6:]).decode().partition(":")
            return user == self.client_id and password == self.client_secret
        if form.get("client_id") != self.client_id:
            return False
        if self.client_auth == "client_secret_post":
            return form.get("client_secret") == self.client_secret
        return "client_secret" not in form and "authorization" not in request.headers

    def _token(self, request: httpx2.Request) -> httpx2.Response:
        assert request.headers["content-type"] == "application/x-www-form-urlencoded"
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        if not self._authenticated(request, form):
            return httpx2.Response(401, json={"error": "invalid_client"})
        grant = self.grants.pop(form.get("code", ""), None)
        if grant is None or form.get("grant_type") != "authorization_code":
            return httpx2.Response(400, json={"error": "invalid_grant"})
        if form.get("redirect_uri") != grant.redirect_uri:
            return httpx2.Response(400, json={"error": "invalid_grant"})
        verifier = form.get("code_verifier", "")
        digest = hashlib.sha256(verifier.encode()).digest()
        if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != grant.challenge:
            return httpx2.Response(400, json={"error": "invalid_grant"})
        if self.token_status != 200:
            return httpx2.Response(self.token_status, json={"error": "server_error"})
        body = self.token_body
        if body is None:
            body = {
                "access_token": secrets.token_urlsafe(16),
                "token_type": "Bearer",
                "id_token": self.id_token(grant.person, grant.nonce, extra=grant.extra),
            }
        return httpx2.Response(200, json=body)
