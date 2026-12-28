"""What keeps the console's pages safe to open in a signed-in browser.

**Headers.** Every console response carries a Content Security Policy that
allows scripts, styles, images and requests from evalkit's own origin only,
with no inline script or style, no ``eval``, no plugins, no framing and no
``<base>``; forms may only submit back to evalkit. It also says
``nosniff``, sends the referrer only to evalkit itself, isolates the window
from any page that opened it, and turns off browser features the console
never uses. Pages are ``no-store``: they show project data and must not be
kept by a shared cache or the back button after sign-out.

**CSRF.** A form that changes something carries a token, and so does every
htmx request (as ``X-CSRF-Token``, from ``hx-headers`` on ``<body>``). The
token is an HMAC of the browser's own secret: the sign-in session cookie
when there is one, otherwise a random ``evalkit_csrf`` cookie the console
sets. Both are HttpOnly, so a page on another site can neither read them nor
compute the token, and the token needs no server-side state, so any replica
checks it. A change must also carry evalkit's own ``Origin`` when the browser
sends one, and must not say ``Sec-Fetch-Site: cross-site``: three
independent checks, any of which refuses.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from collections.abc import Mapping
from typing import Final
from urllib.parse import urlsplit

CSRF_COOKIE: Final = "evalkit_csrf"
CSRF_FIELD: Final = "csrf_token"
CSRF_HEADER: Final = "x-csrf-token"
_CSRF_CONTEXT: Final = b"evalkit console csrf v1"

CONTENT_SECURITY_POLICY: Final = "; ".join(
    (
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",
        "connect-src 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "object-src 'none'",
    )
)

SECURITY_HEADERS: Final[Mapping[str, str]] = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
}


def new_secret() -> str:
    """A value for the ``evalkit_csrf`` cookie."""
    return secrets.token_urlsafe(32)


def csrf_token(secret: str) -> str:
    """The token a page embeds for the browser holding ``secret``."""
    mac = hmac.new(secret.encode(), _CSRF_CONTEXT, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(mac).rstrip(b"=").decode()


def csrf_valid(secret: str | None, token: str | None) -> bool:
    """Whether ``token`` was made for the browser holding ``secret``."""
    if not secret or not token or len(token) > 128:
        return False
    return hmac.compare_digest(csrf_token(secret).encode(), token.encode("utf-8", "replace"))


def origin_of(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}".lower()


def same_origin(headers: Mapping[str, str], own: str) -> bool:
    """Whether a state-changing request may come from this browser context:
    its ``Origin``, when sent, is ``own``, and Fetch Metadata does not call it
    cross-site. Browsers send ``Origin`` with every form POST and fetch, so a
    request without one is a non-browser client, which CSRF cannot reach."""
    origin = headers.get("origin")
    if origin is not None and origin.strip().lower() != own:
        return False
    return headers.get("sec-fetch-site", "").lower() not in {"cross-site", "same-site"}


__all__ = [
    "CONTENT_SECURITY_POLICY",
    "CSRF_COOKIE",
    "CSRF_FIELD",
    "CSRF_HEADER",
    "SECURITY_HEADERS",
    "csrf_token",
    "csrf_valid",
    "new_secret",
    "origin_of",
    "same_origin",
]
