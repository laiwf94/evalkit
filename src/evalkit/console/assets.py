"""The console's static files: read once, served from memory.

Only the files listed in :data:`FILES` are served, by exact name, so a path
can never reach outside the package. Each URL carries a digest of the file
(``?v=``), which lets a browser keep it for a year; a request whose ``v`` is
not the current digest still gets the file, but only with a short cache
lifetime. Scripts are referenced with Subresource Integrity.

htmx is vendored rather than fetched from a CDN: the Content Security Policy
allows scripts from evalkit's own origin only, the console works on networks
without internet access, and the exact bytes are pinned. :data:`HTMX_SHA384`
is the SRI digest of ``htmx.min.js`` from the npm package ``htmx.org``
version :data:`HTMX_VERSION` (package integrity
``sha512-Thx/WtpeOQqSrqBCw/A1cwGJGg4UrVa3+sW0GmrM3p4gJgO89ecH4qtbnyzDDWFvBTqjnIMCgELTNt636dtamA==``),
copied unmodified; a test refuses any other bytes. To upgrade, replace the
file, rename it to the new version, and update both constants.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

HTMX_VERSION: Final = "2.0.11"
HTMX_FILE: Final = f"htmx-{HTMX_VERSION}.min.js"
HTMX_SHA384: Final = "sha384-2OatzQy1H+Zd/IIrjr1TcuDGqLXeHhbooAyJY1KdQMKnr4LZ22k31GBLdYKHmVjg"

# The console's own script: keyboard shortcuts and "select all". Every page
# works without it.
SCRIPT_FILE: Final = "console.js"

STATIC_DIR: Final = Path(__file__).parent / "static"

_TYPES: Final[Mapping[str, str]] = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


@dataclass(frozen=True)
class Asset:
    name: str
    body: bytes
    content_type: str
    # Short digest for URLs and ETags; the SRI value for integrity attributes.
    version: str
    integrity: str

    @property
    def url(self) -> str:
        return f"/console/static/{self.name}?v={self.version}"

    @property
    def etag(self) -> str:
        return f'"{self.version}"'


def load(name: str) -> Asset:
    body = (STATIC_DIR / name).read_bytes()
    integrity = "sha384-" + base64.b64encode(hashlib.sha384(body).digest()).decode()
    return Asset(
        name,
        body,
        _TYPES[Path(name).suffix],
        hashlib.sha256(body).hexdigest()[:16],
        integrity,
    )


FILES: Final[Mapping[str, Asset]] = {
    name: load(name) for name in (HTMX_FILE, "htmx-LICENSE.txt", "console.css", SCRIPT_FILE)
}

if FILES[HTMX_FILE].integrity != HTMX_SHA384:  # pragma: no cover - a corrupted install
    raise RuntimeError(f"{HTMX_FILE} is not the pinned htmx {HTMX_VERSION}")


__all__ = ["FILES", "HTMX_FILE", "HTMX_SHA384", "HTMX_VERSION", "SCRIPT_FILE", "Asset"]
