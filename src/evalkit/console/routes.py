"""The console's routes: every page, the static files and sign-out.

Kept apart from ``evalkit.console`` because the page modules
(``evalkit.console.runs``) build on it; the permission each route needs is in
``evalkit.authz.CONSOLE_ROUTES``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

from fastapi import FastAPI

from evalkit.console import PREFIX, home, project_page, runs, sign_out, static_file

# Pages about one project, under /console/p/{project}.
PROJECT_PAGES: Final[dict[str, Callable[..., Any]]] = {
    "": project_page,
    "/runs": runs.runs_page,
    "/runs/{run_id}": runs.run_page,
    "/compare": runs.compare_page,
}


def install(app: FastAPI, *, sign_in: bool) -> None:
    """Add the console's routes to ``app``; sign-out only with sign-in."""
    app.add_api_route(PREFIX, home, methods=["GET"], include_in_schema=False)
    for path, page in PROJECT_PAGES.items():
        app.add_api_route(
            PREFIX + "/p/{project}" + path, page, methods=["GET"], include_in_schema=False
        )
    app.add_api_route(
        PREFIX + "/static/{name}", static_file, methods=["GET"], include_in_schema=False
    )
    if sign_in:
        app.add_api_route(PREFIX + "/sign-out", sign_out, methods=["POST"], include_in_schema=False)


__all__ = ["PROJECT_PAGES", "install"]
