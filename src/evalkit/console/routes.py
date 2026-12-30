"""The console's routes: every page and form, the static files and sign-out.

Kept apart from ``evalkit.console`` because the page modules
(``evalkit.console.runs``) build on it; the permission each route needs is in
``evalkit.authz.CONSOLE_ROUTES``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

from fastapi import FastAPI

from evalkit.console import (
    PREFIX,
    drafts,
    home,
    labels,
    playground,
    project_page,
    runs,
    sign_out,
    static_file,
)
from evalkit.console import datasets as dataset_pages
from evalkit.console import drift as drift_pages
from evalkit.console import traces as trace_pages

# Pages about one project, under /console/p/{project}.
PROJECT_PAGES: Final[dict[str, Callable[..., Any]]] = {
    "": project_page,
    "/datasets": dataset_pages.datasets_page,
    "/datasets/{name}": dataset_pages.dataset_page,
    "/datasets/{name}/versions/{version}": dataset_pages.version_page,
    "/datasets/{name}/diff": dataset_pages.diff_page,
    "/runs": runs.runs_page,
    "/runs/{run_id}": runs.run_page,
    "/compare": runs.compare_page,
    "/queues": labels.queues_page,
    "/queues/{queue}": labels.queue_page,
    "/queues/{queue}/label": labels.label_page,
    "/generations": drafts.generations_page,
    "/generations/{generation_id}": drafts.generation_page,
    "/traces": trace_pages.traces_page,
    "/traces/{trace_id}": trace_pages.trace_page,
    "/drift": drift_pages.drift_page,
    "/drift/{monitor}": drift_pages.monitor_page,
    "/promote": trace_pages.promote_page,
    "/playground": playground.playground_page,
    "/playground/{name}": playground.prompt_page,
    "/playground/{name}/trials/{base}/{edit}": playground.trial_page,
    "/playground/{name}/trials/{base}/{edit}/events": playground.events_page,
}

# Changes, as form POSTs under /console/p/{project}: each checks the CSRF token
# and origin, is audited, and answers with a redirect to the page it changed.
PROJECT_FORMS: Final[dict[str, Callable[..., Any]]] = {
    "/queues/{queue}/label": labels.label_action,
    "/queues/{queue}/adjudicate": labels.adjudicate_action,
    "/generations/{generation_id}/review": drafts.review_action,
    "/promote": trace_pages.promote_action,
    "/playground/{name}": playground.try_action,
    "/playground/{name}/trials/{base}/{edit}/promote": playground.promote_action,
}


def install(app: FastAPI, *, sign_in: bool) -> None:
    """Add the console's routes to ``app``; sign-out only with sign-in."""
    app.add_api_route(PREFIX, home, methods=["GET"], include_in_schema=False)
    for path, page in PROJECT_PAGES.items():
        app.add_api_route(
            PREFIX + "/p/{project}" + path, page, methods=["GET"], include_in_schema=False
        )
    for path, form in PROJECT_FORMS.items():
        app.add_api_route(
            PREFIX + "/p/{project}" + path, form, methods=["POST"], include_in_schema=False
        )
    app.add_api_route(
        PREFIX + "/static/{name}", static_file, methods=["GET"], include_in_schema=False
    )
    if sign_in:
        app.add_api_route(PREFIX + "/sign-out", sign_out, methods=["POST"], include_in_schema=False)


__all__ = ["PROJECT_FORMS", "PROJECT_PAGES", "install"]
