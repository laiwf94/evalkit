"""Every console page route is checked in the browser by a named test, so a
new page cannot be added without one."""

from __future__ import annotations

import importlib

from evalkit.console.routes import PROJECT_PAGES

# Route (under /console/p/{project}, or "/console" itself) -> the test that
# loads it at both widths. The event stream is not a page: the trial test
# watches it drive the page.
CHECKED_BY = {
    "/console": "test_pages.test_the_overview_and_a_project",
    "": "test_pages.test_the_overview_and_a_project",
    "/datasets": "test_pages.test_datasets_versions_and_diffs",
    "/datasets/{name}": "test_pages.test_datasets_versions_and_diffs",
    "/datasets/{name}/versions/{version}": "test_pages.test_datasets_versions_and_diffs",
    "/datasets/{name}/diff": "test_pages.test_datasets_versions_and_diffs",
    "/runs": "test_pages.test_runs_a_run_and_comparisons",
    "/runs/{run_id}": "test_pages.test_runs_a_run_and_comparisons",
    "/compare": "test_pages.test_runs_a_run_and_comparisons",
    "/queues": "test_pages.test_queues_and_the_labelling_workspace",
    "/queues/{queue}": "test_pages.test_queues_and_the_labelling_workspace",
    "/queues/{queue}/label": "test_pages.test_queues_and_the_labelling_workspace",
    "/generations": "test_pages.test_draft_review",
    "/generations/{generation_id}": "test_pages.test_draft_review",
    "/traces": "test_trace_pages.test_trace_search_and_a_trace",
    "/traces/{trace_id}": "test_trace_pages.test_trace_search_and_a_trace",
    "/drift": "test_trace_pages.test_drift",
    "/drift/{monitor}": "test_trace_pages.test_drift",
    "/promote": "test_trace_pages.test_promotion",
    "/playground": "test_playground_pages.test_the_playground_pages",
    "/playground/{name}": "test_playground_pages.test_the_playground_pages",
    "/playground/{name}/trials/{base}/{edit}": (
        "test_playground_pages.test_a_trial_watched_live_and_promoted"
    ),
    "/playground/{name}/trials/{base}/{edit}/events": (
        "test_playground_pages.test_a_trial_watched_live_and_promoted"
    ),
}


def test_every_page_route_has_a_browser_test() -> None:
    assert set(CHECKED_BY) == {"/console", *PROJECT_PAGES}
    for test in set(CHECKED_BY.values()):
        module, name = test.split(".")
        assert callable(getattr(importlib.import_module(f"tests.console.{module}"), name)), test
