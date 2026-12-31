"""The trace, drift and promotion pages in a real Chromium at 1440 and 390 px
(see ``tests.console.test_pages``). The server reads the online and drift
files of ``tests.test_drift`` so that its monitors are the ones the planted
drop was detected by."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlencode

import pytest

from tests.console.browser import Visit
from tests.test_console_traces import drifted, shop, sid, tid
from tests.test_drift import env_files

__all__ = ["drifted", "shop"]

P = "/console/p/default"


@pytest.fixture
def server_env(tmp_path: Path) -> dict[str, str]:
    return env_files(tmp_path)


def test_trace_search_and_a_trace(visit: Visit, shop: None) -> None:
    visit.check(f"{P}/traces")
    visit.check(f"{P}/traces?errors=true&service=support")
    visit.check(f"{P}/traces?" + urlencode({"filter": 'status = "error" or name ~ "tool"'}))
    visit.check(f"{P}/traces?" + urlencode({"filter": "service = "}), expect_status=400)
    visit.check(f"{P}/traces?since=yesterday", expect_status=400)
    visit.check(f"{P}/traces/{tid(1)}")
    visit.check(f"{P}/traces/{tid(1)}?span={sid(4)}")  # The failed model call.
    visit.check(f"{P}/traces/{tid(3)}")  # A missing parent and a hostile name.


def test_promotion(visit: Visit, shop: None) -> None:
    fields = {"dataset": "regressions", "filter": 'operation = "chat"', "tags": "production, bad"}
    visit.check(f"{P}/promote")
    visit.check(f"{P}/promote?" + urlencode(fields))
    visit.check(f"{P}/promote?" + urlencode({**fields, "preview": "1"}))


def test_drift(visit: Visit, drifted: None) -> None:
    visit.check(f"{P}/drift")
    visit.check(f"{P}/drift/helpful_drop")
    visit.check(f"{P}/drift/helpful_drop?page=2")
