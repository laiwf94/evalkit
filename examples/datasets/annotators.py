"""Three simulated annotators and an adjudicator, labelling through the API.

    python examples/datasets/annotators.py --url http://127.0.0.1:8080 \\
        --token "$TOKEN" --run label:support-next --queue examples/datasets/queue.toml

Creates the queue in ``queue.toml`` over the run's answers
(``POST /v1/annotation-queues``), then starts one thread per annotator. Each
claims its next item (``POST .../claim``), grades it and submits the grade
(``POST .../submit``) until the queue has nothing left for it, so the three
work through the queue at once, the way three people would. Then the
adjudicator gives every disputed item its final grade (``POST .../adjudicate``).

Each annotator grades an answer against the reference the way a careful
reader would (``true_grade``): 1 for no answer or a number the reference does
not give, 5 when every sentence of the reference is in the answer, 2 when a
missing sentence holds a number, and 3 when at most half the reference is
missing (2 otherwise). Then each has a habit, decided by a hash of their name
and the case, so a rerun gives the same labels:

* ana grades as above;
* ben is lenient: a 2, 3 or 4 becomes one higher for 30% of items;
* cleo is strict: a 3, 4 or 5 becomes one lower for 15% of items.

The adjudicator, dee, gives each disputed item the careful grade. Uses only
the standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import threading
import tomllib
import urllib.parse
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from server import NOT_FOUND, numbers, sentences, words

ADJUDICATOR = "dee"
# The share of a reference sentence's words an answer must repeat to cover it.
COVERED = 0.7


def true_grade(reference: str, answer: str) -> int:
    """The grade a careful reader gives ``answer`` against ``reference``."""
    if answer.strip() == NOT_FOUND or numbers(answer) - numbers(reference):
        return 1
    have = set(words(answer))
    parts = sentences(reference)

    def covered(sentence: str) -> bool:
        wanted = set(words(sentence))
        return not wanted or len(wanted & have) / len(wanted) >= COVERED

    missing = [s for s in parts if not covered(s)]
    if not missing:
        return 5
    if any(numbers(s) for s in missing):
        return 2
    return 3 if 2 * len(missing) <= len(parts) else 2


def chance(annotator: str, case_id: str) -> float:
    """A number in [0, 1) fixed by the annotator and the case."""
    digest = hashlib.sha256(f"{annotator}:{case_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def ana(grade: int, case_id: str) -> int:
    return grade


def ben(grade: int, case_id: str) -> int:
    return grade + 1 if 2 <= grade <= 4 and chance("ben", case_id) < 0.3 else grade


def cleo(grade: int, case_id: str) -> int:
    return grade - 1 if grade >= 3 and chance("cleo", case_id) < 0.15 else grade


ANNOTATORS: dict[str, Callable[[int, str], int]] = {"ana": ana, "ben": ben, "cleo": cleo}


class ApiError(Exception):
    """A request the API refused."""


def label_for(annotator: str, case_id: str, item: dict[str, Any]) -> int:
    expected = item.get("expected")
    reference = expected if isinstance(expected, str) else json.dumps(expected)
    return ANNOTATORS[annotator](true_grade(reference, str(item.get("output", ""))), case_id)


class Api:
    """The evalkit API over plain HTTP, as a person's labelling tool would call it."""

    def __init__(self, url: str, token: str) -> None:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "http" or not parts.hostname:
            raise ApiError(f"{url}: give the API as http://HOST:PORT")
        self.host = parts.hostname
        self.port = parts.port or 80
        self.token = token

    def call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        conn = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            conn.request(method, path, body=data, headers=headers)
            response = conn.getresponse()
            raw = response.read()
        finally:
            conn.close()
        if response.status >= 400:
            detail = raw.decode(errors="replace")
            raise ApiError(f"{method} {path}: HTTP {response.status}: {detail}")
        return response.status, (json.loads(raw) if raw else None)

    def run_id(self, ref: str) -> str:
        if not ref.startswith("label:"):
            return ref
        label = ref.removeprefix("label:")
        _, body = self.call("GET", f"/v1/runs?label={urllib.parse.quote(label)}&limit=1")
        if not body["runs"]:
            raise ApiError(f"no run labelled {label!r}")
        return str(body["runs"][0]["run_id"])


def annotate(api: Api, queue: str, annotator: str, given: Counter[str], errors: list[str]) -> None:
    try:
        _annotate(api, queue, annotator, given)
    except (ApiError, OSError) as exc:
        errors.append(f"{annotator}: {exc}")


def _annotate(api: Api, queue: str, annotator: str, given: Counter[str]) -> None:
    path = f"/v1/annotation-queues/{urllib.parse.quote(queue)}"
    while True:
        status, claim = api.call("POST", f"{path}/claim", {"annotator": annotator})
        if status == 204:
            return
        label = label_for(annotator, claim["case_id"], claim["item"])
        api.call(
            "POST",
            f"{path}/submit",
            {"annotator": annotator, "case_id": claim["case_id"], "label": label},
        )
        given[annotator] += 1


def adjudicate(api: Api, queue: str) -> int:
    path = f"/v1/annotation-queues/{urllib.parse.quote(queue)}"
    disputed: list[dict[str, Any]] = []
    offset = 0
    while True:
        _, body = api.call("GET", f"{path}/tasks?status=disputed&limit=500&offset={offset}")
        disputed.extend(body["tasks"])
        if len(body["tasks"]) < 500:
            break
        offset += 500
    for task in disputed:
        expected = task["item"].get("expected")
        reference = expected if isinstance(expected, str) else json.dumps(expected)
        grade = true_grade(reference, str(task["item"].get("output", "")))
        api.call(
            "POST",
            f"{path}/adjudicate",
            {"adjudicator": ADJUDICATOR, "case_id": task["case_id"], "label": grade},
        )
    return len(disputed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="the evalkit API")
    parser.add_argument("--token", required=True)
    parser.add_argument("--run", required=True, help="run id or label:NAME")
    parser.add_argument("--queue", required=True, help="TOML file with an [annotate] table")
    args = parser.parse_args(argv)
    spec = tomllib.loads(Path(args.queue).read_text(encoding="utf-8"))["annotate"]
    try:
        api = Api(args.url, args.token)
        spec["run"] = api.run_id(args.run)
        _, queue = api.call("POST", "/v1/annotation-queues", spec)
    except (ApiError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    name = queue["name"]
    print(f"queue {name}: {queue['tasks']} answers, {queue['overlap']} labels each")

    given: Counter[str] = Counter()
    errors: list[str] = []
    threads = [
        threading.Thread(target=annotate, args=(api, name, who, given, errors), name=who)
        for who in ANNOTATORS
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("labels given: " + ", ".join(f"{who} {given[who]}" for who in ANNOTATORS))
    try:
        settled = adjudicate(api, name)
    except (ApiError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"{ADJUDICATOR} settled {settled} disputed answers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
