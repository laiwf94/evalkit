"""The datasets demo end to end: examples/datasets/server.py (a case writer, two
builds of a support assistant, a grader, a cluster namer and an embedding
model, standard library only) and examples/datasets/annotators.py behind the
configs in examples/datasets, driven the way examples/datasets/demo.sh drives
them: the CLI in process, the annotators over HTTP against the real API.

The generation drafts one case per help-centre entry, 52 in all, and marks the
two entries that appear in two documents as duplicates; the other 50 are
approved as version 1. Three annotators label the production build's answers
through the queue, their alpha is the alpha of the labels they gave, the final
labels are the careful grades, and the grader calibrates against them. The
build under review is no worse over all 50 cases, its shipping slice fails the
gate, and its failures form one new cluster (the stale shipping figures) while
production's form one resolved cluster (answers cut short). Then the fakes and
the annotators themselves.
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import math
import os
import sys
import threading
import time
import tomllib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import uvicorn
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from evalkit import cli
from evalkit.agreement import krippendorff_alpha
from evalkit.api import build
from evalkit.clusters import NAME_SYSTEM
from evalkit.config import Settings
from evalkit.datasets import get_dataset, load_cases
from evalkit.db import make_engine, make_session_factory
from evalkit.db.models import Result
from evalkit.generate import GENERATE_SYSTEM
from evalkit.runspec import RunConfig
from evalkit.scorers.calibration import cohens_kappa
from evalkit.scorers.judge import _RUBRIC_SYSTEM
from evalkit.scorers.registry import JudgeSpec

ROOT = Path(__file__).parent.parent
DS = ROOT / "examples" / "datasets"
TOKEN = "test-annotators-0123456789"
TOPICS = ("account", "billing", "orders", "returns", "shipping")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"datasets_{name}", DS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered first: dataclasses look their module up while the class is made.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fake = _load("server")
annotators = _load("annotators")


def entries() -> list[tuple[str, str, str]]:
    """Every (document, question, answer) of docs/, in the generation's order."""
    out = []
    for path in sorted((DS / "docs").glob("*.md")):
        for question, answer in fake.entries(path.read_text()):
            out.append((f"docs/{path.name}", question, answer))
    return out


class Api:
    """The real API app on uvicorn in a thread, on a port it picks."""

    def __init__(self, url: str) -> None:
        settings = Settings.from_env(
            {"EVALKIT_API_TOKENS": TOKEN, "EVALKIT_DATABASE_URL": url, "EVALKIT_LOG_LEVEL": "ERROR"}
        )
        app, self.engine = build(settings)
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None, access_log=False)
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 20
        while not self.server.started:
            assert time.monotonic() < deadline, "the API did not start"
            time.sleep(0.02)
        self.port = self.server.servers[0].sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.server.should_exit = True
        self.thread.join(20)
        self.engine.dispose()


class Demo:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.service = fake.Service()
        self.server = fake.make_server("127.0.0.1", 0, self.service)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]
        # The checked-in operator file on the port picked, as demo.sh writes it.
        text = (DS / "providers.toml").read_text()
        assert ":8767" in text
        providers = tmp_path / "providers.toml"
        providers.write_text(text.replace(":8767", f":{self.port}"))
        monkeypatch.setenv("EVALKIT_PROVIDERS_FILE", str(providers))
        monkeypatch.setenv("EVALKIT_PRICES_FILE", str(DS / "prices.toml"))
        self.url = f"sqlite:///{tmp_path / 'datasets.db'}"
        monkeypatch.setenv("EVALKIT_DATABASE_URL", self.url)
        self.engine = make_engine(self.url)
        self.sessions: sessionmaker[Session] = make_session_factory(self.engine)
        self.tmp = tmp_path

    def evalkit(self, *args: str, expect: int = 0) -> str:
        out = io.StringIO()
        code = cli.main(list(args), out=out)
        assert code == expect, f"exit {code}\n{out.getvalue()}"
        return out.getvalue()

    def json(self, *args: str, expect: int = 0) -> Any:
        return json.loads(self.evalkit(*args, "--json", expect=expect))

    def scores(self, run_id: str) -> dict[str, float | None]:
        with self.sessions() as s:
            return {
                r.case_id: (r.scores or {})["judge"]["value"]
                for r in s.scalars(select(Result).where(Result.run_id == run_id))
            }

    def outputs(self, run_id: str) -> dict[str, str]:
        with self.sessions() as s:
            return {
                r.case_id: str(r.output)
                for r in s.scalars(select(Result).where(Result.run_id == run_id))
            }

    def requests(self) -> Counter[str]:
        with self.service.lock:
            return Counter(self.service.counts)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.engine.dispose()


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Demo]:
    for key in list(os.environ):
        if key.upper().endswith("_PROXY") or key.startswith(("EVALKIT_", "ANTHROPIC_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.chdir(ROOT)
    d = Demo(tmp_path, monkeypatch)
    yield d
    d.close()


def run_id(output: str) -> str:
    first = output.split()
    assert first[0] == "run", output
    return first[1]


def topic(document: str) -> str:
    return next(t for t in TOPICS if Path(document).name.startswith(t))


def generate_and_approve(demo: Demo) -> tuple[str, dict[str, Any]]:
    """Run the generation and approve it, as demo.sh does: (generation id, cases by id)."""
    demo.evalkit("generate", "examples/datasets/generate.toml")
    (generation,) = demo.json("drafts", "list", "--dataset", "help-centre")
    demo.evalkit("drafts", "approve", generation["id"], "--all", "--note", "reviewed")
    with demo.sessions() as s:
        cases = {c.id: c for c in load_cases(s, get_dataset(s, "help-centre"))}
    return generation["id"], cases


# ---------------------------------------------------------------- end to end


def check_generation(demo: Demo) -> dict[str, Any]:
    """One draft per entry, the two repeated entries marked duplicate, and the
    other 50 approved as version 1 with their topic tags. Returns the cases."""
    generation, cases = generate_and_approve(demo)
    every = entries()
    assert len(every) == 52
    drafts = demo.json("drafts", "show", generation, "--limit", "100")["drafts"]
    assert len(drafts) == 52
    assert Counter(d["status"] for d in drafts) == {"approved": 50, "duplicate": 2}
    duplicates = sorted(
        (d["source"], d["case"]["input"]["question"]) for d in drafts if d["status"] == "duplicate"
    )
    assert duplicates == [
        ("docs/billing-payments.md", "How do I contact support?"),
        ("docs/returns-refunds.md", "When will my refund arrive?"),
    ]

    log = demo.json("dataset", "log", "help-centre")
    assert [v["version"] for v in log] == [1]
    first: dict[str, tuple[str, str]] = {}
    for document, question, answer in every:
        first.setdefault(question, (document, answer))
    assert len(cases) == 50
    for case in cases.values():
        document, answer = first[case.input["question"]]
        assert case.expected == answer
        assert case.metadata["source"] == document
        assert tuple(case.tags) == ("synthetic", topic(document))
    assert Counter(c.tags[1] for c in cases.values()) == dict.fromkeys(TOPICS, 10)
    return cases


def check_annotation(
    demo: Demo, cases: dict[str, Any], base: str, capsys: pytest.CaptureFixture[str]
) -> dict[str, int]:
    """Three annotators label through the API, their alpha is reported, and the
    adjudicated labels are the careful grades. Returns the final labels."""
    api = Api(demo.url)
    try:
        args = ["--url", api.url, "--token", TOKEN, "--run", "label:support"]
        code = annotators.main([*args, "--queue", str(DS / "queue.toml")])
    finally:
        api.close()
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "labels given: ana 50, ben 50, cleo 50" in printed

    outputs = demo.outputs(base)
    truth = {i: annotators.true_grade(cases[i].expected, outputs[i]) for i in cases}
    given = {
        i: [annotators.ANNOTATORS[a](truth[i], i) for a in ("ana", "ben", "cleo")] for i in cases
    }
    disputed = {i for i, labels in given.items() if len(set(labels)) > 1}
    assert disputed
    assert f"dee settled {len(disputed)} disputed answers" in printed

    agreement = demo.json("annotate", "agreement", "support-review")
    assert agreement["labels"] == 150
    expected = krippendorff_alpha(list(given.values()), "ordinal", values=[1, 2, 3, 4, 5])
    assert agreement["alpha"]["alpha"] == pytest.approx(expected.alpha)
    assert agreement["alpha"]["alpha"] > 0.8
    tasks = demo.json("annotate", "show", "support-review", "--limit", "100")["tasks"]
    statuses = Counter(t["status"] for t in tasks)
    assert statuses == {"agreed": 50 - len(disputed), "adjudicated": len(disputed)}
    assert all(len({a["annotator"] for a in t["assignments"]}) == 3 for t in tasks)
    return truth


def check_calibration(demo: Demo, truth: dict[str, int], base_scores: dict[str, Any]) -> None:
    """The exported labels calibrate the grader both runs use."""
    labels = demo.tmp / "labels.jsonl"
    demo.evalkit("annotate", "export", "support-review", "-o", str(labels))
    exported = [json.loads(line) for line in labels.read_text().splitlines()]
    assert {row["id"]: row["label"] for row in exported} == truth
    report = demo.json("calibrate", "--judge", "examples/datasets/judge.toml", str(labels))
    judged = {i: round(v * 4) + 1 for i, v in base_scores.items() if v is not None}
    ids = sorted(truth)
    assert report["n"] == report["judged"] == 50
    kappa = cohens_kappa([truth[i] for i in ids], [judged[i] for i in ids], [1, 2, 3, 4, 5])
    assert report["kappa"] == pytest.approx(kappa)
    assert report["weighted_kappa"] >= 0.6
    assert set(report["disagreements"]) == {i for i in ids if truth[i] != judged[i]}


def check_review(demo: Demo, cases: dict[str, Any], base_scores: dict[str, Any]) -> None:
    """The build under review: no change over all cases, a failing shipping slice,
    and one new cluster of stale figures beside one resolved of cut-short answers."""
    nxt = run_id(demo.evalkit("run", "examples/datasets/support-next.toml"))
    shipping = {i for i, c in cases.items() if "shipping" in c.tags}
    (customs,) = [i for i, c in cases.items() if c.input["question"].startswith("Do I pay customs")]
    for case_id, value in demo.scores(nxt).items():
        wrong = case_id in shipping and case_id != customs
        assert value == (0.0 if wrong else 1.0), case_id

    rules = ("--rules", "examples/datasets/gate.toml")
    gate = demo.json("gate", "label:support", "label:support-next", *rules, expect=1)
    assert gate["regressions"] == []
    assert [c["verdict"] for c in gate["comparisons"]] == ["no detectable change"]
    verdicts = {s["name"]: s["comparisons"][0]["verdict"] for s in gate["slices"]["slices"]}
    assert set(verdicts) == {"synthetic", *TOPICS}
    assert verdicts.pop("shipping") == "worse"
    assert set(verdicts.values()) == {"no detectable change"}
    assert gate["failures"] == ["slice shipping: judge regressed"]

    config = ("--config", "examples/datasets/clusters.toml", "--limit", "50")
    clusters = demo.json(
        "report", "clusters", "label:support-next", "--baseline", "label:support", *config
    )
    found = {c["name"]: c for c in clusters["clusters"]}
    assert set(found) == {"wrong delivery figures", "cut-short answers"}
    new = found["wrong delivery figures"]
    assert (new["change"], new["candidate"], new["baseline"]) == ("new", 9, 0)
    assert set(new["new_failures"]) == shipping - {customs}
    assert new["named_by"] == "model"
    resolved = found["cut-short answers"]
    assert resolved["change"] == "resolved"
    assert set(resolved["fixed"]) == {
        i for i, v in base_scores.items() if v is not None and v < 0.5
    }


def test_the_demo_from_documents_to_a_slice_gate_and_clusters(
    demo: Demo, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = check_generation(demo)
    # Production: one-sentence answers lose what the second sentence says.
    base = run_id(demo.evalkit("run", "examples/datasets/support.toml"))
    base_scores = demo.scores(base)
    assert Counter(base_scores.values()) == {1.0: 35, 0.5: 6, 0.25: 9}
    assert all(base_scores[i] == 1.0 for i, c in cases.items() if "shipping" in c.tags)
    truth = check_annotation(demo, cases, base, capsys)
    check_calibration(demo, truth, base_scores)
    check_review(demo, cases, base_scores)


def test_rerunning_the_demo_sends_no_model_request(demo: Demo) -> None:
    generation, _ = generate_and_approve(demo)
    demo.evalkit("run", "examples/datasets/support.toml")
    demo.evalkit("run", "examples/datasets/support-next.toml")
    clusters = ("--baseline", "label:support", "--config", "examples/datasets/clusters.toml")
    demo.evalkit("report", "clusters", "label:support-next", *clusters)
    before = demo.requests()
    assert before["/v1/chat/completions writer-1"] == 10
    assert before["/v1/embeddings embed-1"] == 1

    again = demo.json("generate", "examples/datasets/generate.toml")
    assert again["id"] != generation
    assert again["cached_calls"] == 10
    demo.evalkit("run", "examples/datasets/support.toml", "--label", "support-again")
    demo.evalkit("run", "examples/datasets/support-next.toml", "--label", "support-next-again")
    demo.evalkit("report", "clusters", "label:support-next", *clusters)
    assert demo.requests() == before


def test_the_demo_configs_parse_and_share_one_grader() -> None:
    runs = {}
    for name in ("support.toml", "support-next.toml"):
        raw = tomllib.loads((DS / name).read_text())
        runs[name] = raw
        RunConfig.model_validate(raw)
    base, cand = runs["support.toml"], runs["support-next.toml"]
    assert (base["label"], cand["label"]) == ("support", "support-next")
    assert (base["target"]["model"], cand["target"]["model"]) == ("assistant-1", "assistant-2")
    assert {
        **cand,
        "label": "support",
        "target": {**cand["target"], "model": "assistant-1"},
    } == base

    # The judge that is calibrated is the judge both runs use.
    judge = tomllib.loads((DS / "judge.toml").read_text())["judge"]
    (scorer,) = base["scorers"]
    assert JudgeSpec.model_validate({"type": "judge", **judge}) == JudgeSpec.model_validate(scorer)

    gate = tomllib.loads((DS / "gate.toml").read_text())["gate"]
    assert gate == {"by": "tag", "min_slice_size": 8, "require": ["shipping"]}


def test_the_fake_recognises_evalkits_prompts() -> None:
    assert GENERATE_SYSTEM.startswith(fake.GENERATE)
    assert _RUBRIC_SYSTEM.startswith(fake.GRADE)
    assert NAME_SYSTEM.startswith(fake.NAME)


# ---------------------------------------------------------------- the fakes


def test_the_writer_writes_one_case_per_entry_up_to_the_number_asked() -> None:
    system = (
        "You write test cases for evaluating an AI system.\n\nGive each case the tags from "
        "this list that apply to it, and no others:\naccount, shipping.\n\n<instructions>\n"
    )
    document = "# T\n\n## Can I fly?\nNo. Never.\n\n## Can I swim?\nYes, in 2 pools.\n"
    prompt = f'<document id="docs/shipping-x.md">\n{document}\n</document>\n\nWrite 1 test cases'
    assert fake.write_cases(system, prompt) == {
        "cases": [{"input": "Can I fly?", "expected": "No. Never.", "tags": ["shipping"]}]
    }
    written = fake.write_cases("no tags", prompt.replace("Write 1", "Write 5"))
    assert [c["input"] for c in written["cases"]] == ["Can I fly?", "Can I swim?"]
    assert all(c["tags"] == [] for c in written["cases"])
    with pytest.raises(fake.BadRequestError):
        fake.write_cases(system, "Write 3 test cases")


def test_the_assistants_answer_from_their_own_knowledge_base() -> None:
    a = fake.Assistants()
    q = "How long does standard delivery take?"
    assert a.answer("assistant-1", q) == "Standard delivery takes 3 to 5 business days."
    assert a.answer("assistant-2", q) == "Standard delivery takes 5 to 7 business days."
    two = "How do I reset my password?"
    assert a.answer("assistant-1", two).endswith("reset link.")
    assert a.answer("assistant-2", two).endswith("expires after 60 minutes.")
    # The stale index has no parcel lockers; nothing else is close enough.
    locker = "Can I pick up my order from a parcel locker?"
    assert a.answer("assistant-1", locker).startswith("Yes, choose a parcel locker")
    assert a.answer("assistant-2", locker) == fake.NOT_FOUND
    assert a.answer("assistant-1", "the of and") == fake.NOT_FOUND
    with pytest.raises(fake.BadRequestError):
        a.answer("assistant-9", q)


def test_the_grader_scores_numbers_and_coverage() -> None:
    ref = "Refunds take 5 business days. Your bank may take 3 more days."
    assert fake.grade(ref, ref) == (5, "The response gives everything the reference does.")
    score, why = fake.grade(ref, "Refunds take 7 business days.")
    assert score == 1
    assert why.startswith("The response contradicts the reference: it gives 7")
    assert fake.grade(ref, fake.NOT_FOUND)[0] == 1
    # The first sentence alone: half the words, and the 3 is missing.
    score, why = fake.grade(ref, "Refunds take 5 business days.")
    assert score == 2
    assert why.startswith("The response leaves out part of the reference: bank")
    assert why.endswith("3.")
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    assert fake.grade(words, " ".join(words.split()[:7]))[0] == 4
    assert fake.grade(words, " ".join(words.split()[:5]))[0] == 3
    assert fake.grade(words, " ".join(words.split()[:3]))[0] == 2
    assert fake.grade(words, "omega")[0] == 1
    assert fake.judge("<reference>\nA b.\n</reference>\n<response>\nA b.\n</response>") == {
        "reasoning": "The response gives everything the reference does.",
        "score": 5,
    }
    with pytest.raises(fake.BadRequestError):
        fake.judge("<response>\nx\n</response>")


def test_the_namer_names_the_failure_and_its_topic() -> None:
    def prompt(cases: list[str], terms: str) -> str:
        shown = "\n".join(f"<case>\n{c}\n</case>" for c in cases)
        return (
            f"A group.\n\n{shown}\n\nWords frequent in this group and rare in the others: {terms}."
        )

    wrong = "judge: The response contradicts the reference: it gives 7"
    short = "judge: The response leaves out part of the reference: bank"
    assert fake.name(prompt([wrong, wrong, short], "gives, contradicts, delivery")) == {
        "name": "wrong delivery figures",
        "description": "Answers give numbers that differ from the reference.",
    }
    assert fake.name(prompt([short], "leaves, part"))["name"] == "cut-short answers"
    lost = "judge: The response gives no answer, and the reference has one."
    assert fake.name(prompt([lost], "none"))["name"] == "no answer on questions"
    assert fake.name(prompt(["something else"], "x"))["name"] == "other failures"
    with pytest.raises(fake.BadRequestError):
        fake.name("no cases here")


def test_embeddings_point_texts_with_shared_words_the_same_way() -> None:
    def cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        norms = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
        return dot / norms

    a = fake.embed("standard delivery takes days")
    assert len(a) == fake.DIMS
    assert cosine(a, fake.embed("The standard delivery takes 3 days")) > 0.85
    assert abs(cosine(a, fake.embed("reset your password by email"))) < 0.5
    reply = fake.embeddings({"model": "embed-1", "input": "one"})
    assert [d["index"] for d in reply["data"]] == [0]
    for bad in ({"input": ["x"]}, {"model": "m", "input": []}, {"model": "m", "input": [3]}):
        with pytest.raises(fake.BadRequestError):
            fake.embeddings(bad)


@pytest.fixture
def served() -> Iterator[int]:
    server = fake.make_server("127.0.0.1", 0, fake.Service())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _request(port: int, method: str, path: str, body: bytes | None = None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def test_the_server_speaks_both_apis_and_refuses_what_it_cannot_answer(served: int) -> None:
    status, raw = _request(served, "GET", "/healthz")
    assert (status, raw) == (200, b"ok")
    body = {
        "model": "assistant-2",
        "messages": [
            {"role": "system", "content": "Answer from the help centre."},
            {"role": "user", "content": "When is delivery free?"},
        ],
    }
    status, raw = _request(served, "POST", "/v1/chat/completions", json.dumps(body).encode())
    assert status == 200
    reply = json.loads(raw)
    assert reply["choices"][0]["message"]["content"] == "Delivery is free on orders over $75."
    assert reply["usage"]["completion_tokens"] > 0
    status, raw = _request(
        served, "POST", "/v1/embeddings", json.dumps({"model": "e", "input": ["a b"]}).encode()
    )
    assert status == 200
    assert len(json.loads(raw)["data"][0]["embedding"]) == fake.DIMS

    refused = [
        ("/v1/chat/completions", {"model": "x", "messages": []}, 400),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, 400),
        (
            "/v1/chat/completions",
            {"model": "x", "messages": [{"role": "user", "content": [1]}]},
            400,
        ),
        (
            "/v1/chat/completions",
            {
                "model": "assistant-1",
                "messages": [{"role": "user", "content": "q"}],
                "response_format": {"type": "json_schema"},
            },
            400,
        ),
        ("/v1/embeddings", {"model": "e"}, 400),
        ("/v1/other", {"model": "e"}, 404),
    ]
    for path, value, expected in refused:
        status, raw = _request(served, "POST", path, json.dumps(value).encode())
        assert status == expected, (path, value, raw)
        assert json.loads(raw)["error"]["message"]
    status, _ = _request(served, "POST", "/v1/embeddings", b"{not json")
    assert status == 400
    status, _ = _request(served, "GET", "/nowhere")
    assert status == 404
    status, raw = _request(served, "GET", "/stats")
    stats = json.loads(raw)
    assert stats["/v1/chat/completions assistant-2"] == 1
    assert stats["/v1/embeddings e"] == 2

    conn = http.client.HTTPConnection("127.0.0.1", served, timeout=10)
    try:
        conn.putrequest("POST", "/v1/embeddings")
        conn.putheader("Content-Length", str(fake.MAX_BODY + 1))
        conn.endheaders()
        response = conn.getresponse()
        assert response.status == 400
        assert response.getheader("Connection") == "close"
    finally:
        conn.close()


def test_main_writes_the_port_file_and_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def once(self: Any, poll_interval: float = 0.5) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(fake.ThreadingHTTPServer, "serve_forever", once)
    port_file = tmp_path / "port"
    assert fake.main(["--port", "0", "--port-file", str(port_file)]) == 0
    assert int(port_file.read_text()) > 0


# ---------------------------------------------------------------- the annotators


def test_the_careful_grade() -> None:
    ref = "Refunds take 5 business days. Your bank may take 3 more days."
    assert annotators.true_grade(ref, ref) == 5
    assert annotators.true_grade(ref, "Refunds take 7 business days.") == 1
    assert annotators.true_grade(ref, fake.NOT_FOUND) == 1
    # The missing sentence holds a number.
    assert annotators.true_grade(ref, "Refunds take 5 business days.") == 2
    two = "Open Orders and choose Track. The tracking number arrives by email."
    assert annotators.true_grade(two, "Open Orders and choose Track.") == 3
    three = "Go left. Then go right. Then stop at the door."
    assert annotators.true_grade(three, "Go left.") == 2


def test_each_annotator_has_a_fixed_habit() -> None:
    ids = [f"case-{i}" for i in range(400)]
    assert all(annotators.ana(g, i) == g for g in range(1, 6) for i in ids)
    raised = sum(annotators.ben(3, i) == 4 for i in ids)
    assert 80 <= raised <= 160  # 30% of 400
    assert all(annotators.ben(g, i) == g for g in (1, 5) for i in ids)
    lowered = sum(annotators.cleo(5, i) == 4 for i in ids)
    assert 35 <= lowered <= 85  # 15% of 400
    assert all(annotators.cleo(g, i) == g for g in (1, 2) for i in ids)
    assert [annotators.ben(3, i) for i in ids] == [annotators.ben(3, i) for i in ids]
    item = {"expected": {"answer": "x"}, "output": "y"}
    assert annotators.label_for("ana", "c", item) == annotators.true_grade('{"answer": "x"}', "y")


def test_api_errors_stop_the_annotators(demo: Demo, capsys: pytest.CaptureFixture[str]) -> None:
    api = Api(demo.url)
    try:
        args = ["--url", api.url, "--token", TOKEN, "--queue", str(DS / "queue.toml")]
        assert annotators.main([*args, "--run", "label:nothing"]) == 1
        assert "no run labelled 'nothing'" in capsys.readouterr().err
        assert annotators.main([*args, "--run", "0" * 32]) == 1
        assert "HTTP 404" in capsys.readouterr().err

        bad = [
            "--url",
            api.url,
            "--token",
            "wrong-token-0123456789",
            "--queue",
            str(DS / "queue.toml"),
        ]
        assert annotators.main([*bad, "--run", "0" * 32]) == 1
        assert "HTTP 401" in capsys.readouterr().err

        client = annotators.Api(api.url, TOKEN)
        errors: list[str] = []
        annotators.annotate(client, "no-such-queue", "ana", Counter(), errors)
        assert len(errors) == 1
        assert errors[0].startswith("ana: POST /v1/annotation-queues/no-such-queue/claim: HTTP 404")
        with pytest.raises(annotators.ApiError):
            annotators.adjudicate(client, "no-such-queue")
    finally:
        api.close()
