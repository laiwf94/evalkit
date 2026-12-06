"""The decision-statistics demo end to end: examples/decisions/server.py
(arithmetic assistants of known skill and a pairwise judge, standard library
only) behind the configs in examples/decisions, run through the CLI the way
examples/decisions/demo.sh runs them.

A 60-case pilot sizes the dataset for a 5-point regression at 80% power, the
planned run catches the regression the server plants, gate-run stops the broken
build after a fraction of its cases, and a tournament of six candidates settles
in the server's true order. Then the fakes themselves: the assistants' answers
and skills, the judge's verdicts and the server's refusals.
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import os
import threading
import time
import tomllib
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from evalkit import cli
from evalkit.datasets import parse_jsonl
from evalkit.runspec import RunConfig
from evalkit.scorers.judge import _PAIRWISE_SYSTEM
from evalkit.scorers.registry import JudgeSpec

ROOT = Path(__file__).parent.parent
DECISIONS = ROOT / "examples" / "decisions"
CANDIDATES = ("hazel", "maple", "cedar", "birch", "alder", "rowan")


def _load_server() -> ModuleType:
    spec = importlib.util.spec_from_file_location("decisions_server", DECISIONS / "server.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fake = _load_server()


def jsonl(name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (DECISIONS / name).read_text().splitlines() if line]


def right(model: str, case: dict[str, Any]) -> bool:
    text: str = fake.answer(model, case["input"]["question"])
    return text.endswith(f"= {case['expected']}")


class Demo:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.service = fake.Service()
        self.server = fake.make_server("127.0.0.1", 0, self.service)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]
        self.tmp_path = tmp_path
        # The checked-in operator file on the port picked, as demo.sh writes it.
        text = (DECISIONS / "providers.toml").read_text()
        assert ":8768" in text
        providers = tmp_path / "providers.toml"
        providers.write_text(text.replace(":8768", f":{self.port}"))
        monkeypatch.setenv("EVALKIT_PROVIDERS_FILE", str(providers))
        monkeypatch.setenv("EVALKIT_PRICES_FILE", str(DECISIONS / "prices.toml"))
        monkeypatch.setenv("EVALKIT_DATABASE_URL", f"sqlite:///{tmp_path / 'decisions.db'}")

    def evalkit(self, *args: str, expect: int = 0) -> str:
        out = io.StringIO()
        code = cli.main(list(args), out=out)
        assert code == expect, f"exit {code}\n{out.getvalue()}"
        return out.getvalue()

    def json(self, *args: str, expect: int = 0) -> Any:
        return json.loads(self.evalkit(*args, "--json", expect=expect))

    def import_planned(self, cases: int) -> None:
        lines = (DECISIONS / "sums.jsonl").read_text().splitlines()[:cases]
        planned = self.tmp_path / "planned.jsonl"
        planned.write_text("\n".join(lines) + "\n")
        self.evalkit("dataset", "import", "sums", str(planned))

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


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


# ---------------------------------------------------------------- end to end


def test_the_pilot_plans_a_size_that_catches_the_planted_regression(demo: Demo) -> None:
    demo.evalkit("dataset", "import", "sums", str(DECISIONS / "pilot.jsonl"))
    demo.evalkit("run", "examples/decisions/production.toml", "--label", "pilot-production")
    demo.evalkit("run", "examples/decisions/review.toml", "--label", "pilot-review")

    report = demo.json("plan", "label:pilot-production", "label:pilot-review", "--effect", "0.05")
    (plan,) = report["plans"]
    pilot = jsonl("pilot.jsonl")
    base = [right("assistant-1", c) for c in pilot]
    cand = [right("assistant-2", c) for c in pilot]
    # The pilot happens to show no difference: both builds get 51 of 60 right,
    # disagreeing on 8 questions, 4 each way.
    assert sum(base) == sum(cand) == 51
    assert sum(b != c for b, c in zip(base, cand, strict=True)) == 8
    assert plan["pilot"]["mean_difference"] == 0.0
    assert plan["pilot"]["sd_difference"] == pytest.approx((8 / 59) ** 0.5)
    # Done when: the cases needed for 80% power, confirmed by Monte Carlo
    # within 3 points.
    assert plan["cases"] == 471
    assert abs(plan["simulated_power"] - 0.8) <= 0.03
    assert abs(plan["simulated_cases"] - plan["cases"]) / plan["cases"] < 0.05
    assert plan["mde_pilot"] == pytest.approx(0.158, abs=0.001)

    demo.import_planned(plan["cases"])
    demo.evalkit("run", "examples/decisions/production.toml")
    demo.evalkit("run", "examples/decisions/review.toml")
    planned = jsonl("sums.jsonl")[: plan["cases"]]
    drop = sum(right("assistant-1", c) - right("assistant-2", c) for c in planned)
    assert drop == 24  # 5.1 points of 471
    gate = demo.json("gate", "label:production", "label:review", expect=1)
    assert gate["regressions"] == ["correct"]
    (metric,) = gate["comparisons"]
    assert metric["n_pairs"] == 471
    assert metric["difference"] == pytest.approx(-24 / 471)
    assert metric["p_adjusted"] < 0.05


def test_gate_run_stops_the_broken_build_early(demo: Demo) -> None:
    demo.import_planned(471)
    demo.evalkit("run", "examples/decisions/production.toml")
    # Answers take time, as the demo's do, so stopping saves cases.
    demo.service.latency_ms = 100
    report = demo.json("gate-run", "label:production", "examples/decisions/broken.toml", expect=1)
    assert report["status"] == "stopped_early"
    assert report["stop_reason"] == "decided"
    assert report["decision"] == "fail"
    assert report["metrics"][0]["verdict"] == "worse"
    assert report["decided_at"] == 40
    assert report["cases_total"] == 471
    # Most of the cases are never run; how many are in flight at the stop
    # depends on the machine, so the bound is loose.
    assert report["skipped"] > 100
    assert report["executed"] + report["skipped"] == 471
    assert report["saved_cost_usd"] > report["cost_usd"]
    shown = demo.json("show", report["candidate"])
    assert shown["status"] == "stopped_early"
    assert shown["sequential"]["decided_at"] == 40


def test_the_tournament_settles_in_the_true_order(demo: Demo) -> None:
    demo.import_planned(471)
    matrix = demo.json("run", "examples/decisions/candidates.toml")
    assert [v["label"] for v in matrix["variants"]] == [f"candidates[{n}]" for n in CANDIDATES]
    planned = jsonl("sums.jsonl")[:471]
    accuracy = {n: sum(right(n, c) for c in planned) / 471 for n in CANDIDATES}
    for variant in matrix["variants"]:
        assert variant["quality"] == pytest.approx(accuracy[variant["name"]])

    runs = [f"label:candidates[{n}]" for n in CANDIDATES]
    args = ["tournament", *runs, "--judge", "examples/decisions/judge.toml"]
    report = demo.json(*args, "--budget", "2000", "--seed", "1", "--label", "six")
    order = [report["candidates"][s["candidate"]]["label"] for s in report["standings"]]
    assert order == [f"candidates[{n}]" for n in fake.TRUE_ORDER]
    assert report["stop_reason"] == "settled"
    assert report["comparisons"] == 544
    assert report["void"] == 0
    assert all(g["z"] >= report["separation_z"] for g in report["gaps"])
    assert report["cost_usd"] > 0

    # The same seed again: every verdict is served from the cache, at no cost.
    before = json.loads(_get(demo.port, "/stats"))
    again = demo.json(*args, "--budget", "2000", "--seed", "1", "--label", "six-again")
    assert json.loads(_get(demo.port, "/stats")) == before
    assert again["comparisons"] == 544
    assert again["cost_usd"] == 0
    assert [s["candidate"] for s in again["standings"]] == [
        s["candidate"] for s in report["standings"]
    ]
    shown = demo.json("tournament", "--show", report["id"])
    assert shown["standings"] == report["standings"]


# ---------------------------------------------------------------- the configs


@pytest.mark.parametrize("name", ["production", "review", "broken", "candidates"])
def test_the_run_configs_parse_and_differ_only_where_they_say(name: str) -> None:
    raw = tomllib.loads((DECISIONS / f"{name}.toml").read_text())
    config = RunConfig.model_validate(raw)
    assert config.dataset.name == "sums"
    assert config.target.provider == "dec-fake"  # type: ignore[union-attr]
    if name == "candidates":
        assert config.matrix is not None
        assert [m.model for m in config.matrix.model] == list(CANDIDATES)  # type: ignore[union-attr]
    else:
        # A sequential gate needs the cases in random order.
        assert config.options.order == "random"
    production = (DECISIONS / "production.toml").read_text().split("\nlabel = ", 1)[1]
    if name in ("review", "broken"):
        text = (DECISIONS / f"{name}.toml").read_text().split("\nlabel = ", 1)[1]
        number = {"review": 2, "broken": 3}[name]
        changed = [
            (a, b)
            for a, b in zip(production.splitlines(), text.splitlines(), strict=True)
            if a != b
        ]
        assert changed == [
            ('"production"', f'"{name}"'),
            ('model = "assistant-1"', f'model = "assistant-{number}"'),
        ]


def test_the_judge_and_the_data_files_parse() -> None:
    raw = tomllib.loads((DECISIONS / "judge.toml").read_text())
    spec = JudgeSpec.model_validate({"type": "judge", **raw["judge"]})
    assert spec.mode == "pairwise"
    assert spec.model == fake.JUDGE
    # The checked-in cases are the ones the generator writes, with right sums.
    for name, prefix, count in (("pilot.jsonl", "p", 60), ("sums.jsonl", "s", 600)):
        cases = parse_jsonl((DECISIONS / name).read_bytes())
        assert len(cases) == count
        assert jsonl(name) == fake.cases(prefix, count)
        for case in jsonl(name):
            a, b = fake.QUESTION.search(case["input"]["question"]).groups()
            assert int(case["expected"]) == int(a) + int(b)
    prices = tomllib.loads((DECISIONS / "prices.toml").read_text())["prices"]["dec-fake"]
    assert set(prices) == set(fake.SKILLS) | {fake.JUDGE}


# ---------------------------------------------------------------- the fakes


def test_the_fake_recognises_evalkits_pairwise_prompt() -> None:
    assert _PAIRWISE_SYSTEM.startswith(fake.COMPARE)


def test_each_models_accuracy_is_its_skill_and_runs_are_paired() -> None:
    cases = jsonl("sums.jsonl")
    for model, skill in fake.SKILLS.items():
        accuracy = sum(right(model, c) for c in cases) / len(cases)
        # Binomial SE at 600 cases is at most 2 points.
        assert abs(accuracy - skill) < 0.045, model
    # Production and review disagree on few questions: the difficulty is shared.
    disagree = sum(right("assistant-1", c) != right("assistant-2", c) for c in cases)
    assert disagree / len(cases) < 0.15
    # Two candidates of independent outcomes would disagree on about 2 p (1 - p).
    ordered = [sum(right(m, c) for c in cases) for m in fake.TRUE_ORDER]
    assert ordered == sorted(ordered, reverse=True)


def test_answers_end_with_the_sum_and_candidates_show_working() -> None:
    assert fake.columns(347, 589) == [
        "units: 7 + 9 = 16",
        "tens: 4 + 8 + 1 = 13",
        "hundreds: 3 + 5 + 1 = 9",
    ]
    assert fake.columns(120, 340) == ["units: 0 + 0 = 0", "tens: 2 + 4 = 6", "hundreds: 1 + 3 = 4"]
    question = "What is 347 + 589?"
    for model in fake.SKILLS:
        text = fake.answer(model, question)
        assert text.startswith((*fake.columns(347, 589), "347 + 589 = ")), text
        total = int(text.rsplit("= ", 1)[1])
        assert total - 936 in (0, 1, -1, 10, -10, 100, -100)
        assert fake.answer(model, question) == text
    assert ";" not in fake.answer("assistant-1", question)
    # The better candidates show more of the working, over many questions.
    cases = jsonl("sums.jsonl")
    shown = [
        sum(fake.answer(m, c["input"]["question"]).count(";") for c in cases)
        for m in fake.TRUE_ORDER
    ]
    assert shown == sorted(shown, reverse=True)
    assert fake.answer("cedar", "Tell me a joke").startswith("I only add numbers")


def _pair(question: str, a: str, b: str) -> str:
    task = json.dumps({"question": question})
    return (
        f"<task>\n{task}\n</task>\n\n<response_a>\n{a}\n</response_a>"
        f"\n\n<response_b>\n{b}\n</response_b>"
    )


def test_the_judge_prefers_the_right_sum_then_the_working_and_ignores_order() -> None:
    q = "What is 347 + 589?"
    working = "units: 7 + 9 = 16; tens: 4 + 8 + 1 = 13; 347 + 589 = 936"
    cases = [
        ("347 + 589 = 936", "347 + 589 = 946", "A"),
        ("347 + 589 = 935", "347 + 589 = 936", "B"),
        ("347 + 589 = 935", "347 + 589 = 1036", "tie"),
        (working, "347 + 589 = 936", "A"),
        ("units: 7 + 9 = 16; 347 + 589 = 936", working, "B"),
        ("347 + 589 = 936", "347 + 589 = 936", "tie"),
        ("units: 7 + 9 = 16; 347 + 589 = 946", "347 + 589 = 936", "B"),
        ("I cannot add.", "347 + 589 = 936", "B"),
    ]
    swap = {"A": "B", "B": "A", "tie": "tie"}
    for a, b, winner in cases:
        assert fake.compare(_pair(q, a, b))["winner"] == winner, (a, b)
        assert fake.compare(_pair(q, b, a))["winner"] == swap[winner], (b, a)
    with pytest.raises(fake.BadRequestError, match="<response_b>"):
        fake.compare("<task>\nx\n</task>\n\n<response_a>\ny\n</response_a>")
    with pytest.raises(fake.BadRequestError, match="not a sum"):
        fake.compare(_pair("Tell me a joke", "a", "b"))


def _request(port: int, method: str, path: str, body: bytes | None = None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def _get(port: int, path: str) -> str:
    status, body = _request(port, "GET", path)
    assert status == 200
    return body.decode()


@pytest.fixture
def served() -> Iterator[int]:
    server = fake.make_server("127.0.0.1", 0, fake.Service())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _chat(model: str, user: str, system: str = "You add numbers.", **extra: Any) -> bytes:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return json.dumps({"model": model, "messages": messages, **extra}).encode()


def test_the_server_speaks_chat_completions_and_refuses_what_it_cannot_answer(
    served: int,
) -> None:
    assert _get(served, "/healthz") == "ok"
    status, raw = _request(
        served, "POST", "/v1/chat/completions", _chat("assistant-1", "What is 100 + 374?")
    )
    assert status == 200
    reply = json.loads(raw)
    assert reply["choices"][0]["message"]["content"] == fake.answer(
        "assistant-1", "What is 100 + 374?"
    )
    assert reply["model"] == "assistant-1"
    assert reply["usage"]["prompt_tokens"] > 0
    pair = _pair("What is 1 + 2?", "1 + 2 = 3", "1 + 2 = 4")
    status, raw = _request(
        served, "POST", "/v1/chat/completions", _chat("judge-1", pair, _PAIRWISE_SYSTEM)
    )
    assert status == 200
    verdict = json.loads(json.loads(raw)["choices"][0]["message"]["content"])
    assert verdict["winner"] == "A"

    refused = [
        ("/v1/chat/completions", {"model": "x", "messages": []}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": [1]}]}),
        ("/v1/chat/completions", json.loads(_chat("gpt-x", "What is 1 + 2?"))),
        ("/v1/chat/completions", json.loads(_chat("cedar", pair, _PAIRWISE_SYSTEM))),
        (
            "/v1/chat/completions",
            json.loads(_chat("cedar", "What is 1 + 2?", response_format={"type": "json"})),
        ),
    ]
    for path, value in refused:
        status, raw = _request(served, "POST", path, json.dumps(value).encode())
        assert status == 400, (path, value, raw)
        assert json.loads(raw)["error"]["message"]
    status, _ = _request(served, "POST", "/v1/embeddings", b"{}")
    assert status == 404
    status, _ = _request(served, "POST", "/v1/chat/completions", b"{not json")
    assert status == 400
    status, _ = _request(served, "GET", "/nowhere")
    assert status == 404
    stats = json.loads(_get(served, "/stats"))
    assert stats["/v1/chat/completions assistant-1"] == 1
    assert stats["/v1/embeddings None"] == 1


def test_the_server_closes_a_connection_whose_body_it_will_not_read(served: int) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", served, timeout=10)
    try:
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Length", str(fake.MAX_BODY + 1))
        conn.endheaders()
        response = conn.getresponse()
        assert response.status == 400
        assert response.getheader("Connection") == "close"
    finally:
        conn.close()


def test_latency_delays_each_answer() -> None:
    service = fake.Service(latency_ms=30)
    start = time.monotonic()
    status, _ = service.handle("/v1/chat/completions", _chat("cedar", "What is 1 + 2?"))
    assert status == 200
    assert time.monotonic() - start >= 0.03


def test_main_writes_cases_and_the_port_file(tmp_path: Path) -> None:
    out = tmp_path / "cases.jsonl"
    assert fake.main(["--write-cases", "p", "60", str(out)]) == 0
    assert out.read_text() == (DECISIONS / "pilot.jsonl").read_text()

    port_file = tmp_path / "port"
    done = threading.Event()

    def serve() -> None:
        fake.main(["--port", "0", "--port-file", str(port_file), "--latency-ms", "5"])
        done.set()

    original = fake.ThreadingHTTPServer.serve_forever

    def once(self: Any, poll_interval: float = 0.5) -> None:
        raise KeyboardInterrupt

    fake.ThreadingHTTPServer.serve_forever = once
    try:
        thread = threading.Thread(target=serve)
        thread.start()
        thread.join(10)
    finally:
        fake.ThreadingHTTPServer.serve_forever = original
    assert done.is_set()
    assert int(port_file.read_text()) > 0
