"""Fake models for the decision-statistics demo: arithmetic assistants of known
skill and a pairwise judge.

One server with no dependencies beyond the standard library, standing in for
every model ``examples/decisions/demo.sh`` calls, so the demo runs without keys
or network:

    python examples/decisions/server.py --port 8768

``POST /v1/chat/completions`` speaks the OpenAI chat completions API, so an
``openai_compat`` provider in ``EVALKIT_PROVIDERS_FILE`` reaches it.

* An assistant is asked "What is A + B?" and answers "A + B = C". Whether C is
  right is a pure function of the question and the model, built so that runs
  are paired the way real ones are: every question has a difficulty (a uniform
  draw from its text) shared by every model, and a model gets the question
  right when the difficulty is below its skill. For a share ``SLIP`` of
  questions, different for each model, the model draws its own difficulty
  instead. Each model's accuracy over many questions is therefore its skill,
  two models agree on most questions, and the differences between two runs
  have a known spread. A wrong answer is off by 1, 10 or 100.
  The tournament's candidates also write out some of the column additions
  first ("units: 7 + 9 = 16; tens: ..."), the better ones more often
  (``WORKING``).
* evalkit's pairwise judge prompt (``evalkit.scorers.judge``): the judge works
  out the sum in the task and prefers the response whose last number is it.
  Between two right responses it prefers the one that shows more column
  additions; two wrong ones, or two right ones with as much working, tie. It
  never looks at the order of the responses.

The models are in ``SKILLS``: the build in production, the build under review
(5 points worse), a broken build, and six candidates for the tournament whose
true order is ``TRUE_ORDER``.

Usage is reported as a quarter of the characters in and out, and
``--latency-ms`` makes every answer take that long, as a real model's does.
``GET /healthz`` answers ``ok``; ``GET /stats`` counts requests per route and
model.

``python examples/decisions/server.py --write-cases PREFIX N FILE`` writes N
cases with seeded sums, one per line, which is how ``pilot.jsonl`` (``p``, 60)
and ``sums.jsonl`` (``s``, 600) were made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MAX_BODY = 1024 * 1024
# The share of questions on which a model draws its own difficulty.
SLIP = 0.1
SKILLS = {
    # The build in production, and the build under review: 5 points worse.
    "assistant-1": 0.86,
    "assistant-2": 0.81,
    # A build that broke: right on fewer than half the questions.
    "assistant-3": 0.45,
    # The tournament's six candidates, named so the order is not given away.
    "cedar": 0.92,
    "alder": 0.86,
    "maple": 0.80,
    "rowan": 0.74,
    "birch": 0.68,
    "hazel": 0.62,
}
# How often each of the three column additions is written out before the
# answer. The assistants never show their working; the candidates do, the
# better ones more often.
WORKING = {
    "cedar": 0.9,
    "alder": 0.75,
    "maple": 0.6,
    "rowan": 0.45,
    "birch": 0.3,
    "hazel": 0.15,
}
TRUE_ORDER = ("cedar", "alder", "maple", "rowan", "birch", "hazel")
JUDGE = "judge-1"

# The first words of evalkit's pairwise judge prompt (evalkit.scorers.judge);
# the test of this server checks they still match.
COMPARE = "You compare two responses to the same task."

QUESTION = re.compile(r"What is (\d+) \+ (\d+)\?")
NUMBER = re.compile(r"-?\d+")
TAG = r"<{0}>\n(.*?)\n</{0}>"


class BadRequestError(Exception):
    pass


def unit(*parts: object) -> float:
    """A uniform number in [0, 1) from ``parts``: the same input, the same number."""
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def difficulty(model: str, question: str) -> float:
    """How hard ``question`` is for ``model``: shared by every model, except on
    the share ``SLIP`` of questions where the model draws its own."""
    if unit(model, question, "slip") < SLIP:
        return unit(model, question, "own")
    return unit(question)


def columns(a: int, b: int) -> list[str]:
    """The column additions of ``a + b``, units first, as a pupil writes them."""
    steps = []
    carry = 0
    for place in ("units", "tens", "hundreds"):
        x, y = a % 10, b % 10
        a, b = a // 10, b // 10
        digit_sum = x + y + carry
        plus = f" + {carry}" if carry else ""
        steps.append(f"{place}: {x} + {y}{plus} = {digit_sum}")
        carry = digit_sum // 10
    return steps


def answer(model: str, question: str) -> str:
    found = QUESTION.search(question)
    if found is None:
        return "I only add numbers: ask me 'What is A + B?'"
    a, b = int(found[1]), int(found[2])
    total = a + b
    if difficulty(model, question) >= SKILLS[model]:
        offset = (1, 10, 100)[int(unit(model, question, "offset") * 3)]
        total += offset if unit(model, question, "sign") < 0.5 else -offset
    shown = [
        step
        for i, step in enumerate(columns(a, b))
        if unit(model, question, "working", i) < WORKING.get(model, 0.0)
    ]
    return "".join(f"{step}; " for step in shown) + f"{a} + {b} = {total}"


def _last_number(text: str) -> int | None:
    found = NUMBER.findall(text)
    return int(found[-1]) if found else None


def compare(prompt: str) -> dict[str, Any]:
    """The pairwise verdict: the response with the right sum wins, and between
    two right ones, the one that shows more of the working."""
    parts = {}
    for name in ("task", "response_a", "response_b"):
        found = re.search(TAG.format(name), prompt, re.S)
        if found is None:
            raise BadRequestError(f"the comparison has no <{name}>")
        parts[name] = found[1]
    question = QUESTION.search(parts["task"])
    if question is None:
        raise BadRequestError("the task is not a sum")
    total = int(question[1]) + int(question[2])
    right_a = _last_number(parts["response_a"]) == total
    right_b = _last_number(parts["response_b"]) == total
    if right_a != right_b:
        winner = "A" if right_a else "B"
        return {"reasoning": f"Only response {winner} gives the sum, {total}.", "winner": winner}
    if not right_a:
        return {"reasoning": f"Both responses are wrong; the sum is {total}.", "winner": "tie"}
    shown_a = parts["response_a"].count(";")
    shown_b = parts["response_b"].count(";")
    if shown_a == shown_b:
        return {"reasoning": f"Both give {total} with the same working.", "winner": "tie"}
    winner = "A" if shown_a > shown_b else "B"
    return {
        "reasoning": f"Both give {total}; {winner} shows more of the working.",
        "winner": winner,
    }


def _message(body: Any) -> tuple[str, str, str]:
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        raise BadRequestError("the body must be an object with a model")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequestError("messages must be a non-empty list")
    system = "".join(
        m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "system"
    )
    user = [m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    if not user or not isinstance(user[-1], str):
        raise BadRequestError("the last user message must be text")
    return body["model"], system, user[-1]


def chat(body: Any) -> dict[str, Any]:
    model, system, prompt = _message(body)
    if system.startswith(COMPARE):
        if model != JUDGE:
            raise BadRequestError(f"{model} is not a judge")
        content = json.dumps(compare(prompt))
    elif body.get("response_format") is not None:
        raise BadRequestError("this fake only adds numbers and compares sums")
    elif model in SKILLS:
        content = answer(model, prompt)
    else:
        raise BadRequestError(f"unknown model {model}")
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": max(1, (len(system) + len(prompt)) // 4),
            "completion_tokens": max(1, len(content) // 4),
        },
    }


class Service:
    def __init__(self, latency_ms: float = 0.0) -> None:
        self.latency_ms = latency_ms
        self.counts: Counter[str] = Counter()
        self.lock = threading.Lock()

    def handle(self, path: str, raw: bytes) -> tuple[int, bytes]:
        try:
            body = json.loads(raw)
        except ValueError:
            return HTTPStatus.BAD_REQUEST, _error("the body is not JSON")
        model = body.get("model") if isinstance(body, dict) else None
        with self.lock:
            self.counts[f"{path} {model}"] += 1
        if path != "/v1/chat/completions":
            return HTTPStatus.NOT_FOUND, _error("not found")
        try:
            reply = chat(body)
        except BadRequestError as exc:
            return HTTPStatus.BAD_REQUEST, _error(str(exc))
        if self.latency_ms:
            # A real model takes time to answer, which is what an early stop saves.
            time.sleep(self.latency_ms / 1000)
        return HTTPStatus.OK, json.dumps(reply).encode()


def _error(message: str) -> bytes:
    return json.dumps({"error": {"message": message, "type": "invalid_request_error"}}).encode()


def make_server(host: str, port: int, service: Service) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send(HTTPStatus.OK, b"ok", "text/plain")
            elif self.path == "/stats":
                with service.lock:
                    stats = dict(service.counts)
                self._send(HTTPStatus.OK, json.dumps(stats).encode())
            else:
                self._send(HTTPStatus.NOT_FOUND, _error("not found"))

        def do_POST(self) -> None:
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or int(length) > MAX_BODY:
                # The body is not read, so close rather than parse it as a request.
                self.close_connection = True
                self._send(HTTPStatus.BAD_REQUEST, _error("bad Content-Length"), close=True)
                return
            status, payload = service.handle(self.path, self.rfile.read(int(length)))
            self._send(status, payload)

        def _send(
            self, status: int, payload: bytes, kind: str = "application/json", close: bool = False
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def cases(prefix: str, count: int) -> list[dict[str, Any]]:
    """``count`` cases with seeded three-digit sums, ids ``{prefix}001`` up."""
    out = []
    for i in range(1, count + 1):
        case_id = f"{prefix}{i:03d}"
        a = 100 + int(unit("a", case_id) * 900)
        b = 100 + int(unit("b", case_id) * 900)
        out.append(
            {"id": case_id, "input": {"question": f"What is {a} + {b}?"}, "expected": str(a + b)}
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768, help="0 picks a free port")
    parser.add_argument("--port-file", help="write the port here once listening")
    parser.add_argument(
        "--latency-ms", type=float, default=0.0, help="wait this long before each answer"
    )
    parser.add_argument(
        "--write-cases",
        nargs=3,
        metavar=("PREFIX", "N", "FILE"),
        help="write N cases with ids PREFIX001 up to FILE and exit",
    )
    args = parser.parse_args(argv)
    if args.write_cases:
        prefix, count, file = args.write_cases
        lines = [json.dumps(c) for c in cases(prefix, int(count))]
        Path(file).write_text("\n".join(lines) + "\n")
        return 0
    server = make_server(args.host, args.port, Service(args.latency_ms))
    port = server.server_address[1]
    if args.port_file:
        tmp = Path(args.port_file + ".tmp")
        tmp.write_text(str(port))
        tmp.replace(args.port_file)
    print(f"decision fakes listening on http://{args.host}:{port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
