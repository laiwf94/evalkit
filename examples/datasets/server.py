"""Fake models for the datasets demo: a case writer, two builds of a support
assistant, a grader, a cluster namer and an embedding model.

One server with no dependencies beyond the standard library, standing in for
every model ``examples/datasets/demo.sh`` calls, so the demo runs without keys
or network:

    python examples/datasets/server.py --port 8767

``POST /v1/chat/completions`` speaks the OpenAI chat completions API, so an
``openai_compat`` provider in ``EVALKIT_PROVIDERS_FILE`` reaches it. What it
does depends on the system prompt, then on the model:

* evalkit's case generation prompt (``evalkit.generate``): the writer reads the
  help-centre document in ``<document>``, a list of "## question" headings each
  followed by its answer, and writes one case per entry, up to the number
  asked: the question as the input, the answer as the expected answer, and the
  allowed tags whose name is part of the document's file name;
* evalkit's rubric judge prompt (``evalkit.scorers.judge``): the grader
  compares the response with the reference. A response that says it found no
  answer, or that gives a number the reference does not, scores 1. Otherwise
  the score follows the share of the reference's words the response repeats
  (5 from 90%, 4 from 70%, 3 from 50%, 2 from 30%), and at most 2 when a
  number of the reference is missing;
* evalkit's cluster naming prompt (``evalkit.clusters``): the namer names the
  cluster after the failure most of its typical cases show (a wrong number, a
  missing part, no answer) and its first distinctive word that is not part of
  the grader's reasoning;
* anything else is the support assistant, chosen by model. ``assistant-1``,
  the build in production, answers from ``docs/`` with the first sentence of
  the entry whose question shares the most words with the one asked.
  ``assistant-2``, the build under review, answers with the whole entry, but
  its knowledge base was built from ``docs-stale/`` for the two shipping
  documents: old prices and delivery times, and no parcel lockers. Both say
  they cannot find an answer when no entry shares 60% of the question's words.

``POST /v1/embeddings`` speaks the OpenAI embeddings API: each word that is
not a stopword is hashed into one of 256 signed dimensions, so texts that
share words point the same way.

Every reply is a pure function of the request, so reruns are identical, and
usage is reported as a quarter of the characters in and out.

``GET /healthz`` answers ``ok``; ``GET /stats`` counts requests per route and
model.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import threading
from collections import Counter
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
MAX_BODY = 4 * 1024 * 1024
DIMS = 256
NOT_FOUND = "I could not find an answer to that in the help centre."
# The share of the question's words an entry's question must have to be used.
MATCH = 0.6

# The first words of evalkit's system prompts (evalkit.generate,
# evalkit.scorers.judge and evalkit.clusters); the test of this server checks
# they still match.
GENERATE = "You write test cases for evaluating an AI system."
GRADE = "You grade responses produced by an AI system."
NAME = "You name groups of failing test cases from an evaluation of an AI system."

STOPWORDS = frozenset(
    [
        "a",
        "after",
        "all",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "get",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "my",
        "me",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "this",
        "to",
        "up",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
        "yes",
        "no",
        "not",
        "our",
        "us",
    ]
)
WORD = re.compile(r"[a-z0-9]+")
NUMBER = re.compile(r"^\d+$")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
ENTRY = re.compile(r"^## (.+?)\n(.+?)(?=\n+## |\s*\Z)", re.DOTALL | re.MULTILINE)
TAGGED = re.compile(r"<(task|reference|response|case)>\n?(.*?)\n?</\1>", re.DOTALL)
DOCUMENT = re.compile(r'<document id="([^"]*)">\n(.*?)\n</document>', re.DOTALL)
ASKED = re.compile(r"Write (\d+) test cases")
ALLOWED = re.compile(r"apply to it, and no others:\s*\n(.+?)\.\s*$", re.MULTILINE)
TERMS = re.compile(r"Words frequent in this group and rare in the others: (.*)\.\s*$")


class BadRequestError(Exception):
    """A request this server cannot answer; the client gets 400."""


def words(text: str) -> list[str]:
    """Content words, lower case, with a plural ``s`` taken off."""
    out = []
    for found in WORD.findall(text.lower()):
        if found in STOPWORDS:
            continue
        plural = len(found) > 3 and found.endswith("s") and not found.endswith("ss")
        out.append(found[:-1] if plural else found)
    return out


def numbers(text: str) -> set[str]:
    return {w for w in words(text) if NUMBER.match(w)}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text.strip()) if s.strip()]


def entries(text: str) -> list[tuple[str, str]]:
    """A help-centre document's (question, answer) pairs, in order."""
    return [(q.strip(), " ".join(a.split())) for q, a in ENTRY.findall(text)]


# ---------------------------------------------------------------- the writer


def write_cases(system: str, prompt: str) -> dict[str, Any]:
    found = DOCUMENT.search(prompt)
    asked = ASKED.search(prompt)
    if found is None or asked is None:
        raise BadRequestError("a generation prompt needs a <document> and a count")
    doc_id, text = html.unescape(found.group(1)), found.group(2)
    allowed = ALLOWED.search(system)
    tags = [t.strip() for t in allowed.group(1).split(",")] if allowed else []
    parts = set(re.split(r"[-./]", doc_id))
    chosen = [t for t in tags if t in parts]
    cases = [
        {"input": q, "expected": a, "tags": chosen} for q, a in entries(text)[: int(asked.group(1))]
    ]
    return {"cases": cases}


# ---------------------------------------------------------------- the assistants


@dataclass(frozen=True)
class Build:
    sources: tuple[str, ...]  # directories, later ones replacing files of earlier ones
    first_sentence: bool


BUILDS = {
    "assistant-1": Build(("docs",), first_sentence=True),
    "assistant-2": Build(("docs", "docs-stale"), first_sentence=False),
}


def knowledge_base(build: Build) -> list[tuple[str, str]]:
    files: dict[str, Path] = {}
    for directory in build.sources:
        for path in sorted((HERE / directory).glob("*.md")):
            files[path.name] = path
    out: list[tuple[str, str]] = []
    for name in sorted(files):
        out.extend(entries(files[name].read_text(encoding="utf-8")))
    return out


class Assistants:
    def __init__(self) -> None:
        self.kb = {model: knowledge_base(build) for model, build in BUILDS.items()}

    def answer(self, model: str, question: str) -> str:
        if model not in BUILDS:
            raise BadRequestError(f"no assistant called {model!r}")
        asked = set(words(question))
        if not asked:
            return NOT_FOUND
        best, best_share = None, 0.0
        for entry_question, answer in self.kb[model]:
            share = len(asked & set(words(entry_question))) / len(asked)
            if share > best_share:
                best, best_share = answer, share
        if best is None or best_share < MATCH:
            return NOT_FOUND
        return sentences(best)[0] if BUILDS[model].first_sentence else best


# ---------------------------------------------------------------- the grader


def grade(reference: str, response: str) -> tuple[int, str]:
    """A 1-5 score and its reasoning."""
    if response.strip() == NOT_FOUND:
        return 1, "The response gives no answer, and the reference has one."
    wrong = numbers(response) - numbers(reference)
    if wrong:
        return 1, (
            f"The response contradicts the reference: it gives {', '.join(sorted(wrong))} "
            f"where the reference gives {', '.join(sorted(numbers(reference))) or 'none'}."
        )
    ref = [w for w in dict.fromkeys(words(reference)) if not NUMBER.match(w)]
    have = set(words(response))
    share = sum(w in have for w in ref) / len(ref) if ref else 1.0
    score = next(
        s for s, floor in ((5, 0.9), (4, 0.7), (3, 0.5), (2, 0.3), (1, 0.0)) if share >= floor
    )
    missing_numbers = numbers(reference) - numbers(response)
    if missing_numbers:
        score = min(score, 2)
    if score == 5:
        return 5, "The response gives everything the reference does."
    left_out = [w for w in ref if w not in have][:6] + sorted(missing_numbers)
    return score, f"The response leaves out part of the reference: {', '.join(left_out)}."


def judge(prompt: str) -> dict[str, Any]:
    parts = {m.group(1): m.group(2) for m in TAGGED.finditer(prompt)}
    if "reference" not in parts or "response" not in parts:
        raise BadRequestError("this grader needs a <reference> and a <response>")
    score, reasoning = grade(parts["reference"], parts["response"])
    return {"reasoning": reasoning, "score": score}


# ---------------------------------------------------------------- the namer

FAILURES = (
    ("contradicts", "wrong {term}figures", "Answers give numbers that differ from the reference."),
    ("leaves out", "cut-short {term}answers", "Answers stop before the part that matters."),
    ("no answer", "no answer on {term}questions", "The assistant finds nothing to answer with."),
)
# Words of the grader's reasoning and the case layout: they say how a case
# failed, which the name already says, not what it is about.
GENERIC = frozenset(
    [
        "answer",
        "contradicts",
        "gives",
        "judge",
        "leaves",
        "left",
        "part",
        "question",
        "reference",
        "response",
    ]
)


def name(prompt: str) -> dict[str, Any]:
    cases = [m.group(2) for m in TAGGED.finditer(prompt) if m.group(1) == "case"]
    if not cases:
        raise BadRequestError("a naming prompt lists cases")
    found = TERMS.search(prompt)
    listed = [t.strip() for t in found.group(1).split(",")] if found else []
    terms = [t for t in listed if t and t != "none" and t not in GENERIC]
    counts = Counter(kind for kind, _, _ in FAILURES for case in cases if kind in case)
    if not counts:
        return {"name": "other failures", "description": "Cases that fail in different ways."}
    kind = max(FAILURES, key=lambda f: counts[f[0]])
    term = f"{terms[0]} " if terms else ""
    return {"name": kind[1].format(term=term), "description": kind[2]}


# ---------------------------------------------------------------- embeddings


def embed(text: str) -> list[float]:
    vector = [0.0] * DIMS
    for word in words(text):
        digest = hashlib.sha256(word.encode()).digest()
        vector[int.from_bytes(digest[:4], "big") % DIMS] += 1.0 if digest[4] % 2 else -1.0
    return vector


def embeddings(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict) or not isinstance(body.get("model"), str):
        raise BadRequestError("the body must be an object with a model")
    texts = body.get("input")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise BadRequestError("input must be a string or a non-empty list of strings")
    return {
        "object": "list",
        "model": body["model"],
        "data": [
            {"object": "embedding", "index": i, "embedding": embed(t)} for i, t in enumerate(texts)
        ],
        "usage": {"prompt_tokens": max(1, sum(len(t) for t in texts) // 4)},
    }


# ---------------------------------------------------------------- HTTP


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


def chat(body: Any, assistants: Assistants) -> dict[str, Any]:
    model, system, prompt = _message(body)
    structured = body.get("response_format") is not None
    if system.startswith(GENERATE):
        content = json.dumps(write_cases(system, prompt))
    elif system.startswith(GRADE):
        content = json.dumps(judge(prompt))
    elif system.startswith(NAME):
        content = json.dumps(name(prompt))
    elif structured:
        raise BadRequestError("this fake writes cases, grades answers and names clusters only")
    else:
        content = assistants.answer(model, prompt)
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
    def __init__(self) -> None:
        self.assistants = Assistants()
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
        try:
            if path == "/v1/chat/completions":
                answer = chat(body, self.assistants)
            elif path == "/v1/embeddings":
                answer = embeddings(body)
            else:
                return HTTPStatus.NOT_FOUND, _error("not found")
        except BadRequestError as exc:
            return HTTPStatus.BAD_REQUEST, _error(str(exc))
        return HTTPStatus.OK, json.dumps(answer).encode()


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767, help="0 picks a free port")
    parser.add_argument("--port-file", help="write the port here once listening")
    args = parser.parse_args(argv)
    server = make_server(args.host, args.port, Service())
    port = server.server_address[1]
    if args.port_file:
        tmp = Path(args.port_file + ".tmp")
        tmp.write_text(str(port))
        tmp.replace(args.port_file)
    print(f"dataset fakes listening on http://{args.host}:{port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
