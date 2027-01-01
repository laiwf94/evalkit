"""Fake models for the console demo: two builds of a support assistant that
answer from the help centre in their system prompt.

One server with no dependencies beyond the standard library, standing in for
the models ``examples/console/demo.sh`` calls, so the demo runs without keys
or network:

    python examples/console/server.py --port 8772

``POST /v1/chat/completions`` speaks the OpenAI chat completions API, so an
``openai_compat`` provider in ``EVALKIT_PROVIDERS_FILE`` reaches it. The help
centre is the system prompt's lines of the form ``- topic: answer``.

* ``helper-1``, the model in production, replies with the answer of the entry
  whose topic the question contains, word for word.
* ``helper-2``, the cheaper model under review, matches on the topic's last
  word only and takes the first entry that ends with it, so it answers
  "remove a team member" with the entry for adding one.

Both reply "I could not find that in the help centre." when no entry matches,
which is what the production prompt does for every billing question: its help
centre has no billing section.

Every reply is a pure function of the request, so reruns are identical, and
usage is reported as a quarter of the characters in and out. ``GET /healthz``
answers ``ok``; ``GET /stats`` counts requests per model.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MAX_BODY = 1024 * 1024
MODELS = ("helper-1", "helper-2")
NOT_FOUND = "I could not find that in the help centre."
WORD = re.compile(r"[a-z0-9'-]+")
ENTRY = re.compile(r"^- ([^:\n]+): (.+)$", re.M)


class BadRequestError(Exception):
    pass


def help_centre(system: str) -> list[tuple[str, str]]:
    """The ``- topic: answer`` entries of a system prompt, in order."""
    return [(m[1].strip().lower(), m[2].strip()) for m in ENTRY.finditer(system)]


def answer(model: str, system: str, question: str) -> str:
    asked = question.lower()
    words = set(WORD.findall(asked))
    for topic, text in help_centre(system):
        if model == "helper-1" and topic in asked:
            return text
        if model == "helper-2" and topic.split()[-1] in words:
            return text
    return NOT_FOUND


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
    model, system, question = _message(body)
    if model not in MODELS:
        raise BadRequestError(f"unknown model {model}")
    if body.get("response_format") is not None:
        raise BadRequestError("this fake only answers support questions")
    content = answer(model, system, question)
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
            "prompt_tokens": max(1, (len(system) + len(question)) // 4),
            "completion_tokens": max(1, len(content) // 4),
        },
    }


class Service:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.lock = threading.Lock()

    def handle(self, path: str, raw: bytes) -> tuple[int, bytes]:
        if path != "/v1/chat/completions":
            return HTTPStatus.NOT_FOUND, _error("not found")
        try:
            body = json.loads(raw)
        except ValueError:
            return HTTPStatus.BAD_REQUEST, _error("the body is not JSON")
        try:
            reply = chat(body)
        except BadRequestError as exc:
            return HTTPStatus.BAD_REQUEST, _error(str(exc))
        with self.lock:
            self.counts[reply["model"]] += 1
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772, help="0 picks a free port")
    parser.add_argument("--port-file", help="write the port here once listening")
    args = parser.parse_args(argv)
    server = make_server(args.host, args.port, Service())
    port = server.server_address[1]
    if args.port_file:
        tmp = Path(args.port_file + ".tmp")
        tmp.write_text(str(port))
        tmp.replace(args.port_file)
    print(f"console fakes listening on http://{args.host}:{port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
