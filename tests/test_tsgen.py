"""The TypeScript client generator (``evalkit.tsgen``) and the committed client."""

import json
from pathlib import Path
from typing import Any

import pytest

from evalkit import tsgen
from evalkit.tsgen import SpecError, camel, generate, prop_key, ts_type

SDK = Path(__file__).resolve().parents[1] / "sdk" / "typescript"


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    return tsgen.app_spec()


def test_committed_client_matches_the_api(spec: dict[str, Any]) -> None:
    """Change the API, then run ``uv run python -m evalkit.tsgen``: this fails until you do."""
    document = json.loads((SDK / "openapi.json").read_text(encoding="utf-8"))
    assert document == spec, "sdk/typescript/openapi.json is stale: run python -m evalkit.tsgen"
    module = (SDK / "src" / "generated.ts").read_text(encoding="utf-8")
    assert module == generate(spec), "sdk/typescript/src/generated.ts is stale"


def test_every_api_operation_is_a_method(spec: dict[str, Any]) -> None:
    module = generate(spec)
    count = 0
    for path, ops in spec["paths"].items():
        for verb, op in ops.items():
            count += 1
            name = camel(op["operationId"])
            assert f"  {name}(" in module, f"{verb.upper()} {path}"
            assert "this.http.call<" in module
            assert json.dumps(path) in module
    assert count == module.count("return this.http.call<")
    # Operation ids are the handlers' names, so methods read like the API.
    assert "  getRun(runId: string, options?: RequestOptions): Promise<JsonObject>" in module
    assert "  compare(body: CompareRequest, options?: RequestOptions)" in module
    assert "  listRuns(query?: { label?: string | null; limit?: number }" in module
    assert "  getDatasetDiff(name: string, query: { from: number; to?: number | null }" in module


def test_raw_bodies_are_declared_in_the_document(spec: dict[str, Any]) -> None:
    dataset = spec["paths"]["/v1/datasets/{name}"]["post"]["requestBody"]
    assert dataset["required"] is True
    assert list(dataset["content"]) == ["application/x-ndjson"]
    traces = spec["paths"]["/v1/traces"]["post"]["requestBody"]
    assert list(traces["content"]) == ["application/json"]
    module = generate(spec)
    assert (
        "  putDataset(name: string, body: string | Uint8Array, query?: { description?: string }"
        in module
    )
    assert 'contentType: "application/x-ndjson"' in module
    assert "  postTraces(body: { [key: string]: unknown }, options?: RequestOptions)" in module


def test_request_schemas_become_types(spec: dict[str, Any]) -> None:
    module = generate(spec)
    assert "export interface CompareRequest {\n  baseline: string;\n  candidate: string;" in module
    assert "  alpha?: number;" in module
    assert "  slices?: GateRules | null;" in module
    # A discriminated union of target specs.
    assert "  target: PromptTargetSpec | HttpTargetSpec | RetrievalTargetSpec" in module
    assert '  type: "fake";' in module
    # FastAPI's 422 schemas are never sent: the API answers 400 with its own shape.
    assert "HTTPValidationError" not in module
    assert "  skipAnnotation(queue: string, body: SkipBody, options?: RequestOptions): " in module
    assert "Promise<void>" in module


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({}, "unknown"),
        (True, "unknown"),
        (False, "never"),
        ({"$ref": "#/components/schemas/Case"}, "Case"),
        ({"const": "fake"}, '"fake"'),
        ({"enum": ["p50", "p95", 3, None]}, '"p50" | "p95" | 3 | null'),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "string | null"),
        ({"anyOf": [{"type": "string"}, {}]}, "unknown"),
        ({"oneOf": [{"type": "integer"}, {"type": "number"}]}, "number"),
        ({"type": ["string", "null"]}, "string | null"),
        ({"type": "boolean"}, "boolean"),
        ({"type": "null"}, "null"),
        ({"type": "array", "items": {"type": "string"}}, "string[]"),
        ({"type": "array"}, "unknown[]"),
        (
            {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
            "Array<string | number>",
        ),
        (
            {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}]},
            "[string, number]",
        ),
        ({"type": "object"}, "{ [key: string]: unknown }"),
        ({"type": "object", "additionalProperties": False}, "Record<string, never>"),
        (
            {"type": "object", "additionalProperties": {"type": "number"}},
            "{ [key: string]: number }",
        ),
        (
            {"type": "object", "patternProperties": {"^a": {"type": "string"}}},
            "{ [key: string]: string }",
        ),
        ({"allOf": [{"$ref": "#/components/schemas/Case"}]}, "Case"),
        (
            {"allOf": [{"$ref": "#/components/schemas/A"}, {"$ref": "#/components/schemas/B"}]},
            "A & B",
        ),
        (
            {
                "anyOf": [
                    {
                        "allOf": [
                            {"$ref": "#/components/schemas/A"},
                            {"$ref": "#/components/schemas/B"},
                        ]
                    },
                    {"type": "null"},
                ]
            },
            "(A & B) | null",
        ),
        ({"anyOf": []}, "never"),
        ({"description": "anything"}, "unknown"),
    ],
)
def test_schema_types(schema: Any, expected: str) -> None:
    assert ts_type(schema) == expected


def test_inline_objects_list_their_members() -> None:
    schema = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "The case's id."},
            "two words": {"type": "integer"},
        },
        "required": ["id"],
        "additionalProperties": False,
    }
    assert ts_type(schema) == (
        '{\n  /** The case\'s id. */\n  id: string;\n  "two words"?: number;\n}'
    )
    open_schema = {**schema, "additionalProperties": True}
    assert ts_type(open_schema).endswith("  [key: string]: unknown;\n}")


def test_unsupported_schemas_are_refused() -> None:
    with pytest.raises(SpecError, match="unsupported schema type 'file'"):
        ts_type({"type": "file"})
    with pytest.raises(SpecError, match="only local schema references"):
        ts_type({"$ref": "https://example.test/schema.json"})
    with pytest.raises(SpecError, match="not a TypeScript identifier"):
        ts_type({"$ref": "#/components/schemas/Has-Dash"})
    with pytest.raises(SpecError, match="a schema is an object or a boolean"):
        ts_type([1])  # type: ignore[arg-type]


def test_names() -> None:
    assert camel("get_run") == "getRun"
    assert camel("after_sample") == "afterSample"
    assert camel("delete") == "delete_"
    assert camel("2fa-code") == "_2faCode"
    with pytest.raises(SpecError):
        camel("__")
    assert prop_key("run_id") == "run_id"
    assert prop_key("two words") == '"two words"'
    assert prop_key("x-y") == '"x-y"'


def _doc(paths: dict[str, Any], schemas: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"info": {"version": "9"}, "paths": paths, "components": {"schemas": schemas or {}}}


def _op(op_id: str, **extra: Any) -> dict[str, Any]:
    return {"operationId": op_id, "responses": {"200": {"description": "ok"}}, **extra}


def test_a_small_document() -> None:
    doc = _doc(
        {
            "/v1/items/{item_id}": {
                "get": _op(
                    "get_item",
                    description="Read one item.\n\nWith details.",
                    parameters=[
                        {
                            "name": "item_id",
                            "in": "path",
                            "required": True,
                            "schema": {"type": "integer"},
                        },
                        {"name": "verbose", "in": "query", "schema": {"type": "boolean"}},
                        {"name": "X-Trace", "in": "header", "schema": {"type": "string"}},
                    ],
                    responses={
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Item"}
                                }
                            }
                        }
                    },
                ),
                "put": _op(
                    "put_item",
                    parameters=[
                        {
                            "name": "item_id",
                            "in": "path",
                            "required": True,
                            "schema": {"type": "integer"},
                        }
                    ],
                    requestBody={
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/Item"}}
                        }
                    },
                    responses={"204": {"description": "done"}},
                ),
                "parameters": [],
            },
            "/v1/report": {
                "get": _op(
                    "report",
                    summary="Report",
                    responses={"200": {"content": {"text/plain": {"schema": {"type": "string"}}}}},
                )
            },
            "/v1/other": {"get": _op("other", responses={"200": {"content": {}}})},
        },
        {
            "Item": {
                "type": "object",
                "description": "An item. */ not a comment end",
                "properties": {
                    "name": {"type": "string"},
                    "tag": {"$ref": "#/components/schemas/Tag"},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
            "Tag": {"enum": ["a", "b"], "type": "string"},
            "Unused": {"type": "string"},
        },
    )
    module = generate(doc)
    assert module.startswith(tsgen.HEADER)
    assert 'export const API_VERSION = "9";' in module
    assert (
        "/** An item. *\\/ not a comment end */\n"
        "export interface Item {\n  name: string;\n  tag?: Tag;\n}" in module
    )
    assert 'export type Tag = "a" | "b";' in module
    assert "Unused" not in module
    assert (
        "  getItem(itemId: number, query?: { verbose?: boolean }, options?: RequestOptions): "
        "Promise<Item> {\n"
        '    return this.http.call<Item>("GET", "/v1/items/{item_id}", '
        "{ path: { item_id: itemId }, query }, options);"
    ) in module
    assert "   * Read one item.\n   *\n   * With details.\n" in module
    assert (
        "  putItem(itemId: number, body?: Item, options?: RequestOptions): Promise<void>" in module
    )
    assert "  report(options?: RequestOptions): Promise<string> {" in module
    assert '    return this.http.call<string>("GET", "/v1/report", {}, options);' in module
    assert "  other(options?: RequestOptions): Promise<unknown>" in module
    assert "X-Trace" not in module


def test_documents_the_generator_cannot_express_are_refused() -> None:
    with pytest.raises(SpecError, match="has no operationId"):
        generate(_doc({"/a": {"get": {"responses": {}}}}))
    with pytest.raises(SpecError, match="are both getA"):
        generate(_doc({"/a": {"get": _op("get_a")}, "/b": {"get": _op("get_a")}}))
    with pytest.raises(SpecError, match="path parameters do not match"):
        generate(_doc({"/a/{id}": {"get": _op("get_a")}}))
    with pytest.raises(SpecError, match="exactly one media type"):
        generate(
            _doc(
                {
                    "/a": {
                        "post": _op(
                            "post_a",
                            requestBody={"content": {"text/csv": {}, "text/plain": {}}},
                        )
                    }
                }
            )
        )
    with pytest.raises(SpecError, match="does not define: Missing"):
        generate(
            _doc(
                {
                    "/a": {
                        "post": _op(
                            "post_a",
                            requestBody={
                                "content": {
                                    "application/json": {
                                        "schema": {"$ref": "#/components/schemas/Missing"}
                                    }
                                }
                            },
                        )
                    }
                }
            )
        )


def test_main_writes_the_document_and_the_module(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], spec: dict[str, Any]
) -> None:
    (tmp_path / "src").mkdir()
    assert tsgen.main(["--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "openapi.json").read_text()) == spec
    assert (tmp_path / "src" / "generated.ts").read_text() == generate(spec)
    assert "generated.ts" in capsys.readouterr().out
