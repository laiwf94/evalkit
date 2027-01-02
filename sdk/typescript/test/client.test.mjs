import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import { API_VERSION, EXIT, EvalkitClient, EvalkitError, NotFoundError, formatReport, gate, markdownReport, resolveRun } from "../dist/index.js";
import { main } from "../dist/gate-cli.js";
import { apiError, json, scriptedFetch } from "./fake.mjs";

function api(steps) {
  const fake = scriptedFetch(steps);
  return { client: new EvalkitClient({ baseUrl: "http://evalkit.test", token: "t", fetch: fake.fetch, random: () => 0 }), fake };
}

const REPORT = {
  baseline: "base1",
  candidate: "cand1",
  alpha: 0.05,
  min_effect: 0,
  comparisons: [
    {
      metric: "exact",
      baseline_mean: 0.9,
      candidate_mean: 0.7,
      difference: -0.2,
      ci_low: -0.31,
      ci_high: -0.09,
      p_adjusted: 0.0012,
      verdict: "regression",
    },
    { metric: "judge|tone", baseline_mean: 0.5, candidate_mean: 0.55, difference: 0.05, ci_low: -0.02, ci_high: 0.12, p_adjusted: 0.2, verdict: "no change" },
  ],
  regressions: ["exact"],
  failures: ["exact"],
  passed: false,
};

test("generated methods build paths, queries and bodies", async () => {
  assert.equal(API_VERSION, "1");
  const { client, fake } = api([json({ runs: [] }), json({ run_id: "r/1" }), json({}), json({}), json({}), { status: 204 }]);
  await client.listRuns({ label: "nightly", limit: 5 });
  await client.getRun("r/1");
  await client.getSamples("r1", { metric: ["exact", "judge"] });
  await client.getDatasetDiff("qa", { from: 1, to: 3 });
  await client.putPromptLabel("greeting", "prod", { version: 2, expected_version: null });
  assert.equal(await client.skipAnnotation("q1", { case_id: "c1", annotator: "ann" }), undefined);
  const urls = fake.calls.map((c) => `${c.init.method} ${c.url}`);
  assert.deepEqual(urls, [
    "GET http://evalkit.test/v1/runs?label=nightly&limit=5",
    "GET http://evalkit.test/v1/runs/r%2F1",
    "GET http://evalkit.test/v1/runs/r1/samples?metric=exact&metric=judge",
    "GET http://evalkit.test/v1/datasets/qa/diff?from=1&to=3",
    "PUT http://evalkit.test/v1/prompts/greeting/labels/prod",
    "POST http://evalkit.test/v1/annotation-queues/q1/skip",
  ]);
  assert.equal(fake.calls[4].init.body, '{"version":2,"expected_version":null}');
});

test("uploadDataset sends cases as JSONL", async () => {
  const { client, fake } = api([json({ name: "qa", version: 1 }, 201), json({ name: "qa", version: 2 })]);
  const created = await client.uploadDataset("qa", [{ id: "1", input: { q: "a" } }, { id: "2", input: { q: "b" } }], { description: "demo" });
  assert.equal(created.version, 1);
  assert.equal(fake.calls[0].init.body, '{"id":"1","input":{"q":"a"}}\n{"id":"2","input":{"q":"b"}}\n');
  assert.equal(fake.calls[0].headers["Content-Type"], "application/x-ndjson");
  await client.uploadDataset("qa", '{"id":"3"}\n');
  assert.equal(fake.calls[1].init.body, '{"id":"3"}\n');
  assert.equal(client.transport.baseUrl, "http://evalkit.test");
});

test("waitForRun polls until the run settles", async () => {
  const seen = [];
  const { client } = api([json({ status: "queued" }), json({ status: "running" }), json({ status: "completed", ok: 3 })]);
  const last = await client.waitForRun("r1", { pollMs: 1, onProgress: (s) => seen.push(s.status) });
  assert.equal(last.ok, 3);
  assert.deepEqual(seen, ["queued", "running", "completed"]);

  const stuck = api(Array.from({ length: 50 }, () => json({ status: "running" })));
  await assert.rejects(stuck.client.waitForRun("r2", { pollMs: 5, timeoutMs: 20 }), /still running after 20 ms/);
});

test("the gate compares two runs and fails on a regression", async () => {
  const { client, fake } = api([json({ run_id: "base1" }), json({ run_id: "cand1" }), json(REPORT)]);
  const result = await gate(client, { baseline: "base1", candidate: "cand1", alpha: 0.1, metrics: ["exact"] });
  assert.equal(result.passed, false);
  assert.equal(result.exitCode, EXIT.regression);
  assert.deepEqual(JSON.parse(fake.calls[2].init.body), { baseline: "base1", candidate: "cand1", alpha: 0.1, metrics: ["exact"] });
  const text = formatReport(result);
  assert.match(text, /exact\s+90\.0%\s+70\.0%\s+-20\.0%\s+\[-31\.0, -9\.0\]\s+0\.0012\s+regression/);
  assert.match(text, /FAIL: exact/);
  const md = markdownReport(result);
  assert.match(md, /### evalkit gate: regression/);
  assert.match(md, /\| judge\\\|tone \| 50\.0% \| 55\.0% \| \+5\.0% \|/);
  assert.match(md, /- exact/);
});

test("the gate resolves labels to their newest completed run", async () => {
  const runs = { runs: [{ run_id: "new", status: "running" }, { run_id: "done", status: "completed" }] };
  const { client, fake } = api([apiError(404, "not_found"), json(runs)]);
  assert.equal(await resolveRun(client, "main"), "done");
  assert.equal(fake.calls[1].url, "http://evalkit.test/v1/runs?label=main&limit=200");

  const none = api([apiError(404, "not_found"), json({ runs: [{ run_id: "x", status: "failed" }] })]);
  await assert.rejects(resolveRun(none.client, "main"), /no completed run labelled main/);

  const denied = api([apiError(403, "permission_denied")]);
  await assert.rejects(resolveRun(denied.client, "main"), (e) => e.code === "permission_denied");
});

test("the gate can start the candidate from a config and wait for it", async () => {
  const passed = { ...REPORT, regressions: [], failures: [], passed: true };
  const { client, fake } = api([json({ run_id: "base1" }), json({ run_id: "new1", status: "queued" }, 202), json({ status: "completed" }), json(passed)]);
  const config = { label: "pr-7", dataset: { name: "qa" }, target: { type: "fake" }, scorers: [{ type: "exact" }] };
  const result = await gate(client, { baseline: "base1", config, wait: { pollMs: 1 } });
  assert.equal(result.exitCode, EXIT.ok);
  assert.equal(result.candidate, "new1");
  assert.deepEqual(JSON.parse(fake.calls[1].init.body), config);
  assert.match(formatReport(result), /PASS: no regression/);
  assert.doesNotMatch(markdownReport(result), /Failing/);

  const failed = api([json({ run_id: "base1" }), json({ run_id: "new2" }, 202), json({ status: "failed", error: "provider down" })]);
  await assert.rejects(gate(failed.client, { baseline: "base1", config, wait: { pollMs: 1 } }), /candidate run new2 ended failed: provider down/);

  await assert.rejects(gate(client, { baseline: "b" }), /exactly one of candidate and config/);
  await assert.rejects(gate(client, { baseline: "b", candidate: "c", config }), EvalkitError);
});

function io(client, env = {}) {
  const out = { stdout: "", stderr: "" };
  return {
    out,
    io: { stdout: (t) => (out.stdout += t), stderr: (t) => (out.stderr += t), env, client },
  };
}

test("evalkit-gate exits 1 on a regression and writes the job summary", async () => {
  const dir = mkdtempSync(join(tmpdir(), "evalkit-gate-"));
  const summary = join(dir, "summary.md");
  const { client } = api([json({ run_id: "base1" }), json({ run_id: "cand1" }), json(REPORT)]);
  const { out, io: cli } = io(client, { GITHUB_STEP_SUMMARY: summary });
  const code = await main(["--baseline", "base1", "--candidate", "cand1", "--metric", "exact", "--alpha", "0.1"], cli);
  assert.equal(code, 1);
  assert.match(out.stdout, /FAIL: exact/);
  assert.match(readFileSync(summary, "utf8"), /evalkit gate: regression/);
});

test("evalkit-gate starts a run from a JSON config with --label, and prints JSON", async () => {
  const dir = mkdtempSync(join(tmpdir(), "evalkit-gate-"));
  const configPath = join(dir, "run.json");
  writeFileSync(configPath, JSON.stringify({ label: "x", dataset: { name: "qa" }, target: { type: "fake" }, scorers: [{ type: "exact" }] }));
  const passed = { ...REPORT, regressions: [], failures: [], passed: true };
  const { client, fake } = api([json({ run_id: "base1" }), json({ run_id: "new1" }, 202), json({ status: "completed" }), json(passed)]);
  const { out, io: cli } = io(client);
  const code = await main(["--baseline", "base1", "--config", configPath, "--label", "pr-9", "--json"], cli);
  assert.equal(code, 0, out.stderr);
  assert.equal(JSON.parse(fake.calls[1].init.body).label, "pr-9");
  assert.equal(JSON.parse(out.stdout).candidate, "new1");
});

test("evalkit-gate exits 2 when it cannot decide", async () => {
  const cases = [
    [["--nope"], /Unknown option/],
    [["--baseline", "b"], /exactly one of --candidate and --config/],
    [["--baseline", "b", "--candidate", "c", "--label", "l"], /--label names the run started from --config/],
    [["--baseline", "b", "--candidate", "c", "--alpha", "lots"], /--alpha must be a number/],
    [["--baseline", "b", "--config", "/does/not/exist.json"], /ENOENT/],
  ];
  for (const [argv, message] of cases) {
    const { out, io: cli } = io(api([]).client);
    assert.equal(await main(argv, cli), EXIT.error, argv.join(" "));
    assert.match(out.stderr, message);
  }
  const { client } = api([apiError(404, "not_found"), json({ runs: [] })]);
  const { out, io: cli } = io(client);
  assert.equal(await main(["--baseline", "gone", "--candidate", "c"], cli), EXIT.error);
  assert.match(out.stderr, /no completed run labelled gone/);
});

test("evalkit-gate builds its client from the environment and prints help", async () => {
  const { out, io: cli } = io(undefined, { EVALKIT_URL: "http://127.0.0.1:9", EVALKIT_TOKEN: "t" });
  assert.equal(await main(["--help"], cli), 0);
  assert.match(out.stdout, /usage: evalkit-gate/);
  // Nothing listens on port 9: the connection is refused, retried, and reported.
  const refused = io(undefined, { EVALKIT_URL: "http://127.0.0.1:9" });
  assert.equal(await main(["--baseline", "b", "--candidate", "c", "--timeout-minutes", "1"], refused.io), EXIT.error);
  assert.match(refused.out.stderr, /ECONNREFUSED|failed/);
});

test("NotFoundError is exported for callers", () => {
  assert.equal(new NotFoundError("m", 404, "not_found", "").status, 404);
});
