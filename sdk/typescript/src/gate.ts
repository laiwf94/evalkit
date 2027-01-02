/**
 * The regression gate for CI: compare a candidate run with a baseline on the
 * server (`POST /v1/compare`, the paired tests `evalkit gate` runs) and turn
 * the answer into an exit code and a readable report. With a run config
 * instead of a candidate, the candidate run is started and waited for first.
 */

import { EvalkitClient, type WaitOptions } from "./client.js";
import { EvalkitError, NotFoundError } from "./errors.js";
import type { GateRules, RunConfig } from "./generated.js";
import type { JsonObject } from "./http.js";

/** The gate's exit codes, the same as `evalkit gate`'s. */
export const EXIT = { ok: 0, regression: 1, error: 2 } as const;

export interface GateOptions {
  /** The baseline: a run id, or a label (its newest completed run). */
  baseline: string;
  /** The candidate: a run id or a label. Give this or `config`. */
  candidate?: string;
  /** A run config to start as the candidate. */
  config?: RunConfig;
  alpha?: number;
  minEffect?: number;
  metrics?: string[];
  allowJudgeChange?: boolean;
  slices?: GateRules;
  /** How to wait for a candidate started from `config`. */
  wait?: WaitOptions;
}

export interface GateResult {
  passed: boolean;
  exitCode: number;
  baseline: string;
  candidate: string;
  /** The server's comparison, as `POST /v1/compare` returns it. */
  report: JsonObject;
}

/** A run id, from an id or from a label's newest completed run. */
export async function resolveRun(client: EvalkitClient, ref: string): Promise<string> {
  try {
    const run = await client.getRun(ref);
    return String(run.run_id);
  } catch (error) {
    if (!(error instanceof NotFoundError)) {
      throw error;
    }
  }
  const listed = await client.listRuns({ label: ref, limit: 200 });
  const runs = (listed.runs ?? []) as JsonObject[];
  const done = runs.find((r) => r.status === "completed");
  if (done === undefined) {
    throw new EvalkitError(`no run with id ${ref}, and no completed run labelled ${ref}`, 404, "not_found");
  }
  return String(done.run_id);
}

export async function gate(client: EvalkitClient, options: GateOptions): Promise<GateResult> {
  if ((options.candidate === undefined) === (options.config === undefined)) {
    throw new EvalkitError("give exactly one of candidate and config", 0, "invalid_argument");
  }
  const baseline = await resolveRun(client, options.baseline);
  let candidate: string;
  if (options.config !== undefined) {
    const created = await client.createRun(options.config);
    candidate = String(created.run_id);
    const summary = await client.waitForRun(candidate, options.wait);
    if (summary.status !== "completed") {
      const why = summary.error ? `: ${String(summary.error)}` : "";
      throw new EvalkitError(`candidate run ${candidate} ended ${String(summary.status)}${why}`, 0, "run_failed");
    }
  } else {
    candidate = await resolveRun(client, options.candidate!);
  }
  const report = await client.compare({
    baseline,
    candidate,
    alpha: options.alpha,
    min_effect: options.minEffect,
    metrics: options.metrics,
    allow_judge_change: options.allowJudgeChange,
    slices: options.slices,
  });
  const passed = report.passed === true;
  return { passed, exitCode: passed ? EXIT.ok : EXIT.regression, baseline, candidate, report };
}

function pct(value: unknown): string {
  return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "-";
}

function signed(value: unknown, digits = 1, scale = 100): string {
  if (typeof value !== "number") {
    return "-";
  }
  const v = value * scale;
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;
}

interface Row {
  metric: string;
  base: string;
  cand: string;
  diff: string;
  ci: string;
  p: string;
  verdict: string;
}

function rows(report: JsonObject): Row[] {
  return ((report.comparisons ?? []) as JsonObject[]).map((c) => ({
    metric: String(c.metric),
    base: pct(c.baseline_mean),
    cand: pct(c.candidate_mean),
    diff: `${signed(c.difference)}%`,
    ci: `[${signed(c.ci_low)}, ${signed(c.ci_high)}]`,
    p: typeof c.p_adjusted === "number" ? c.p_adjusted.toFixed(4) : "-",
    verdict: String(c.verdict),
  }));
}

function failures(report: JsonObject): string[] {
  return Array.isArray(report.failures) ? report.failures.map(String) : [];
}

/** The comparison as aligned text, like `evalkit gate` prints it. */
export function formatReport(result: GateResult): string {
  const r = result.report;
  const lines = [
    `baseline ${result.baseline}  candidate ${result.candidate}  alpha ${String(r.alpha)}`,
    "",
    `${"metric".padEnd(16)}${"base".padStart(8)}${"cand".padStart(8)}${"diff".padStart(9)}${"95% CI".padStart(18)}${"p (adj)".padStart(10)}  verdict`,
  ];
  for (const row of rows(r)) {
    lines.push(
      `${row.metric.padEnd(16)}${row.base.padStart(8)}${row.cand.padStart(8)}${row.diff.padStart(9)}${row.ci.padStart(18)}${row.p.padStart(10)}  ${row.verdict}`,
    );
  }
  lines.push("", result.passed ? "PASS: no regression" : `FAIL: ${failures(r).join(", ")}`);
  return lines.join("\n") + "\n";
}

function cell(text: string): string {
  return text.replace(/\|/g, "\\|").replace(/\n/g, " ");
}

/** The comparison as a Markdown section, for a CI job summary or a pull request. */
export function markdownReport(result: GateResult): string {
  const lines = [
    `### evalkit gate: ${result.passed ? "passed" : "regression"}`,
    "",
    `Baseline \`${cell(result.baseline)}\`, candidate \`${cell(result.candidate)}\`.`,
    "",
    "| metric | baseline | candidate | difference | 95% CI | p (adjusted) | verdict |",
    "|---|---:|---:|---:|---:|---:|---|",
  ];
  for (const row of rows(result.report)) {
    lines.push(
      `| ${cell(row.metric)} | ${row.base} | ${row.cand} | ${row.diff} | ${row.ci} | ${row.p} | ${cell(row.verdict)} |`,
    );
  }
  const failed = failures(result.report);
  if (failed.length > 0) {
    lines.push("", "Failing:", ...failed.map((f) => `- ${cell(f)}`));
  }
  return lines.join("\n") + "\n";
}
