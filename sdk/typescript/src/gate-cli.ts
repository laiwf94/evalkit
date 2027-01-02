/**
 * `evalkit-gate`: the gate as a command for CI jobs that have Node but not
 * Python.
 *
 *     evalkit-gate --baseline main --candidate "$RUN_ID"
 *     evalkit-gate --baseline main --config run.json --label "pr-$PR"
 *
 * The server and credentials come from `--url`/`EVALKIT_URL`,
 * `EVALKIT_TOKEN` and `--project`/`EVALKIT_PROJECT`. Exit 0 when there is no
 * regression, 1 on a regression, 2 when the gate could not decide (a bad
 * argument, an unreachable server, a candidate run that failed). With
 * `GITHUB_STEP_SUMMARY` set, a Markdown report is appended to the job summary.
 */

import { appendFileSync, readFileSync } from "node:fs";
import { parseArgs } from "node:util";

import { EvalkitClient } from "./client.js";
import { EXIT, formatReport, gate, markdownReport } from "./gate.js";
import type { RunConfig } from "./generated.js";

export interface CliIo {
  stdout: (text: string) => void;
  stderr: (text: string) => void;
  env: Record<string, string | undefined>;
  /** For tests: the client to use instead of one built from the options. */
  client?: EvalkitClient;
}

const USAGE = `usage: evalkit-gate --baseline RUN|LABEL (--candidate RUN|LABEL | --config FILE)
                    [--label LABEL] [--alpha A] [--min-effect E] [--metric NAME ...]
                    [--allow-judge-change] [--json] [--url URL] [--project SLUG]
                    [--timeout-minutes N]
`;

function number(name: string, value: string | undefined): number | undefined {
  if (value === undefined) {
    return undefined;
  }
  const n = Number(value);
  if (!Number.isFinite(n)) {
    throw new RangeError(`--${name} must be a number, got ${JSON.stringify(value)}`);
  }
  return n;
}

export async function main(argv: string[], io: CliIo): Promise<number> {
  let values;
  try {
    ({ values } = parseArgs({
      args: argv,
      strict: true,
      allowPositionals: false,
      options: {
        baseline: { type: "string" },
        candidate: { type: "string" },
        config: { type: "string" },
        label: { type: "string" },
        alpha: { type: "string" },
        "min-effect": { type: "string" },
        metric: { type: "string", multiple: true },
        "allow-judge-change": { type: "boolean" },
        json: { type: "boolean" },
        url: { type: "string" },
        project: { type: "string" },
        "timeout-minutes": { type: "string" },
        help: { type: "boolean", short: "h" },
      },
    }));
  } catch (error) {
    io.stderr(`evalkit-gate: ${error instanceof Error ? error.message : String(error)}\n${USAGE}`);
    return EXIT.error;
  }
  if (values.help) {
    io.stdout(USAGE);
    return EXIT.ok;
  }
  try {
    if (!values.baseline || (values.candidate === undefined) === (values.config === undefined)) {
      throw new RangeError("give --baseline and exactly one of --candidate and --config");
    }
    if (values.label !== undefined && values.config === undefined) {
      throw new RangeError("--label names the run started from --config");
    }
    let config: RunConfig | undefined;
    if (values.config !== undefined) {
      config = JSON.parse(readFileSync(values.config, "utf8")) as RunConfig;
      if (values.label !== undefined) {
        config = { ...config, label: values.label };
      }
    }
    const timeoutMinutes = number("timeout-minutes", values["timeout-minutes"]) ?? 60;
    const client =
      io.client ??
      new EvalkitClient({
        baseUrl: values.url ?? io.env.EVALKIT_URL,
        token: io.env.EVALKIT_TOKEN,
        project: values.project ?? io.env.EVALKIT_PROJECT,
      });
    const result = await gate(client, {
      baseline: values.baseline,
      candidate: values.candidate,
      config,
      alpha: number("alpha", values.alpha),
      minEffect: number("min-effect", values["min-effect"]),
      metrics: values.metric,
      allowJudgeChange: values["allow-judge-change"],
      wait: { timeoutMs: timeoutMinutes * 60_000 },
    });
    io.stdout(values.json ? JSON.stringify(result, null, 2) + "\n" : formatReport(result));
    const summaryFile = io.env.GITHUB_STEP_SUMMARY;
    if (summaryFile) {
      appendFileSync(summaryFile, markdownReport(result));
    }
    return result.exitCode;
  } catch (error) {
    io.stderr(`evalkit-gate: ${error instanceof Error ? error.message : String(error)}\n`);
    return EXIT.error;
  }
}
