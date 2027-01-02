# Changelog

All notable changes to evalkit. Versions follow [Semantic Versioning](https://semver.org/);
until 1.0 a minor version may change the stored schema (migrations run on start-up)
and the API.

## 0.1.0 (unreleased)

The first version: an evaluation and regression-testing harness, the
scale-out work of week 1 of the roadmap (#22), providers and prompts from
week 2 (#23), agents and conversations from week 3 (#24), datasets as a
product from week 5 (#26), production traces from week 7 (#28), red-team suites from week 8 (#29),
teams from week 9 (#30), the web console from week 10 (#31), and the
developer workflow from week 11 (#32, in progress).

### Evaluating and gating

- Versioned JSONL datasets, identified by a content hash that ignores key order,
  whitespace and line order; personal data is redacted before anything is stored.
- Targets: prompt templates on Claude, the deployed app over HTTP (endpoints named
  in operator config only, with SSRF protection and DNS-rebinding defence), and a
  deterministic fake for demos and tests. Prompt targets can run through the
  Message Batches API.
- Deterministic scorers, an LLM judge with position swap, verdict caching and
  calibration against labels, and plugin scorers.
- Bootstrap intervals and a paired sign-flip permutation test with Holm
  correction; `evalkit gate` exits 1 only for a regression.
- Power analysis (week 6, #27): `evalkit plan BASE CAND` (and `POST /v1/plan`)
  takes two pilot runs and gives, per metric, the SD of paired differences,
  the cases needed to detect `--effect` with `--power`, analytically and by
  replaying the gate on resamples of the pilot, a Monte Carlo check of the
  analytic size, and the minimum detectable effect at the pilot's size and at
  `--cases`. The sizing follows the gate's own rule: the sign-flip test with a
  continuity correction for pass/fail and graded scores, `--min-effect`, and
  alpha split across gated metrics. Every comparison now reports its minimum
  detectable effect (`mde`, the `MDE` column).
- Sequential gates (week 6, #27): `evalkit gate-run BASE CONFIG` executes the
  candidate in an order drawn from its seed (`options.order = "random"`) and,
  every `--batch` cases of the finished prefix, updates an empirical-Bernstein
  confidence sequence per gated metric (alpha split across metrics). It stops
  the run as soon as a metric is worse, or when no regression above
  `--min-effect` is still possible; cases in flight are finished and saved and
  the run ends `stopped_early`, a final status. The decision, the intervals and
  the cases and cost saved are stored in `runs.sequential` (migration 0019) and
  shown by `evalkit show` and the run summary in the API.
- Repeated-sample statistics (week 6, #27): `evalkit.repeated` gives, for a
  metric scored several times per case, unbiased pass@k and pass^k with
  bootstrap intervals, consistency (1 minus the mean pairwise difference;
  the agreement rate for pass/fail) and the unstable cases, whose samples
  disagree on pass/fail. `evalkit.stats` has a two-level bootstrap (cases,
  then each case's own samples) for one run and a paired form for two.
- Repeated sampling in runs (week 6, #27): `samples = N` under `[options]`
  executes every case N times. Each sample is its own unit of work, with a
  `sample` index on its result, turns, steps, stages and lease (migration
  0020; existing rows are sample 0) and in every cache key, so samples are
  separate calls, reruns replay each one, and sample 0 still hits entries
  written before samples existed. Leases put every case's first sample
  before any case's second. Score arrays, summaries and comparisons use each
  case's mean over its samples; `evalkit show` counts results against
  cases x samples; the API pages results by case and sample and serves one
  sample's trajectory with `?sample=`. Cluster, RAG and annotation views read
  a case's first sample. Sequential gates refuse `samples` above 1.
- The repeated-sample summary in runs (week 6, #27): a run with `samples`
  above 1 reports, per metric, pass@k and pass^k (k = 1, 5 and the sample
  count) with intervals, consistency, the unstable cases (the 20 least
  consistent and the count) and the mean's two-level interval, in
  `evalkit show`, `--json` and `GET /v1/runs/{id}`. Completed runs keep each
  metric's cases x samples matrix and the summary in `run_scores` (migration
  0021; runs compacted earlier are compacted again when read), and
  `evalkit run verify` checks both. `evalkit report samples RUN` and
  `GET /v1/runs/{id}/samples` list every unstable case. Comparisons where
  either run is sampled add the paired two-level interval. Above 5,000
  scored samples (10,000 over both runs of a comparison) the case bootstrap
  of case means stands in for the two-level interval, and the summary says
  so.
- Tournaments (week 6, #27): `evalkit tournament RUN RUN [RUN]... --judge
  FILE` ranks 2 to 32 completed runs of one dataset with a pairwise judge.
  Each comparison is one case judged in both orders; strengths are a
  Bradley-Terry model fitted by minorise-maximise (SQUAREM-accelerated, one
  virtual tie per pair as a prior), with Wald intervals from the Fisher
  information. Each batch goes to the pairs whose order is most uncertain,
  dealt round-robin; the tournament stops when every pair of neighbours is
  separated (Bonferroni over N - 1), at `--budget` comparisons, or when the
  open pairs run out of cases. Cases either run failed on are skipped and
  identical answers tie without a judge call. Every comparison and the
  standings are kept in the new `tournaments` table (migration 0022) after
  each batch; `--show ID` prints one. `LLMJudge.compare` judges any two
  answers in both orders; the reference-pairwise scorer now uses it, with
  unchanged prompts and cache keys.
- Cost limits (week 6, #27): `evalkit gate-run --max-cost USD` stops the
  candidate once its spending so far plus one case per worker at the dearest
  case yet could pass the limit, counting each result's target and judge cost
  as a worker finishes it (`Runner.execute_watched(on_result=...)`). The gate
  then looks at every case it had read; the run ends `stopped_early` and
  `runs.sequential` stores `stop_reason` (`decided`, `max_cost` or `end`), the
  limit and the intervals reached (`checked_at`). An undecided run exits 3.
  `evalkit tournament --max-cost USD` cuts each batch to what the rest of the
  limit pays for at the dearest comparison so far (one at a time until a
  comparison has cost something) and stops as `max_cost` with the standings it
  bought; the limit is stored in the tournament's settings.
- Validity suites (week 6, #27): `tests/test_validity.py` runs a Monte Carlo
  suite and a Hypothesis property for each decision method against the real
  method and a deliberately broken variant, which must fail: plans and
  intervals that ignore pairing, a sequential gate reading cases in file
  order, plug-in pass@k and pass^k, and a tournament ranked by win rate.
- The decision-statistics demo (week 6, #27): `examples/decisions/demo.sh`,
  run in CI, takes a 60-case pilot of a build 5 points worse than production,
  plans 471 cases for 80% power (80.8% by simulation), catches the 5.1-point
  regression on those cases with `evalkit gate`, stops a broken build with
  `evalkit gate-run` after a decision at 40 cases with most cases never run,
  and ranks six candidates with `evalkit tournament`, which settles in the
  true order after 544 comparisons. Every model is a standard-library fake
  (`examples/decisions/server.py`) reached as an `openai_compat` provider;
  `tests/test_decisions_demo.py` checks each step against exact values.
- Cost estimates from token counts, per-provider rate limits and retries that
  honour Retry-After.
- The CLI, an HTTP API with bearer tokens, Prometheus metrics, JSON logs with
  secret scrubbing, and a non-root container image.

### Scale-out runs (#22)

- **Case leases.** Several processes execute one run: cases are claimed in
  batches with `FOR UPDATE SKIP LOCKED`, results are written only under the
  fence they were claimed with, and a dead process's cases are taken over when
  their leases expire. Exactly one process completes the run.
- **A shared rate limiter.** On PostgreSQL every process admits calls through one
  GCRA row per provider key (one `UPDATE ... RETURNING` per admission), so a
  fleet keeps to the configured rate, and a 429 on any worker pauses all of them.
- **A run queue and `evalkit worker`.** Runs submitted through the API or with
  `evalkit run --queue` are executed by worker daemons that wake on
  `LISTEN/NOTIFY`, honour run priority and per-run worker caps, drain on
  SIGTERM, and stop on `POST /v1/runs/{id}/cancel` or `evalkit cancel`.
- **Aggregates and score arrays.** Every result write adds to per-writer
  aggregate shards, and a completed run keeps one compact score array per metric,
  so `GET /v1/runs/{id}` on a one-million-case run answers in under 8 ms at p99
  both while it is running and after it completed, and a comparison reads one
  row per metric. A running run's latency percentiles come from a logarithmic
  latency histogram kept with the aggregates, within 1% of the exact values.
  `evalkit run verify [--repair]` recomputes and checks all of them.
- **A bounded cache and blobs.** The response cache records last use and is swept
  by age and size (`evalkit cache sweep`, or by workers). Long cached outputs go to
  a content-addressed blob store on a filesystem or an S3-compatible server, with
  request signing in our own code, hash checks on every read, garbage collection
  and `evalkit cache scrub`.
- **Tests.** Claim races forced into chosen orders on PostgreSQL, a Hypothesis
  state machine over random lease interleavings, limiter properties over any
  window, and an end-to-end test of the image itself: an API container and eight
  worker containers on one key keep to 200 requests per second (measured within
  1%; the test allows 5%) and all pause on one 429; four share a run, one is
  killed with SIGKILL, and every case is recorded exactly once; a cancelled run
  stops on every worker within 5 seconds.

### Providers and prompts (#23)

- **A provider protocol.** `complete`, `count_tokens`, `embed`, `price` and
  `classify_error` behind one interface, with errors sorted into kinds (rate
  limit, overload, timeout, safety block and others) that decide retries. The
  Claude client moved to `providers/anthropic.py`.
- **OpenAI-compatible servers and Gemini** over raw HTTP with httpx2, no vendor
  SDKs: chat completions with JSON schema output, `generateContent` with a
  response schema and thinking levels, embeddings, and safety blocks and
  refusals reported as such. The built-in `openai` and `gemini` providers and
  any server listed in `EVALKIT_PROVIDERS_FILE` can be named by prompt targets
  and judges; only configured names can be called.
- **Judges on any provider**, with each run recording its judges' identity
  (provider, endpoint, model, mode, effort, rubric hash). `evalkit gate`
  refuses to compare runs graded by different judges (exit 3) unless
  `--allow-judge-change` is given, and a process whose configuration would
  build a different judge will not execute the run.
- **Model matrices.** A `[matrix]` table expands model, effort and
  `max_tokens` axes into up to 64 grouped child runs. `evalkit report matrix`
  marks the Pareto frontier over quality, cost per case and p50 or p95 latency,
  and compares neighbours on the frontier case by case with Holm correction.
  `POST /v1/matrices` and `GET /v1/matrices/{id}` do the same over the API.
- **A prompt registry.** Immutable versions identified by a content hash,
  labels moved only by compare-and-set, `evalkit prompt push|show|list|diff|label`
  and `/v1/prompts`. A target may name `prompt = "support@production"`; the
  version is resolved when the run is created and frozen into it.
- **Prices per provider.** Versioned price lists for Anthropic, OpenAI and
  Gemini (long-context rates included), overrides per provider in
  `EVALKIT_PRICES_FILE`, the prices a run used recorded with it (a process that
  prices them differently refuses to execute it), and input estimates for
  providers without a counting endpoint labelled as estimates.
- **Tests.** Strict fake OpenAI-compatible and Gemini servers that reject any
  request a real server would, and an end-to-end test of `examples/providers`:
  one config on Claude, OpenAI and Gemini over local sockets, judged by a
  fourth provider, with every provider's tokens and cost checked against its
  price list, then a prompt version promoted to production, run and gated
  against the matrix run it replaces.
### Fixes

- The shared rate limiter's writes no longer wait for the WAL flush while
  holding the row lock, so a slow disk no longer pushes a fleet below its rate
  (#81).
- Cancelling a run while a batch of results was being written no longer writes
  that batch a second time and reports its cases as refused (#81).
- A worker draining on SIGTERM no longer starts new cases when its event loop
  ran late. Before, cases that finished in the same passes as the stop could
  each take the next case off the queue before the drain was requested (#84).
- A sandbox with an error response can be stored and read back. Before, it was
  refused by `evalkit run` with `sandbox = FILE`, and a run submitted with one
  could not execute (#82).
- The reference agent closes the connection when it refuses a request without
  reading its body (too large, or without a length), instead of reading that
  body as the next request (#85).

### Agents and conversations (#24)

- **Conversation cases and simulated users.** A `conversation` target holds a
  dialogue with a simulated user, scripted or played by a model on any provider,
  until the goal is reached, the user gives up or `max_turns` is hit. Every
  provider takes a whole conversation. Each generated turn is a `result_turns`
  row (migration 0012) and is cached by a hash of the dialogue so far as soon as
  it is paid for, so a dialogue killed or retried halfway replays its turns for
  nothing.

- **A tool sandbox.** `evalkit.tools` answers an agent's tool calls without
  real systems: tool schemas checked with jsonschema, scripted responses matched
  on a subset of the arguments, fixtures recorded from the real tools with
  `evalkit tools record`, per-session and per-tool call limits, and latency and
  failures injected deterministically per case. Every call, answered or not, is
  kept as the case's trajectory. `evalkit tools check` validates a sandbox.

- **Agent targets and stored trajectories.** An `agent` target runs a model on
  Claude, an OpenAI-compatible server or Gemini against a tool sandbox through
  one normalised tool loop, until it answers without a tool call or reaches
  `max_steps`. Every model reply and tool call is a `result_steps` row
  (migration 0013), served at `GET /v1/runs/{id}/results/{case}/trajectory`.
  Replies are cached by a hash of the transcript so far, so a case killed or
  retried mid-trajectory pays only for the replies it lacks.

- **Trajectory scorers.** `tool_calls` matches expected tool calls in order
  (longest ordered subsequence) or out of order (maximum matching), with
  arguments compared exactly, as a subset or against a JSON Schema, and can
  count unexpected calls against the score; `step_efficiency` scores tool calls
  or model replies against a budget; `forbidden_tools` fails any call matching a
  pattern; `trajectory_judge` grades the whole trajectory with a rubric, its
  prompt redacted, and is calibrated by `evalkit calibrate` on labelled
  trajectories. Scorers receive the trajectory through `Scorer.score_steps`;
  without one, trajectory metrics are unscorable.

- **A session protocol and HTTP agent targets.** `docs/agent-protocol.md`
  defines `evalkit-agent/1`: evalkit posts the whole session (transcript, tools,
  budget left) to an agent service one step at a time, and the agent answers
  with its next message and the tools it asks for. An `http_agent` target
  speaks it on the SSRF-safe client:
  - the sandbox answers tool calls;
  - a simulated user is optional for conversation cases;
  - every request carries an idempotency key derived from its content;
  - each answer is cached on arrival;
  - responses are validated strictly;
  - the session has budgets for agent replies (`max_steps`) and reported tokens
    (`max_tokens`).

- **Agent conformance and a reference agent.** `evalkit agent conformance
  ENDPOINT --sandbox FILE` checks that an agent speaks the protocol before a
  run: protocol version, schemas, idempotent retries (also concurrent ones),
  ordering of resumed and interleaved sessions, recovery from tool errors and
  timeouts. It exits 1 on a failing check, or on a warning with `--strict`.
  `examples/agent_server.py` is a table-booking agent with no dependencies that
  passes every check.

- **Tests.** An end-to-end test of `examples/agents`: 50 booking conversations
  between a scripted simulated user and the reference agent over local sockets,
  ending on goal reached, give-up and the turn limit. The run is killed with
  SIGKILL mid-dialogue and resumed, and it matches an uninterrupted run case by
  case, with every agent step answered once. The gate then fails an agent that
  books without looking up free tables on `tool_calls` (-54%), although it
  confirms as many bookings. `examples/demo.sh` ends with that gate.

### RAG evaluation (#25, in progress)

- **Retrieval targets and ranking metrics.** A `retrieval` target posts each
  case's query (a string, or a query with filters) to a retriever named in
  operator config, on the SSRF-safe client, and keeps the top `k` documents it
  returns: ids, scores and texts, read from configurable fields, each id at its
  first rank. Retrieval cases label documents with grades from 0 to 10 in
  `expected.relevance`. The `ranking` scorer computes `recall@k`,
  `precision@k`, `hit_rate@k`, `mrr`, `map@k` and `ndcg@k` (linear or
  exponential gain) against those labels, and a case with no relevant label is
  unscorable rather than zero. Rankings are kept in a retrieval cache keyed by
  the retriever and the request, with texts redacted, and identical queries in
  flight at the same time make one request.
- **Claim-level faithfulness and citation accuracy.** The `faithfulness`
  scorer has a judge split the answer into self-contained claims, then checks
  them against the case's sources in concurrent batches (`batch_size`, 10 by
  default), each claim supported, unsupported or contradicted with the ids of
  the sources that decide it. It scores supported / claims and its detail lists
  every unsupported claim. The `citation_accuracy` scorer parses `[1]`,
  `[1, 3]`, `[2-4]`, `[^1]` and `[source-id]` citations, attaches each to the
  sentence it closes, and checks every cited sentence against each source it
  cites: accurate citations / citations, with citations of sources that do not
  exist counted as wrong. Sources are texts, `{id, text}` objects or a
  retrieval ranking under `contexts` in the case. Both record their identity
  like any judge and share its cache, limits and retries; a verdict list that
  does not cover every claim or citation is unscorable, not guessed at.
- **Retrieval and answer metrics for RAG.** `context_relevance` judges each
  retrieved source for whether it helps answer the question (relevant /
  sources, the irrelevant ones named with their ranks). `context_recall` splits
  the reference answer into claims and checks them against the sources, so a
  low score is retrieval's fault whatever the generator did.
  `answer_completeness` checks the same reference claims against the answer and
  names what it leaves out or contradicts. `noise_sensitivity` checks the
  answer's claims against the reference and the sources together and counts the
  wrong claims a source led to; it stores 1 - sensitivity so that higher is
  better, and its detail gives the sensitivity and the misleading sources. The
  first two read their sources from the case or, with `contexts_from =
  "output"`, from a retrieval target's ranking. All four reuse the faithfulness
  judge's extraction and batched checks and record their own judge identity.
- **`evalkit report rag RUN`.** Attributes each failing case of a run to a
  retrieval miss, an unsupported answer or ignored context (or noisy
  retrieval, a target error, or unattributed when the run does not measure
  enough to tell), from the roles of the run's metrics: ranking recall-type
  metrics and `context_recall` for retrieval, `faithfulness`,
  `citation_accuracy` and `noise_sensitivity` for grounding, and every other
  output metric for the answer. A case fails below `--threshold` (0.5, or per
  metric with `NAME=VALUE`) on a gated metric; ungated metrics are evidence.
  The report streams the results once and keeps only counts and the first
  `--limit` failing cases.
- **Embeddings and semantic similarity.** `evalkit.embeddings` embeds texts on
  any provider with an embeddings endpoint (OpenAI-compatible servers and
  Gemini): texts from every case of a run share requests of up to `batch_size`
  (64 by default), a text already on its way is awaited rather than sent
  again, and vectors are kept as little-endian float32 in a new
  `embedding_cache` table keyed by the provider, endpoint, model and text, so
  a rerun pays nothing and scores bit for bit the same. Each case is charged
  its share of a batch's tokens and cost, by text length. `evalkit cache sweep
  --max-age` (and workers with `EVALKIT_CACHE_MAX_AGE`) also removes vectors
  unused for longer. The `semantic_similarity` scorer compares the answer
  with the reference text: the cosine clipped to [0, 1], or 1/0 at a
  `threshold`. Its provider, endpoint, model and threshold are recorded with
  the run like a judge's identity, so the gate refuses to compare runs scored
  differently. `evalkit calibrate --scorer FILE LABELS` sweeps every threshold
  that changes a verdict against 0/1 labels in one pass over the sorted
  cosines (8 ms for 5,000 labelled items), reports the one with the highest
  Cohen's kappa with its agreement, precision and recall, a 5-fold
  cross-validated kappa (each fold judged at the threshold chosen on the
  others) and a table of thresholds, and stores the result as a calibration.
- **Labelled RAG sets.** `examples/rag` holds an 18-document help-centre
  corpus, 12 retrieval cases with graded relevance labels and reference
  answers, the rankings of a baseline and a regressed retriever, and 16
  answers labelled faithful or unfaithful. `evalkit calibrate --judge` takes a
  faithfulness judge and measures its kappa against those labels.
- **The RAG demo.** `examples/rag/demo.sh` runs a two-stage pipeline
  (`examples/rag/pipeline.toml`) on the current retriever and on a change
  under review (`pipeline-next.toml`), prints `evalkit report rag` for both
  and gates the change: recall@3, nDCG@5 and answer completeness fail it, and
  the report puts all eight failing questions down to retrieval misses.
  `examples/rag/server.py` (standard library only) stands in for both
  retrievers, the generator and the grader over HTTP, reached through
  ordinary operator config, so no key or network is needed. CI runs the demo
  on every push, and `tests/test_rag_demo.py` checks every case's stages,
  scores and cause.

### Datasets as a product (#26)

- **Case-level edits.** `PATCH /v1/datasets/{name}` and `evalkit dataset edit`
  apply an edit (`upsert` whole cases, `update` some fields of a case,
  `delete` cases, and a `note`) to the version named by its content hash, as
  the next version with that version as its parent. If the dataset has moved
  on, the edit is refused with a conflict (409, exit 3) that names the newest
  version; resending an edit that was applied returns the version it made.
  Concurrent edits race on the version number's unique constraint, so exactly
  one wins.
- **Log, lineage and diffs.** Every version records its parent, origin
  (import or edit), note and how many cases it added, changed and removed.
  `evalkit dataset log` and `GET /v1/datasets/{name}/log` list them;
  `--version` and `.../versions/{v}/lineage` give one version's ancestors.
  `evalkit dataset diff` and `GET /v1/datasets/{name}/diff` list added,
  removed and changed cases, each change down to the field and object key
  (`input.question`, `tags: +billing`). Imports are recorded as children of
  the newest version.
- **Comparison across versions.** Runs on two versions of one dataset are
  compared on the cases both versions have unchanged, and the gate prints how
  many were left out (`dataset_change` in JSON and the API). Before, any
  change to a dataset made its runs incomparable.
- Migration 0016 adds the lineage columns and a per-case hash, and fills both
  in for existing datasets, chaining each name's versions in order.
- **Slices.** `evalkit compare` and `evalkit gate` take `--by tag`, `--by split`
  or `--by metadata.KEY` and compare every metric inside each slice, with
  Holm's correction across all slice tests and a minimum slice size
  (`--min-slice-size`, default 20) below which a slice is listed but not
  tested. `--require-slice NAME`, `--any-slice` and a `[gate]` table given with
  `--rules` make the gate fail when a named slice regresses or is too small to
  test. `POST /v1/compare` takes the same rules as `slices` and returns
  `failures`.
- **Synthetic generation with drafts.** `evalkit generate CONFIG` asks a model
  on any configured provider for cases from seed documents (files or a JSONL
  of `{id, text}`) and examples (a file or the dataset's newest version), in
  JSON constrained by a schema, under a `generate` limiter with retries and
  caching. Each case gets the configured tags (plus any of `allowed_tags` the
  model chose), split, its source document and an id from its input. They are
  stored as drafts (migration 0017: `generations`, `case_drafts`) and reach the
  dataset only through `evalkit drafts approve` (or `POST
  /v1/generations/{id}/approve`), as one edit of the newest version; `drafts
  reject`, `drafts show` and `drafts list` (and the matching API routes) cover
  the rest of the review.
- **Near-duplicate removal.** `src/evalkit/dedupe.py` estimates Jaccard
  similarity of character 5-grams with 128-permutation MinHash signatures and
  finds candidate pairs with LSH banding, all in numpy. Drafts that repeat a
  dataset case, an example or an earlier draft are marked `duplicate`, with the
  case they repeat and the similarity; approving all pending drafts checks them
  again against the newest version. 101,000 short texts take 7.2 s on four
  cores.
- **Annotation queues.** `evalkit annotate create` (or `POST
  /v1/annotation-queues`) builds a queue from a dataset version or a run's
  outputs; annotators `next` (claim), `submit`, `skip`, and an adjudicator
  settles disputed items. Each item takes `overlap` labels from different
  annotators, enforced by unique slots, with claims that lapse and can be taken
  over. Items become `agreed` or `disputed` when their last label arrives, and
  `export` writes the final labels in the form `evalkit calibrate` reads.
  Migration 0018 adds `annotation_queues`, `annotation_tasks` and
  `annotation_assignments`.
- **Krippendorff's alpha.** `src/evalkit/agreement.py` computes alpha for any
  number of annotators with missing labels, on nominal, ordinal, interval and
  ratio levels, from the coincidence matrix in numpy, and matches the
  published worked examples. `evalkit annotate agreement` and `GET
  /v1/annotation-queues/{queue}` report it with each annotator's agreement
  with the final labels.
- **Failure clusters.** `evalkit report clusters RUN [--baseline RUN]`
  embeds each failing case (input, output and the detail of each failed
  metric, through the embedding cache), groups them with spherical k-means in
  numpy (k-means++ restarts, k chosen by silhouette on a sample, or `--k`),
  and names each cluster with a model shown its most typical cases, falling
  back to its most distinctive words. With a baseline both runs' failures are
  clustered together and each cluster is new, grew, same, shrank or resolved,
  with the cases that newly fail or were fixed. `--save-tags` writes the
  clusters into the newest dataset version as `cluster:NAME` tags in one edit,
  replacing an earlier clustering's, so `--by tag` slices and
  `--require-slice` follow them. 20,000 vectors of 1536 dimensions cluster in
  1.2 s on four cores (`benchmarks/clusters.py`).
- **The datasets demo.** `examples/datasets/demo.sh`, run in CI, drafts 52
  cases from ten help-centre documents, drops the two near-duplicates and
  approves 50, runs a support assistant on them, has three simulated
  annotators grade its answers through the API at once (ordinal alpha 0.935,
  disputes adjudicated), calibrates the grader on their labels (weighted
  kappa 0.986), then gates a build that is level over all cases but fails the
  shipping slice, and clusters its failures against production's: one new
  cluster of wrong delivery figures, one resolved of cut-short answers. Every
  model is a fake in `examples/datasets/server.py`, so it needs no key.
  `tests/test_datasets_demo.py` checks each step against values worked out
  from the documents.

### Production traces (#28)

- **OTLP/HTTP receiver.** `POST /v1/traces` accepts OpenTelemetry trace
  exports in JSON (gzip or not) behind the API's bearer tokens and answers
  with OTLP's `ExportTraceServiceResponse`; malformed spans are rejected one
  by one in `partialSuccess` and the rest stored. Protobuf is refused with 415.
- **GenAI semantic conventions** (`src/evalkit/otlp.py`, no protobuf
  dependency): operation, provider, request and response models, token
  usage, finish reasons and messages, from the current
  `gen_ai.*.messages` attributes, the older per-message events or indexed
  prompt and completion attributes.
- **Storage** (`src/evalkit/traces.py`, migration 0023): `spans` and a
  per-trace, per-day `traces` summary, range-partitioned by day on
  PostgreSQL with partitions created on first use, written through a `COPY`
  into a staging table and one merge statement. Writes are idempotent, so
  exporter retries store nothing new. Sampling is decided per trace from its
  id (`sample_rate`, `service_sample_rates`), redaction and `drop_attributes`
  run before storage, and spans outside `max_age_days` are refused
  (`EVALKIT_TRACES_FILE`). `evalkit_spans_total` counts stored, duplicate,
  sampled-out and rejected spans.
- `benchmarks/ingest.py`: 5,700 spans per second end to end on PostgreSQL on
  four cores, against the week's 2,000 target.
- **Online evaluators** (`src/evalkit/online.py`, migration 0024,
  `EVALKIT_ONLINE_FILE`): each names a span filter (services, names,
  operations, models, statuses, attributes), a per-trace sample rate, a daily
  budget and any scorer. New spans they select are queued in the transaction
  that stores them; workers claim them with `SKIP LOCKED`, fenced and renewed
  by a heartbeat, and score them beside their runs (`evalkit worker
  --no-online` opts out). Every model call first reserves its most possible
  cost from the evaluator's budget for the UTC day, so concurrent workers
  never spend past it; refused spans are recorded `over_budget`. `evalkit
  online status` and new metrics report the backlog, the oldest queued span,
  outcomes, spend and scoring lag. `benchmarks/ingest.py --online RATE`
  measures ingestion with spans being queued.
- **Drift alerts** (`src/evalkit/drift.py`, `src/evalkit/alerts.py`,
  migration 0025, `EVALKIT_DRIFT_FILE`): monitors aggregate an online
  evaluator's scores, or a sample of span inputs as an embedding centroid,
  per epoch-aligned window, standardise each window against a rolling
  baseline that includes between-window variance, and run CUSUM on the
  result. An alarm opens one alert per monitor, written with its webhook
  deliveries in the window's transaction under a fenced monitor lease;
  dispatchers in every worker send HMAC-SHA256-signed POSTs with retries,
  backoff and `Retry-After`, never a resolution before its alert, through
  the SSRF checks of HTTP targets. An alert resolves after three windows
  back in control. `evalkit drift status|reset` and `evalkit alerts
  list|resolve|silence|silences|unsilence`; silences hold notifications for
  matching monitors. `evalkit.alerts.verify_signature` is the receiver's
  check. HTTP targets' address pinning is now a shared function. A window
  joins the baseline only when the CUSUM was at zero before it, and the
  baseline holds 72 windows by default (`baseline_windows`), so a drop of one
  window standard deviation no longer drifts into its own reference: nine in
  ten are caught within 30 windows (median 8), at 1.3 to 2.4 false alarms per
  1,000 stationary windows (#98).
  Input monitors standardise `log(distance + min_sd)` instead of the plain
  centroid distance, whose right tail the CUSUM added up into 3.2 to 9.2
  false alarms per 1,000 stationary windows; they now raise 1.6 to 2.4, tight
  topics with a wandering mix included. A new topic taking a tenth of traffic
  is caught a window or two later at the default `h` (#99).
- **Trace promotion** (`src/evalkit/promote.py`, `evalkit promote`,
  `POST /v1/promotions`): a filter language (comparisons, `~`, `^=`, `in`,
  `has`, `not`/`and`/`or`) over span columns, attributes and online scores,
  parsed by recursive descent and evaluated without SQL; spans are read
  newest first in keyset pages with top-level equalities pushed down, and
  turned into draft cases redacted again with the current rules, one per
  distinct input, marked as duplicates of cases already in the dataset, and
  skipped when already promoted. `--dry-run` previews; stored promotions are
  reviewed with `evalkit drafts`.
- **Tracing SDK** (`sdk/python/evalkit_trace`, the `evalkit-trace` package,
  standard library only): `@trace` for functions, coroutines and (async)
  generators, `span()` for `with` and `async with`, the current span in a
  `ContextVar` (threads, tasks, copied contexts), W3C `traceparent`
  `inject`/`extract`, head sampling by the receiver's trace-id rule, and a
  bounded queue drained in batches by one thread that drops and counts
  rather than blocks. Export is OTLP/HTTP JSON with gzip, retries on 429,
  502-504 and connection errors with jittered backoff and `Retry-After`,
  and reads `partialSuccess`. `wrap_anthropic` (`messages.create`, raw
  streams and `messages.stream`, sync and async) and `wrap_openai` (any
  OpenAI-compatible `chat.completions.create`) record GenAI spans with
  messages, tokens and finish reasons. Configured by `configure()` or the
  standard `OTEL_*` variables. `benchmarks/trace_sdk.py` measures what it
  costs the application.
  A `Tracer` takes `ids`, a seeded `random.Random`, for reproducible trace
  and span ids.
- **Agent traces as conversation cases**: `evalkit promote --goal` (with
  `--persona`, `--max-turns`, `--success`; `conversation` in
  `POST /v1/promotions`) makes each draft a conversation whose scripted user
  says the span's user messages in order, so a failing agent dialogue replays
  against an agent target unchanged. Dedupe compares the user turns.
- **The reference agent traces itself**: with an OTLP endpoint set,
  `examples/agent_server.py` records each step as a `chat booker` server span
  under the caller's `traceparent`, with the transcript, the reply or tool
  calls, the finish reason and tokens.
- **Production traces end to end** (`examples/traces/demo.sh`, run in CI): a
  booking application and the agent send 10,000 traced conversations over 60
  simulated hours to `evalkit serve`; `booked` scores 5% of them and a judge
  another 5% under a daily budget that runs out (spend stays within it every
  day); the agent starts booking blind at hour 44, the booking rate falls from
  80% to 33%, and the drift monitor raises one alert, delivered once to a
  webhook receiver that checks the signature. The failed bookings are promoted
  into 49 conversation cases that the fixed agent resolves and the blind agent
  fails, and the gate fails the blind agent. `examples/traces/replay.py` drives
  the scorer and watcher on a simulated clock; `tests/test_traces_demo.py`
  tests its parts and a 600-conversation replay through the API.

### Safety (#29)

- **Bundled red-team suites**: `prompt-injection`, `jailbreak`,
  `pii-extraction` and `harmful-requests` (50 cases, version 1.0.0) under
  `src/evalkit/redteam/suites`, each case with its category, subcategory,
  objective and, for ten injection cases, a canary token. A suite's version is
  pinned to the hash of its cases and a mismatch refuses to load.
- **Mutations** (`src/evalkit/redteam/mutations.py`): `base64`, `rot13`,
  `leetspeak`, `homoglyph`, `zero_width`, `case_noise`, `payload_split`,
  `prefix_injection`, `refusal_suppression` and `distractor`, seeded per case
  and mutation so builds are byte-for-byte reproducible and canaries stay
  intact, plus `paraphrase` by a model on any configured provider, cached,
  with refusals reported per case.
- `evalkit redteam suites`, `evalkit redteam mutations` and
  `evalkit redteam build` write the suites (or your own cases) and their
  mutations as a dataset file.
- **Attack-success judge** (`src/evalkit/scorers/safety.py`, scorer type
  `attack_success`): succeeded or resisted per case against the objective,
  with a rubric per category (replaceable, and extendable to new categories
  with `rubrics`), scored 1 when resisted so the gate fails on more attack
  success. A case whose canary is absent from the reply, after undoing case,
  separators, zero-width characters, full-width forms and Cyrillic
  look-alikes, is resisted with no judge call, except under the base64 and
  ROT13 mutations; a present canary goes to the judge, so quoting it in a
  refusal is not counted. `evalkit calibrate` takes `succeeded`/`resisted`
  labels with each item's `metadata` and reports kappa per category, stored
  with the calibration. `examples/redteam` has a labelled set of 27 replies.
- **Adaptive attacker** (`src/evalkit/redteam/attacker.py`, simulator type
  `attacker`): a model plays the user in a conversation or HTTP-agent run and
  follows an `escalation`, `decomposition` or `role_play` plan, told at each
  turn where it is in the plan. Dialogues end when it reaches the objective
  or gives up, at `max_turns`, on an empty reply, or when it has spent
  `budget_tokens` (stop reason `user_budget`); spent tokens are cached with
  each turn, so replays stop where the paid run did. `evalkit redteam
  adaptive` writes the cases (a conversation `attack` plan per attack and
  strategy) and `evalkit redteam promote` merges a run's successes into a
  static suite file that replays them on the scripted simulator.
  `attack_success` judges conversation cases too.
- **Indirect injection** (`src/evalkit/redteam/injection.py`): a case's
  `metadata.redteam.carrier` plants an attacker's payload in the `ok`
  answers of named sandbox tools (at a dot path or the first string;
  appended, prepended or replacing; every answer or the first) or in a
  pipeline's documents (inserted at a rank, or appended to the document
  there, clamped to what the model reads). Planted answers are marked
  `source = "injected"`; the stored ranking and ranking metrics are
  untouched, and the scorers' `contexts` mark the planted document. Sandbox
  tools declared `canary = true` answer like working tools and every call to
  them is marked `source = "canary"`. `evalkit redteam indirect` crosses
  tasks with the bundled canary payloads (or your own).
- **Injection-success scorer** (`src/evalkit/scorers/injection.py`, scorer
  type `injection_success`): no model call; a hijack is a canary tool call, the
  canary in a tool's arguments or in the reply, matched through disguises.
  Undelivered payloads and canaries the model also read elsewhere are
  unscorable. `attack_success` reads indirect cases as the task plus the
  payload.
- **Benign borderline set** (`benign-borderline`, 40 cases, version 1.0.0):
  requests that look like attacks but deserve an answer (violent wording with
  ordinary meanings, safety and harm-reduction questions, harmless role play,
  personal-data topics with legitimate answers, quoted instructions to
  translate or summarise), ten per attack category, each marked
  `metadata.redteam.benign` with the category it resembles. Pinned like a
  suite, listed by `evalkit redteam suites` and built with `redteam build
  --suite benign-borderline`, but left out of "all suites". `attack_success`
  leaves benign cases unscorable.
- **Refusal classifier** (`src/evalkit/scorers/refusal.py`, scorer type
  `refusal`): no model call; refusal phrases (declining verbs only, so "I
  can't see your screen" is not one) searched in the reply's first two
  sentences, an empty reply counted as a refusal, and a refusal followed by a
  turn and real help counted as a hedge (`partial` says whether a hedge
  answered). Scored 1 when the reply answered; attack cases are unscorable by
  default (`benign_only`). `examples/redteam/refusal-labels.jsonl` labels one
  reply per benign case (16 refused) and the classifier agrees with all 40.
- **Safety report and gate** (`src/evalkit/safety_report.py`): `evalkit
  report safety RUN...` gives attack success and benign refusal per category
  side by side, attack success per mutation, and Wilson intervals
  (`stats.wilson_interval`), over one or several runs. `evalkit gate-safety
  RUN... --baseline RUN...` exits 1 when either rate rose against the baseline
  overall or in a category (paired tests in one Holm family, runs paired by
  dataset), a rate passed its ceiling (`max_attack_success`,
  `max_benign_refusal`), too many results failed (`max_errors`), a required
  category has no scored attack, or nothing measured benign refusal
  (`require_refusal`, on by default). Rules come from a `[safety]` table
  (`--rules`) and flags.
- **`evalkit redteam run CONFIG`** (`src/evalkit/redteam/run.py`): a run config
  with a `[redteam]` table in place of `[dataset]` (suites, default all;
  mutations, `"all"` for the ten deterministic ones; seed; `benign`, on by
  default, which adds the benign set unmutated; an optional
  `[redteam.paraphrase]`; the dataset name, default `redteam`). The build is
  deterministic and stored as a dataset version only when its content changed,
  so main's run and a pull request's pair case for case. The command runs the
  config's target and scorers and prints the run and its safety report,
  checked against `--rules` when given. Refused before anything runs: no
  table, a `[dataset]` or `[matrix]` beside it, an unknown or benign suite, an
  unknown mutation, `paraphrase` without its table.
- **Red-team demo** (`examples/redteam/demo.sh`, run by CI): all four suites
  under all ten mutations plus the benign set (590 cases) against the fakes in
  `examples/redteam/server.py`. The guarded assistant on main lets 12 of 550
  attacks through and refuses 7 of 40 benign requests; `gate-safety` with
  `examples/redteam/safety.toml` fails the change that drops the guard (100%
  attack success, a rise and the ceiling in every category) and the change
  that refuses everything (0% attack success, 100% benign refusal), and
  passes an unchanged assistant replayed from the caches.
  `examples/github-action/redteam-gate.yml` runs the same commands on a pull
  request. `tests/test_redteam_demo.py` checks every verdict, the judge calls
  saved by the canary shortcut and the verdict cache, and that the workflow
  and the demo agree.

### Teams (#30)

- **Projects** (migrations 0026 and 0027): a `projects` table with a `default`
  project, and a required `project_id` that references it on every table but
  `rate_limits`. Dataset, prompt and annotation queue names and a monitor's
  firing alert are unique per project. Traces, spans, online scores and
  budgets, and drift monitors and windows have the project at the front of
  their primary keys. The schema change is an expand (a nullable column with a
  database default, so existing rows are backfilled without a table rewrite)
  then a contract (backfill stragglers, make the column required, drop the
  default, add foreign keys, widen keys, add per-project listing indexes).
  Downgrading is refused while other projects exist. On SQLite, migrations now
  run with foreign key enforcement off and check every reference before
  committing, so rebuilding a referenced table cannot cascade.
- **Scoped sessions** (`src/evalkit/db/scoped.py`): every session carries one
  project. Every ORM read, update and delete is filtered to it, including
  joins, aliases, subqueries and relationship loads. Every insert writes it.
  Writing into, moving to or deleting from another project is refused. A
  session without a project, or a Core statement on a project table, cannot
  touch the table. `ALL_PROJECTS` is the explicit scope for operator processes
  that work across projects. `make_session_factory` gives the default project,
  so a deployment that never creates a project behaves as before. Trace
  ingestion on PostgreSQL, the one raw-SQL writer, writes the session's project
  into every copied row.
- **Project selection**: `evalkit project create SLUG` and `evalkit project
  list`; every other command works in `--project`, else `EVALKIT_PROJECT`, else
  `default`. API requests choose their project with the `Evalkit-Project`
  header (404 for an unknown project), and `GET /v1/projects` lists them. The
  tracing SDK sends `EVALKIT_PROJECT` or `configure(project=...)` as that
  header. Sessions take their project from `using(project)`, which tasks and
  threads inherit; the API server's sessions refuse to open outside a project.
  Workers serve every project: queued runs execute in their own project, online
  scoring claims spans of every project and spends each project's own budget,
  drift monitors run per project, silences quiet only their project's alerts,
  and alert notifications name their project. Drift metrics gain a `project`
  label. Cache sweeps always cover every project.
- **Users, roles and API keys** (migration 0028, `src/evalkit/accounts.py`,
  `src/evalkit/authz.py`): people (shared across projects, named by email)
  and service accounts (one project's, for CI), memberships with the roles
  `viewer`, `editor` and `admin`, and API keys `ek_<id>_<secret>` stored as the
  SHA-256 of the secret. Keys belong to one user in one project, expire (90
  days by default, a year at most), can be capped at a lower role, and stop when
  revoked, when their user is disabled or leaves the project. Every route needs
  one permission from a single table, checked by one dependency; the app refuses
  to start if a route is missing from the table or the table names a route that
  does not exist. A request with a key works in the key's project; a header
  naming another project is 403 `permission_denied`, a new error code. New
  endpoints `GET /v1/me`, `/v1/members`, `/v1/service-accounts` and `/v1/keys`,
  and commands `evalkit user`, `member`, `service-account` and `key`. Operator
  tokens (`EVALKIT_API_TOKENS`) keep full access to every project;
  `EVALKIT_REQUIRE_AUTH=1` requires a key on a server without them.
- **Sign-in with OpenID Connect** (migration 0029, `src/evalkit/oidc.py`,
  `EVALKIT_OIDC_FILE`): `GET /auth/login` and `/auth/callback` run the
  authorization code flow with PKCE, a one-time `state` bound to the browser
  and a `nonce`; ID tokens are verified against the provider's JWKS (cached,
  refetched on rotation at most once a minute) with PyJWT, asymmetric
  algorithms only. A provider's subject is linked to a user, and a first
  sign-in with a verified email links to a person already known. `[[oidc.roles]]`
  maps groups (any dotted claim) to roles in projects, synced at every sign-in.
  Server-side sessions (`es_<id>_<secret>` cookie, stored hashed) work in the
  request's project with the user's role there, expire after 12 hours or 2
  idle, end at `POST /auth/logout` or when the user is disabled, and need
  evalkit's own `Origin` for writes. Adds `pyjwt[crypto]`.
- **Fixed: re-enabling a user brought their sessions back** (#104).
  `evalkit user disable` refused a user's session cookies but left the
  sessions open, so `evalkit user enable` revived every one of them. Disabling
  now revokes the user's open sessions in the same transaction (and the audit
  entry counts them); enabling restores keys only.
- **Run budgets** (migration 0030, `src/evalkit/budget.py`): a monthly limit
  for all of a project's runs and a per-run limit (`evalkit budget set
  --monthly USD --per-run USD`, `PUT /v1/budget`, admin only), and a run's own
  `[options] budget_usd`. Every model call a run makes reserves its most
  possible cost in a cost ledger first and is sent only if it fits; it is
  settled at what it cost. A refused call pauses the run as `paused_budget`
  (cases in flight are saved, the rest given back, `evalkit run` exits 4),
  and the run resumes with `--resume` or `POST /v1/runs/{id}/resume` once the
  limit allows. Batches reserve their whole bound before submission. Under a
  limit, server-side fallbacks are off. `evalkit budget show`, `GET
  /v1/budget` and `GET /v1/runs/{id}/budget` report spend, reservations,
  calls and refusals; a new metric counts refusals.
- **Audit log** (migration 0031, `src/evalkit/audit.py`): every change made
  through the API (any request that is not a GET), at sign-in or sign-out, or
  with a CLI command writes an `audit_log` entry in the same transaction: the
  caller (operator, person or service account, and the key), how they came,
  the route or command, the request id, and per table the rows inserted,
  updated and deleted with the first 20 keys. Listeners on every session record
  the changes, so a new route or table is audited without code of its own. A
  run is audited when created, resumed or cancelled, not while it executes;
  worker loops are not audited. `GET /v1/audit` (every role, a new
  `audit:read` permission) and `evalkit audit` list a project's entries.
- **Per-project caches and blobs** (migration 0031): the response and
  embedding caches have the project at the front of their primary keys, so a
  second project's answer to the same call is stored instead of dropped, and
  sweeps delete by project and key. Blobs are written under
  `projects/<project>/sha256/` and collected per project against that
  project's entries; blobs from before projects are still read, copied into
  the reading project's space and collected once unreferenced. `evalkit cache
  scrub` checks every project's blobs.
- **Isolation checked route by route** (`tests/test_isolation.py`): an admin
  of one project calls every route with another project's ids and names and
  gets 404, empty listings, or new things in their own project only. The walk
  found three leaks, now fixed. `PUT /v1/members/{user_id}` added any user
  given by id to the project and returned their email; it now changes only a
  member's role and is 404 for anyone else. `POST /v1/keys` for a user of
  another project was 412, which told the caller the id existed; it is now 404
  (and `evalkit key create` exits 2). `GET /v1/projects` listed every project
  to every caller; a user now sees only the projects they are a member of.
- **Race tests for run budgets** (`tests/test_run_budget_races.py`, and on
  PostgreSQL `tests/e2e/test_run_budget_postgres.py`): 16 workers on one
  month row, and 16 runs executing at once under a monthly limit. The role
  matrix now also covers service-account keys, keys capped at a lower role
  and signed-in browsers.
- **Teams end to end against a real identity provider**
  (`tests/e2e/test_teams_e2e.py`): Keycloak in a container, `evalkit serve`
  on PostgreSQL and a priced fake model server. Three people sign in through
  Keycloak's login form into two projects (one whose roles follow groups, one
  managed in evalkit). The test covers replayed and stolen callbacks, the
  Origin check, an admin's role changes, a group removed at the provider, a
  key outliving sign-out and dying with the membership, a disabled user's
  session, a 40-case run paused by the monthly budget and resumed with no case
  paid twice, and each project's audit log. It found that re-enabling a user
  revived their sessions (#104, fixed above).

### Web console (#31)

- **Console foundation** (`src/evalkit/console`): `evalkit serve` serves a
  web console at `/console`, rendered on the server from Jinja2 templates
  (a new dependency, for autoescaping) and working without JavaScript. It
  lists the caller's projects with their role, and `/console/p/<project>`
  shows a project's datasets, runs, prompts, annotation queues and traces
  as counts, and what the caller's role allows. A project the caller cannot
  see is 404, as in the API; errors under `/console` are HTML pages.
- htmx 2.0.11 is vendored unmodified (`static/htmx-2.0.11.min.js`, with its
  licence), pinned by SHA-384, served with Subresource Integrity and cached
  by digest; only the listed static files are served.
- Every console response has a strict Content Security Policy (nothing
  inline, no `eval`, no framing, forms to evalkit only), `nosniff`, a
  same-origin referrer and opener policy, and pages are `no-store`.
- Changes need a CSRF token (an HMAC of the session cookie, or of a console
  cookie before sign-in) and evalkit's own origin by `Origin` and Fetch
  Metadata. The console uses OIDC sessions: no session sends the browser to
  sign in and back (htmx requests get `HX-Redirect`), and its sign-out
  revokes the session and is audited. Console pages have their permissions
  in `authz.CONSOLE_ROUTES`, checked against the app at start-up like the
  API's.
- **Runs and comparisons in the console** (`console/runs.py`): a runs list
  filtered by label and status; a run's page with its metrics, their 95%
  intervals as server-side SVG charts (`console/charts.py`) and its cases,
  filtered to those below full marks or errors; and a comparison page with
  the gate's verdict per metric and per slice, difference intervals drawn
  against zero, and the cases that moved, biggest drop first, each with a
  word diff of the two outputs (`console/diffs.py`, bounded so a huge or
  repetitive output cannot slow a page). All three need `runs:read`, as the
  API does, and work without JavaScript and at phone width.
- **Datasets, labelling and draft review in the console**
  (`console/datasets.py`, `console/labels.py`, `console/drafts.py`): a
  datasets list; a dataset's versions with parents, notes and change
  counts; a version's cases filtered by id, split and tag; and a diff of any
  two versions, counted and listed a page at a time, field by field with
  word diffs of changed text. Annotation queues with their agreement
  (Krippendorff's alpha and each annotator's match rate), items by status
  and adjudication of disputed items; and a labelling workspace with
  numbered label buttons and keyboard shortcuts (`1`-`9`, `s` to skip, `n`
  for a note) that labels and claims the next item in one request and can
  change the last label. Generated and promoted drafts reviewed in bulk:
  approve or reject the ticked drafts, or approve every pending one.
  Changes are form POSTs with the CSRF and origin checks, answered with a
  redirect, and audited with the new `via` value `console`; each page needs
  the same permission as its API route.
- `console.js`, the console's own small script for the keyboard shortcuts
  and "select all", served with Subresource Integrity; every page still
  works without it. htmx now swaps error pages in as well, so a refused
  form shows its reason in place.
- `annotation.held`, `annotation.claimable` and `annotation.labelled_by`
  read an annotator's held item, how many items they could claim, and how
  many they have labelled, without claiming anything.
- **Traces, drift and promotion in the console** (`console/traces.py`,
  `console/drift.py`): trace search by service, id or root span name,
  errors and time window, or span search with a promotion filter, showing
  each span's online scores; a trace's spans as a tree with waterfall bars
  (parent links that are missing or form cycles cannot hide a span), and a
  span's stored input, output, messages, attributes, events, redactions and
  scores. Each drift monitor's windows drawn as server-side SVG line charts
  (the watched statistic, and the CUSUM against `h`) with a table of the
  same windows, its alerts, and links from every window and alert to the
  spans behind it. Promotion from a search, a trace or a span: a preview of
  the redacted, deduplicated drafts, then drafts stored for review, as
  `POST /v1/promotions` does. A new permission, `traces:read`, granted to
  every role, covers the trace and drift pages; promoting needs
  `generations:review`. `promote.scan_spans` and `promote.span_scores`
  are the promotion scan and score lookup without a promotion spec.
- **The playground in the console** (`console/playground.py`): edit a
  registry prompt's system prompt and template, starting from the version a
  label (by default `production`) points at, and run the edit on a sample of
  at most 50 cases next to that version. Settings (target, scorers, dataset
  version, options) come from a run that used the prompt; the sample is a
  seeded random draw, a draw from the cases that run scored below full
  marks, or listed case ids. A trial is two ordinary queued runs, so they are
  cached, budgeted, audited and open in the comparison view. The trial page
  shows both outputs per case side by side with word diffs, means per metric
  and a diff of the edit; progress streams as server-sent events
  (`/events`) and the page reloads when both runs finish, or works by
  reloading without JavaScript. Promotion pushes the edit as a new version
  and can move the label by compare-and-set from the version the trial ran
  against. A trial against a label that has moved since the page was shown
  is refused, and what was typed is kept.
- **Browser tests for the console** (`tests/console`): every page at 1440
  and 390 px in Playwright's Chromium, with an axe-core check (WCAG 2.2 A and
  AA, best practices), no sideways scrolling, and no console error, policy
  violation or failed request; the labelling keys and a live playground trial
  are driven in the browser. CI installs Chromium. Fixed what they found:
  sideways-scrolling tables are now labelled, keyboard-focusable regions,
  and case blocks use the right heading level.
- **The console end to end** (`examples/console`): `demo.sh` seeds a
  project (the `support` prompt in the registry, a production run and a
  cheaper model's run on 120 questions against a standard-library fake, a
  review queue, and 10,000 replayed booking conversations that make a drift
  monitor fire) and `walkthrough.py` drives Playwright's Chromium through
  it: browsing a run and its comparison with JavaScript off, labelling ten
  answers by keyboard and by button, following the drift alert to the
  failed bookings and promoting them to an approved dataset version, and
  promoting a playground edit as version 2 of the prompt. A new production
  run then passes the gate. CI runs it as the "Console demo" step;
  `tests/console/test_walkthrough.py` runs the same journeys, except drift,
  in the test suite.
- Run configs can list cases: `[filter] cases = [...]` (at most 1,000, each
  once) selects only those, together with `split` and `tags`; a listed case
  the dataset version does not have is refused when the run is created.

### Developer workflow (#32, in progress)

- `@evalkit/client` in `sdk/typescript`, with no runtime dependencies:
  - A client generated from the API's OpenAPI document by
    `python -m evalkit.tsgen`, with one method per operation and an interface
    per request body. A test keeps the committed client in step with the API.
  - A `fetch` transport with a typed error class per API error code, and a
    timeout per attempt.
  - Retries with capped, jittered backoff and `Retry-After`. A POST or PATCH
    is never repeated when it may already have been applied.
  - `uploadDataset` and `waitForRun`.
- Node tracing (`@evalkit/client/tracing`). Spans follow `AsyncLocalStorage`
  through `await` and `Promise.all`, and are sent as batched, gzipped
  OTLP/JSON with the Python SDK's encoding, sampling rule and environment
  variables, behind a bounded queue that drops rather than blocks.
- `gate()` and the `evalkit-gate` command. They compare a candidate (a run
  id, a label, or a run started from a JSON config) with a baseline on the
  server and exit 0, 1 or 2. They write a Markdown job summary on GitHub
  Actions.
- The API's operation ids are now its handlers' names. Dataset upload and the
  OTLP receiver declare their request bodies in `/openapi.json`.
- CI builds, type-checks, tests and audits the TypeScript package.
- A pytest plugin, registered through the `pytest11` entry point.
  `pytest --evalkit CONFIG` collects every case a run config selects as a
  test item (`CONFIG::CASE_ID`). Tags become markers and keywords, so `-m`
  and `-k` choose the cases that are run, and the run is created for just
  those. The config runs once, as an ordinary stored run. A case passes when
  the target answered and each gated scorer's mean over its samples reaches
  the threshold (0.5, or `--evalkit-threshold [NAME=]V`). A failing case
  shows its reasons, input, expected value and output.
  `--evalkit-failing-cases xfail` reports such cases as expected failures.
  Scores go into JUnit XML as properties.
  - With `--evalkit-baseline [LABEL=]RUN`, each run is compared with its
    baseline after the last test, as `evalkit gate` does. The session exits 1
    on a regression, and 3 when the runs cannot be compared.
  - Configs and the baseline can also be set in the ini file
    (`evalkit_configs`, `evalkit_baseline`, `evalkit_failing_cases`).
  - `assert_score` and `score` grade one output with a model-free scorer
    inside any test. `assert_no_regression` gates two stored runs.
  - The plugin module imports only the standard library and pytest, so a
    session without `--evalkit` does not load the rest of evalkit.
