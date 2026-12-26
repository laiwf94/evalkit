"""Prometheus metrics. A private registry keeps /metrics to what evalkit defines."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry(auto_describe=True)

HTTP_REQUESTS = Counter(
    "evalkit_http_requests_total",
    "HTTP requests by route and status.",
    ["method", "route", "status"],
    registry=REGISTRY,
)
HTTP_LATENCY = Histogram(
    "evalkit_http_request_duration_seconds",
    "HTTP request latency by route.",
    ["route"],
    registry=REGISTRY,
)
RUNS_ACTIVE = Gauge("evalkit_runs_active", "Runs executing in this process.", registry=REGISTRY)
RUNS_FINISHED = Counter(
    "evalkit_runs_finished_total",
    "Runs that stopped, by final status.",
    ["status"],
    registry=REGISTRY,
)
CASES = Counter(
    "evalkit_cases_total",
    "Cases finished, by outcome (ok, error) and source (target, cache, batch).",
    ["status", "source"],
    registry=REGISTRY,
)
RESULTS_REFUSED = Counter(
    "evalkit_results_refused_total",
    "Results not saved because another process had taken the case over (its lease expired).",
    registry=REGISTRY,
)
TARGET_ATTEMPTS = Counter(
    "evalkit_target_attempts_total",
    "Calls made to targets, including retries.",
    ["provider"],
    registry=REGISTRY,
)
TOKENS = Counter(
    "evalkit_tokens_total",
    "Tokens billed by kind (input, output, cache_read, cache_write) for targets and judges.",
    ["kind"],
    registry=REGISTRY,
)
COST = Counter("evalkit_cost_usd_total", "Spend in US dollars.", ["role"], registry=REGISTRY)
RATE_LIMIT_REFUNDS = Counter(
    "evalkit_rate_limit_refunds_total",
    "Reserved rate-limit slots handed back unused (caller cancelled, or a cool-down began).",
    registry=REGISTRY,
)
WORKER_RUNS = Gauge(
    "evalkit_worker_runs", "Runs this worker daemon holds a slot on.", registry=REGISTRY
)
RUNS_CANCELLED = Counter(
    "evalkit_runs_cancelled_total",
    "Cancellations requested through the API or the CLI.",
    registry=REGISTRY,
)
CACHE_SWEPT = Counter(
    "evalkit_cache_swept_total",
    "Response cache entries deleted by a sweep (too old, or over the size limit).",
    registry=REGISTRY,
)
BLOBS_COLLECTED = Counter(
    "evalkit_blobs_collected_total",
    "Unreferenced blobs deleted by garbage collection.",
    registry=REGISTRY,
)
BLOB_FAILURES = Counter(
    "evalkit_blob_failures_total",
    "Blob store problems: write (output cached inline), unreachable (read later), "
    "unusable (missing or corrupt blob; entry dropped).",
    ["reason"],
    registry=REGISTRY,
)
SPANS = Counter(
    "evalkit_spans_total",
    "Ingested spans by outcome: stored, duplicate, sampled_out or rejected.",
    ["outcome"],
    registry=REGISTRY,
)
ONLINE_QUEUED = Counter(
    "evalkit_online_queued_total",
    "Spans queued for online evaluators as they were stored (one per evaluator).",
    registry=REGISTRY,
)
ONLINE_SCORES = Counter(
    "evalkit_online_scores_total",
    "Spans scored by online evaluators, by outcome: scored, unscorable, over_budget, failed, "
    "or refused (another worker had taken the span over).",
    ["evaluator", "outcome"],
    registry=REGISTRY,
)
ONLINE_LAG = Histogram(
    "evalkit_online_lag_seconds",
    "Time from a span being stored to its online score being saved.",
    ["evaluator"],
    buckets=(1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800, 3600, 4 * 3600, 86400),
    registry=REGISTRY,
)
ONLINE_BACKLOG = Gauge(
    "evalkit_online_backlog",
    "Spans queued or being scored for an online evaluator.",
    ["evaluator"],
    registry=REGISTRY,
)
ONLINE_OLDEST = Gauge(
    "evalkit_online_oldest_pending_seconds",
    "Age of the oldest span still waiting for an online evaluator.",
    ["evaluator"],
    registry=REGISTRY,
)
ONLINE_COST = Counter(
    "evalkit_online_cost_usd_total",
    "Spend of online evaluators' model calls in US dollars.",
    ["evaluator"],
    registry=REGISTRY,
)
ONLINE_REFUSED = Counter(
    "evalkit_online_budget_refusals_total",
    "Online judge calls not made because the evaluator's daily budget could not cover them.",
    ["evaluator"],
    registry=REGISTRY,
)
RUN_BUDGET_REFUSALS = Counter(
    "evalkit_run_budget_refusals_total",
    "Run model calls not made because a project's monthly or a run's budget could not cover them.",
    ["scope"],
    registry=REGISTRY,
)
DRIFT_WINDOWS = Counter(
    "evalkit_drift_windows_total",
    "Windows a drift monitor has processed, by the detector's state after each: learning, ok, "
    "alarm or skipped (too few samples).",
    ["project", "monitor", "status"],
    registry=REGISTRY,
)
DRIFT_CUSUM = Gauge(
    "evalkit_drift_cusum",
    "A drift monitor's one-sided CUSUM statistics after its latest window (side: hi or lo).",
    ["project", "monitor", "side"],
    registry=REGISTRY,
)
DRIFT_Z = Gauge(
    "evalkit_drift_z",
    "The standardised deviation of a drift monitor's latest window from its baseline.",
    ["project", "monitor"],
    registry=REGISTRY,
)
ALERTS = Counter(
    "evalkit_alerts_total",
    "Alerts raised (firing) and resolved, by monitor.",
    ["monitor", "event"],
    registry=REGISTRY,
)
ALERT_DELIVERIES = Counter(
    "evalkit_alert_deliveries_total",
    "Webhook delivery attempts by outcome: delivered, retry, failed, silenced, or refused "
    "(another dispatcher had taken the delivery over).",
    ["webhook", "outcome"],
    registry=REGISTRY,
)
