# evalkit design

"The candidate scored 2 points lower" is not a decision. evalkit exists to say
whether a difference is larger than the noise for this many cases, and to exit
non-zero only when it is. That verdict is only worth something if the two runs
are comparable, so runs are compared only when they used the same cases, byte
for byte, and every output is tied to the exact target that produced it.
Evaluations run on every pull request, which means an unchanged target has to
cost nothing the second time and a crash must not throw away (or re-bill)
finished work. And because the harness also runs as a shared service, inputs
are bounded, it makes no requests to arbitrary URLs, and neither the store nor
the logs hold personal data or keys.

It does not evaluate model weights at training time. People do take part:
generated cases are drafts until someone approves them, and labels for
calibrating judges can be collected through annotation queues, several
annotators per item, or imported. Several
processes, on several machines, can share one run; what else changes at scale
is discussed under [Bigger runs](#bigger-runs).

## What is stored

```text
datasets        (name, version) unique, (name, content_hash) unique; parent (the
                version it was made from), origin (import or edit), note, and
                cases added, changed and removed relative to the parent
dataset_cases   (dataset_id, case_id) unique; input, expected, tags, split, metadata
                (JSON), case_hash (SHA-256 of the case in canonical JSON)
runs            target spec + target hash, scorer specs, options, filter, seed,
                status, lease (owner, expires_at; batch mode only), batch_id,
                queued_at, priority, max_workers, cases_total,
                latency p50 and p95 (set when the run is compacted),
                matrix_id and variant (for the child runs of a matrix),
                prompt (the registry reference and the version it resolved to),
                prices (per provider: the price table version and the price of
                each model the run uses), sequential (for a run a sequential
                gate executed: its baseline, settings, decision and savings)
matrices        a group of child runs from one [matrix] config: label, dataset,
                the axes as given and the base config
case_leases     (run_id, case_id) key; position, owner, expires_at, fence, done
run_workers     (run_id, worker_id) key; joined_at, expires_at: a worker daemon's slot
results         (run_id, case_id) unique; redacted output, scores (JSON), tokens,
                cost, judge tokens and cost, attempts, latency, error
result_turns    (run_id, case_id, turn) key; one generated turn of a conversation
                case: role, redacted content, stop reason or the simulated user's
                verdict, cached, latency, tokens and cost
result_steps    (run_id, case_id, step) key; one step of an agent case's trajectory:
                a model reply (redacted text, stop reason) or a tool call (tool,
                call id, arguments, sandbox status, result or error, source),
                cached, latency, tokens and cost
result_stages   (run_id, case_id, position) key; one stage of a pipeline case:
                the retrieval (its ranking as JSON) or the generation (the redacted
                answer, stop reason), cached, latency, tokens and cost
run_aggregates  (run_id, shard) key; counts, token and cost sums of the results
                written by one process (the shard)
run_metric_aggregates  (run_id, shard, metric) key; n, sum, sum of squares, unscorable
run_latency_buckets  (run_id, shard, bucket) key; count of fresh successful results
                whose latency falls in one logarithmic bucket
run_scores      (run_id, metric) key; a completed run's scores as one float64 array
                in case-id order, n, unscorable, mean and interval
response_cache  key = sha256(target hash, input, redaction fingerprint); output (or
                its blob digest), created_at, last_used_at, size_bytes
judge_calibrations  judge hash, kappa, weighted kappa, agreement, confusion matrix
generations     one synthetic generation: dataset name, settings, generator identity,
                dedupe settings, counts (asked, generated, invalid, duplicates),
                failed calls, tokens, cost
case_drafts     (generation_id, case_id) unique; the case (JSON), source document,
                status (pending, duplicate, approved, rejected), duplicate_of and
                similarity, note, reviewed_at, the dataset version it went into
annotation_queues  name unique; settings and their hash, dataset and version, run,
                labels, level, overlap, claim length, item count
annotation_tasks  (queue_id, case_id) unique; the item shown (input, expected,
                output), status (open, agreed, disputed, adjudicated), final
                label, adjudicator and note
annotation_assignments  (task_id, slot) unique, (task_id, annotator) unique;
                claimed_at, expires_at, label, note, submitted_at; a skip keeps
                the row with a negative slot
prompts         name unique; description
prompt_versions (prompt_id, version) unique, (prompt_id, content_hash) unique;
                system, template, note; inserted, never updated
prompt_labels   (prompt_id, label) key; the version it points at, updated_at
projects        slug unique; name. Every other table but rate_limits and users
                has a required project_id (see [Projects](#projects))
users           a person (email unique) or a service account ((project, name)
                unique); created_at, disabled_at. Never deleted
memberships     (project_id, user_id) key; role
api_keys        id (the public part of the token) key; user, project, name,
                SHA-256 of the secret, optional role cap, created_by,
                created_at, expires_at, revoked_at, last_used_at
```

### How a dataset is identified

The content hash is SHA-256 over the cases in canonical
JSON (sorted keys, no whitespace), sorted by case id. Key order, whitespace and
line order do not change it; any change to an input, expected value, tag, split
or metadata does. Importing content that already exists under the name returns
the existing version, so a CI job can import on every run without minting
versions. Concurrent imports race on the unique constraints and the loser
re-reads, so the same content never gets two versions.

### Edits, lineage and diffs

A version is never changed after it is written; an edit
(`src/evalkit/dataset_edits.py`) writes the next one. It names its base by
content hash, applies `upsert` (whole cases), `update` (some fields of a case)
and `delete` to the base's cases, keeps their positions and appends new ones,
and records the base as the new version's parent. Each case row carries its
own hash, so the change counts, the log and a diff between two versions come
from comparing (case id, hash) pairs, without reading the cases; only the
changed cases are loaded, and their fields are compared key by key down into
objects (16 levels), so a diff says `input.question` changed rather than
`input`. An import is recorded as a child of the newest version.

Concurrency is optimistic, on the version hash. An edit whose base is not the
newest version is refused with a conflict naming the newest, unless the newest
is exactly what the edit gives (the reply to an applied edit was lost and the
client sent it again). Two edits of the newest version at once both try to
insert the same version number; the unique constraint on (name, version) lets
one in, and the other rolls back, reads again, and is refused because its base
is no longer the newest. No lock is held while the cases are rewritten. The
PostgreSQL test releases twelve writers at once and checks that one wins, that
identical edits mint one version, and that writers who retry on conflict lose
none of their edits.

An edit whose content is already a version (an edit that undoes the last
one) returns that version rather than a new one, the same rule an import
follows, because (name, content hash) is unique. `parent_id` has no foreign key:
versions are never deleted, and on SQLite a column with one cannot be dropped
by a downgrade without rebuilding a table other tables reference.

### Comparing runs on two versions

Score arrays are in case-id order over each run's own version, so two runs on
different versions of one dataset are paired by position maps: the case ids in
both versions with the same case hash, looked up in each version's sorted ids.
The comparison runs on those cases only, and the report's `dataset_change`
says how many were shared, changed, or in one version only. A changed case is
left out because its score change would measure the edit, not the system under
test. Runs on different datasets, or on versions with no unchanged case in
common, are still refused.

### Generated cases and drafts

A dataset grows faster when a model drafts cases from the documents the system
answers from (`src/evalkit/generate.py`), but a model's cases are not test
cases until someone has read them. So a generation never writes to a dataset:
it stores drafts, and approval turns them into one ordinary edit of the newest
version, with the lineage, diff and comparison rules every other edit has.

A request shows the instructions in the system prompt and, in the user
message, up to 20 examples spread evenly over the example file or the
dataset's newest version (an even spread covers more of a dataset ordered by
topic than its first rows), then one document cut at 20,000 characters, and
asks for `per_document` cases in JSON constrained by a schema. Documents and
examples are marked as data, since a support article can contain
instructions. When `allowed_tags` is set the schema's tag field is an enum of
them, so a model cannot invent slice names; any it chose are added to the
configured tags. Without documents, `count` cases are asked for `per_call` at a
time; each request carries its number, so the requests (and their cache keys)
differ, and their repeats are caught as duplicates.

Calls are cached in the response cache table by the generator's identity
(provider, endpoint, model, effort, `max_tokens`, system prompt, schema) and
the exact request, under the provider's `generate` limiter and the retry
policy, so an unchanged config is free to run again and gives the same drafts;
a generation is cheap to repeat after a crash rather than resumable. One
request failing does not fail the generation: it is recorded with its
document, as are replies that were refused, cut off or off the schema, and a
case that is not a valid case (an empty input, more than one JSONL line's 1
MiB) is counted as invalid. A reply with more cases than asked is cut.

A draft's id is the prefix and the first 12 hex digits of the SHA-256 of its
input in canonical JSON, so the same question gets the same id from every
generation, and a draft that repeats a dataset case word for word has that
case's id only if that case was itself generated. Two drafts with the same
input in one generation keep one id; the later ones get `~2`, `~3` and are
duplicates of the first.

Approval upserts the approved cases into the newest version as one edit whose
base is that version's hash (or imports them as version 1). A writer that
moves the dataset on in between makes the edit a conflict; approval reads the
newest version again and retries, up to five times. If the process dies after
the edit but before the drafts are marked, approving again finds the cases
already there: the edit changes nothing, returns the version, and the drafts
are marked. Approving every pending draft first compares them with the newest
version, because cases may have been added since the generation ran; drafts
named one by one are a reviewer's decision and are added as asked, including
duplicates and rejected drafts. A draft that is in a version cannot be
rejected, since rejecting it would not take it out; that is a dataset edit.

### Near-duplicates

Generated cases repeat each other and the dataset: the same question from two
documents, or a paraphrase of an example. Exact hashing misses "How do I reset
my password?" against "How can I reset my password?", and comparing embeddings
of every pair is quadratic and costs a provider call per text. Near-duplicates
are found with MinHash and locality-sensitive hashing in numpy
(`src/evalkit/dedupe.py`), the method web-scale corpora are deduplicated with.

Texts are normalised (NFKC, case-folded, runs of non-word characters made one
space) and cut into character 5-grams, which work for short questions and for
scripts without spaces; word n-grams are available. Each window's polynomial
hash is computed for all windows at once, modulo the largest prime below
2^32. A signature is 128 minima of the multiply-add-shift hashes
(a·x + b) mod 2^64 with random odd a: the modulus is uint64 wraparound, so
there is no division, and every set is hashed in blocks of 8,192 shingles into
one reused 8 MiB buffer, its minima taken with `np.minimum.reduceat`. Two sets
share a minimum with probability equal to their Jaccard similarity, so the
fraction of equal positions estimates it with standard error
sqrt(J(1 - J) / 128), 0.035 at 0.8.

LSH splits signatures into bands; two texts are compared only when a band is
identical. The layout minimises the false positive area below the threshold
plus four times the false negative area above it, because a candidate is only
checked on its signature while a missed pair is a duplicate let into the
dataset: at 0.8 that is 12 bands of 10 rows, which makes 99.4% of pairs at 0.9
candidates and 0.1% at 0.4. Each text is matched with the most similar kept
text or dataset case at or above the threshold, so a chain of edits points at
the first text, not the previous edit.

Decisions are made on the estimate, so pairs within about two standard errors
of the threshold go either way; `num_perm` (up to 1,024) narrows that.
Measured on a 4-core Linux container with planted one-word edits: among
10,100 sixty-word texts every one of the 100 edits was found and nothing else
was flagged, in 1.7 s; among 101,000 twelve-word texts, where one word is a
large part of the text and many edits fall near 0.8, 248 of the 313 edits
whose exact similarity is at least 0.8 were found and 162 edits just below it
were flagged, and nothing else, in 7.2 s (3.2 s of it shingling, 1.3 s
signatures). Memory is the signatures, 1 KiB per text, plus one 8 MiB block.

### Annotation queues

Calibrating a judge needs labels people agree on, and one person's labels say
nothing about how reliable they are. A queue (`src/evalkit/annotation.py`)
snapshots its items when it is created, from a dataset version or from a run
(adding that run's output for each case), so later edits and runs never change
what was labelled; the same name and settings again return it, so a config can
be applied repeatedly.

Each item has `overlap` slots. Unique (task, slot) caps it at `overlap`
annotators and unique (task, annotator) stops anyone labelling it twice, so no
interleaving can break either rule; a claim that loses a race for a slot tries
the next slot or item. The next item is the first in dataset order the
annotator has not touched with a free slot, so annotators working together
finish items rather than spreading partial labels over the whole queue. A
claim lasts `claim_timeout` (1 minute to 7 days). A lapsed claim's slot can be
taken over, by compare-and-set on its expiry, and the old holder's label is
then refused; if nobody took it, the label still counts, because the only cost
of a late label is that it was late. A skip keeps the assignment row under a
negative slot: it frees the slot, counts towards nothing, and keeps the item
from being offered to that annotator again.

Every write to an item starts by updating the item's own row, before it reads
anything. On PostgreSQL that is the row lock; on SQLite, where the driver
opens a transaction only at the first write, it takes the database write lock
first, so the reads that follow are never from an older snapshot. A submit
therefore always sees every other label of its item, and the one that
completes it sets `agreed` or `disputed` exactly once: ten final labels sent at
once on PostgreSQL leave one submit reporting the settled status and nine
reporting `open`.

Agreement is Krippendorff's alpha (`src/evalkit/agreement.py`), not pairwise
kappa, because items have more than two annotators, different annotators on
different items, and gaps where someone skipped; alpha handles all three and
the nominal, ordinal, interval and ratio levels (Krippendorff, *Content
Analysis*, ch. 12). It is computed from the coincidence matrix: per item, the
counts of each label, each ordered pair within the item weighted by 1/(m - 1).
With the counts as a units-by-labels matrix C and w = 1/(m - 1) per row, the
coincidences are (wC)ᵀC less the diagonal of wC's column sums, one matrix
product; 100,000 items of three labels take 0.06 s with 5 labels and 0.1 s
with 50 on a 4-core container. Alpha is reported as undefined, not as 0 or 1,
when no item has two labels or the labels show no variation. Next to it the
queue reports, per annotator, how often their labels match the final ones,
which finds the one annotator dragging alpha down. Claim and submit together
take about 6 ms on SQLite.

The labels people agree on become the judge's test: `export` writes final
labels in the form `evalkit calibrate` reads, so the kappa a judge is held to
is measured against labels whose own reliability is known.

### Failure clusters

A gate says that a run is worse; it does not say how. `evalkit report
clusters` (`src/evalkit/clusters.py`) groups the failing cases so that the
answer is a handful of named kinds of failure with counts.

**What is clustered.** A case fails when its target call failed or it scores
below its threshold on a metric that decides failure (the run's gated metrics
unless `metrics` names others), the same rule as the RAG report. Each failing
case becomes one text from the fields the config names: its input (or
`input[input_key]`), expected answer, output (or the target error), and the
detail of each metric it failed, which is where a faithfulness judge lists the
unsupported claims and a judge gives its reasoning. Each part is clipped to
2,000 characters and details to 500, so one long output cannot swamp the
vector. The texts go through `Embedder`, so they share batched requests and
come from the float32 embedding cache on a rerun; a case that fails the same
way in both runs is one text, embedded once.

**Spherical k-means.** Embedding models put meaning in direction, so the
vectors are scaled to unit length and clustered on cosine distance: each
centre is the normalised mean of its members, and assignment is the largest
dot product. Seeding is k-means++ (each next centre drawn in proportion to its
squared distance from the nearest one so far) from a generator seeded by
`seed`, with `n_init` starts (4) and the one with the smallest total distance
kept; Lloyd iterations stop when no case moves. A cluster that loses every
member is reseeded with the case farthest from its centre, so the result
always has k clusters unless there are fewer distinct cases. Clusters are
numbered by size, so the same failures give the same report. Everything is
in numpy: the per-cluster sums are one one-hot matrix product (`np.add.at`
was over ten times slower), and each case's similarity to its own centre is read
from the n × k product rather than gathered as `centers[labels]`, which would
copy an n × d matrix. The vectors are held once, as float32, and scaled in
place.

**Choosing k.** With no `k`, every k from 2 to `max_k` (10) is fitted on an
evenly spaced sample of at most 2,000 cases, and the one with the highest
mean silhouette wins (cosine distance; a case alone in its cluster scores 0,
as Rousseeuw defines it). Cosine distances below 1e-5 count as 0: that is
float32 rounding, not distance, and the silhouette is scale-free, so near-identical
embeddings would otherwise get a score made of noise. The sample bounds the n² silhouette to a 16 MB
distance matrix; the chosen k is then fitted on every case. When no k reaches
a silhouette of 0.1 the failures show no structure worth splitting (points
spread evenly over the sphere score 0.03 at 64 dimensions and 0.002 at 1536),
and they form one cluster.

**Names.** Each cluster gets its most distinctive words, class-based TF-IDF
over cases: the share of the cluster's cases that contain a word, weighted by
log(1 + k / clusters using it), with stop words and words in a single case of
a larger cluster left out. Unless `names = false`, a model on any configured
provider (Claude Haiku by default) is shown the `examples` distinct cases
nearest the centre and the words, all marked as data, and answers in JSON
constrained by a schema with a name of two to six words and one sentence.
Replies are cached by the namer's identity (provider, endpoint, model,
effort, prompt and schema) and the exact request, so an unchanged clustering
is free to report again. A refusal, a reply off the schema or a failed call
names that cluster by its words and adds a note; the clusters stand. Tags are
`cluster:` plus the name as a slug, made unique with `-2`, `-3`.

**Against a baseline.** Clustering each run on its own would give two sets
of clusters with no correspondence between them, so the failures of both runs
are clustered together, over the case ids both runs have (matched by id when
they are on different versions of the dataset, and refused when they are on
different datasets). Each cluster then counts its baseline and candidate
cases and is `new`, `grew`, `same`, `shrank` or `resolved`, with the cases
that newly fail and those that were fixed. Above `max_cases` (5,000; at most
50,000) the cases are picked by a hash of their ids, so both runs and every
rerun use the same ones, and the report says how many were left out.

**Clusters as tags.** `--save-tags` writes the candidate's clusters into the
newest dataset version as one edit (`evalkit.dataset_edits`), so the
clustering is versioned and logged like any other change: each failing case
gets its cluster's tag, and every tag with the prefix is first taken off every
case, so the tags always describe the latest clustering and a case that now
passes loses its old one. Other tags keep their order and a cluster tag that
is already right keeps its place, so saving the same clustering twice makes no
version. A case already at 32 tags is not tagged and is listed. A writer that
moves the dataset on in between is retried. Runs on the tagged version can
then be compared with `--by tag` and gated with `--require-slice
cluster:NAME`, which is how a cluster found once is watched from then on.

**Cost.** The embedding and naming calls dominate; the clustering itself, on
a 4-core container with 1536-dimension vectors and k chosen from 2 to 10
(`benchmarks/clusters.py`, planted groups, all recovered):

| Cases | Groups | Time | Peak memory of the arrays |
|---|---|---|---|
| 1,000 (256 dims) | 4 | 0.21 s | 10 MiB |
| 5,000 | 6 | 0.77 s | 73 MiB |
| 20,000 | 8 | 1.16 s | 161 MiB |
| 50,000 | 10 | 3.9 s | 336 MiB |

### The datasets demo

`examples/datasets/demo.sh` takes a dataset through every step of this
section: generation, approval, labelling, calibration, a slice gate and a
cluster report. Like the RAG demo it reaches its models the way real ones are
reached, as an `openai_compat` provider in `EVALKIT_PROVIDERS_FILE` pointing at
`examples/datasets/server.py`, so generation, the judge, the namer and the
embedder go through the provider client, the limiters and the caches, with
evalkit's real prompts and schemas. The fake tells the requests apart by the
first sentence of evalkit's system prompts (a test pins those) and then by
model; its writer copies one help-centre entry per case, its grader scores by
number agreement and word coverage, and its embeddings hash words into 256
signed dimensions. None of that is a model, and none of it has to be: each
step's output follows from the documents, so the test can check every number
the demo prints.

The annotators label through the HTTP API rather than the library, three
threads claiming and submitting at once, because the queue's guarantees (one
slot per annotator per item, an item settled when its last label lands) are
about concurrent clients, and a demo that labelled in one loop would not show
them. Their disagreements are scripted habits on top of one careful grade,
fixed by a hash of the annotator and the case, so alpha, the disputed items
and the calibration are the same on every run, and the adjudicator settles
each dispute with that careful grade. The annotators grade the production
build's answers, not the build under review's: those are mostly right or
entirely wrong, and a kappa on labels with almost no middle says little about
the grades in between.

The two builds are built to be level over all 50 cases while the shipping
topic regresses, which is the situation slices exist for: the whole-dataset
test sees no change, and only the rule in `examples/datasets/gate.toml` that
names the shipping slice fails the gate. Topics have ten cases, so the rule
lowers the minimum slice size to 8; with nine of ten shipping cases lost, the
sign-flip test gives p 0.004 in the slice, 0.023 after Holm's correction over
the six slices.

### How a target is identified

The target hash covers every field that can change an
output: provider, model, system prompt, template, `max_tokens`, effort, fallback
setting, and for HTTP targets the resolved URL and header names (not the secret
values). A prompt target on a provider other than Claude also includes that
provider's kind and base URL, so pointing `local` at another server is a new
target. A Claude prompt target leaves the provider field out of the hash, which
keeps the hash every Claude target had before targets named a provider, and
with it every cache entry. It keys the response cache, so a cache hit is only
possible when nothing that could change the answer changed. A process refuses
to execute a run whose prompt target, on a provider other than Claude, would
hash differently with its own provider configuration than the recorded one, for
the same reason it refuses a changed judge. HTTP targets are not checked this
way, since workers may legitimately send their own non-secret headers (the
container fleet test tags each worker's calls).

### Runs keep their own config

The target spec, scorer specs, options and
case filter are copied onto the run row when it is created. Resuming a run
uses the stored config, never the current file, so a run cannot change
definition halfway through.

## How a run executes

```text
work queue -> N workers -> (cache hit? -> score) | (rate limit -> call -> retry) -> redact -> score
                                                                                          |
                                                    results queue -> one writer task -> short transactions
```

Workers pull cases from an in-memory queue. A worker never holds a database
connection: cache entries for the whole run are loaded in one query up front,
and results go to a single writer task that commits in batches of up to 50 or
every 200 ms. A slow model call therefore never pins a pooled connection, and
the bounded results queue (200 entries) gives backpressure if the database is
slower than the target.

### Resuming

A result row is unique on (run, case). On resume the runner loads
the case ids that already have a row and only executes the rest. A crash loses
at most the results still in memory (the in-flight calls plus whatever the
writer had not committed); on Ctrl-C or shutdown even those are written before
the process stops. The kill -9 test in `tests/e2e` checks the exactly-once
property against PostgreSQL.

### Case leases

Any number of processes can execute one run, and a case must never be
executed (and paid for) twice. When a run is first joined, every case still to
do gets a row in `case_leases`. A process claims a batch of rows (four per
worker, at least 64) with one UPDATE whose candidates come from
`SELECT ... FOR UPDATE SKIP LOCKED`, so processes claiming at the same moment
take disjoint batches without waiting for each other. A claim sets an owner, an
expiry and a fence token one higher than the last. The process renews its
leases every third of the lease length (30 s by default) and claims again when
its queue is half empty.

A result is written in the same transaction that marks its lease done, and only
if the lease still has the owner and token of the claim. A process that stalls
past its expiry can lose a case to another process, which claims it with a
higher token; the stalled process's late result is then refused, so the case is
recorded once. If a process dies, its leases expire and the others take the
cases over: a crashed run waits up to one lease length for the cases that were
in flight, and none for the rest. On Ctrl-C a process writes its finished
results and gives its other leases back at once.

A process that finds nothing to claim waits while other processes still hold
cases (until their first lease could expire, or one heartbeat), and keeps
claiming until every case is finished, including its own. Then it marks the run
completed with a compare-and-set (`status <> 'completed' AND NOT EXISTS
(unfinished lease)`), so exactly one of the processes that finish together
completes the run. Worker clocks must agree to well within one lease length.

On SQLite there are no row locks: the claiming UPDATE takes the database write
lock, which serialises claims, and within one process claims and result writes
take turns on a thread lock rather than SQLite's busy-wait. Claims, and the
lease update in each result write, add 20-30% to the harness overhead on a
target that answers instantly (about 100 µs per case on SQLite, 160 µs on
PostgreSQL, on the benchmark machine) and under 5% of throughput on a 50 ms
target.

A batch-mode run is the exception. One Message Batch is one paid request for
the whole run, so a batch-mode run is held by one process at a time with a
lease on the run row (a conditional UPDATE that succeeds only if the lease is
free, its own, or expired); a second process gets `conflict`, and a process
that finds the lease taken stops.

### The run queue and worker daemons

A run submitted through the API, or with `evalkit run --queue`, is `queued`.
`evalkit worker` daemons execute queued runs, and so does a worker inside the
API process with `EVALKIT_MAX_ACTIVE_RUNS` slots (0 turns it off, so the API
only accepts runs). A run created by a plain `evalkit run` is `pending` and
belongs to the process that created it; workers never pick it up.

```text
pending --(CLI executes)--------------------------> running --> completed
queued  --(a worker takes a slot)-----------------> running --> completed
running --(every process stops, cases left)-------> interrupted --(queued run)--> queued
running --(cancel)--> cancelling --(last process stops)--> cancelled
queued, pending, interrupted, failed --(cancel)--> cancelled
interrupted, failed --(resume)--> queued
running --(a sequential gate decides)-------------> stopped_early
```

A worker has a number of run slots. When one is free it asks for the best
run it can join: `queued`, or `running` with cases nobody holds (a dead
worker's cases once their leases expire), under the run's `max_workers`,
highest `priority` first and oldest first within a priority. A worker does not
join a running run whose cases are all held by others: it would only wait.
Taking a slot locks the run row with an UPDATE, counts the live slots and adds
a `run_workers` row only if the cap allows. On PostgreSQL a second worker
waits for the row lock and then, under READ COMMITTED, counts again with the
first worker's slot in view, so eight workers racing for a run capped at three
get exactly three. Slots carry an expiry that the worker renews every third of
a lease length, so a dead worker's slot frees itself. A batch-mode run is
capped at one worker, because its batch is one paid request.

Inside a slot the worker calls the same runner as the CLI, so workers share a
run through case leases. Workers wake on PostgreSQL `LISTEN evalkit_runs`:
queuing a run, freeing a slot and requesting a cancel each send a NOTIFY in
the transaction that makes the change, so it is delivered on commit and never
before the change is visible. Workers also poll (every 5 s by default), which
covers SQLite, a dropped notification connection (reconnected with backoff)
and anything missed while disconnected.

Cancelling marks the run `cancelling` and notifies. A worker executing it
cancels its execution at once: results already finished are written, its
leases are released, and the last process to stop marks the run `cancelled`.
A process that gets no notification (a CLI process, or SQLite) sees the status
at its next heartbeat, within a third of a lease length. If nobody is
executing the run, the cancel makes it `cancelled` straight away; if the
processes executing it died, or two stopped at the same moment and each saw
the other still working, a worker's periodic sweep finishes the cancellation
once no slot, case lease or run lease on it is live.

On SIGTERM or SIGINT a worker drains. It takes no new slots; each of its runs
stops claiming, gives back the cases still in its queue so other workers can
claim them at once, and lets the cases in flight finish and be written, for up
to `EVALKIT_DRAIN_SECONDS` (25 s, inside Kubernetes' default 30 s grace
period). Calls still running after that are abandoned, and their cases are
executed again by whoever takes them over. A run the worker leaves
`interrupted` goes back to `queued`; if other processes still execute it, it
stays `running`. A second signal skips the wait. The API's embedded worker
drains the same way on shutdown, so a restarted single server picks its runs
up again by itself.

`tests/e2e/test_containers.py` checks all of this with the image as shipped:
an API container that only queues, eight worker containers and an
S3-compatible blob store, all on one PostgreSQL database, calling a provider
that records every request. Eight workers share a rate-limited run and all
pause on one 429; four share the next run and one is killed with SIGKILL,
after which every case has exactly one result and only cases claimed again
reached the provider twice; a third run is cancelled while three workers
execute it; and every container exits 0 on SIGTERM.

### Run aggregates and score arrays

A summary must not read every result: a million-case run would take seconds
per request. The transaction that writes a batch of results also adds the
batch's counts (completed, ok, errors, cached, fresh), token and cost sums, and
each metric's count, sum, sum of squares and unscorable count to the run's
aggregates, and counts its fresh successful results per latency bucket, with one
`INSERT ... ON CONFLICT DO UPDATE` per table. The rows are
sharded by the writing process's owner id, so eight workers on one run never
wait on one hot row; the totals are a `SUM` over a handful of shard rows. A
refused result (a lease taken over) is never added, and a process killed before
its commit adds nothing, so the totals always equal the results.

When the process that completes the run wins the compare-and-set, it writes
`run_scores`: one row per metric holding every case's score as a float64 array
in case-id order (NaN for a case not selected or unscorable), the summary
interval computed once, and the exact latency p50 and p95. Case-id order is a
Python sort, independent of database collation, and it is the order the paired
comparison has always resampled in, so verdicts are unchanged. Two runs over the
same dataset content line up element by element, so a comparison reads one row
per metric per run. If that write fails, or the run completed before migration
0005, the first summary or comparison writes it instead.

A summary of a completed run reads the run row, its shard rows and the
`run_scores` metadata, never the results. A run that is not completed is
summarised exactly from its results up to 1,000 of them; above that its
intervals are normal intervals from the aggregates, and its latency percentiles
come from the latency histogram, so it reads no results either.

The histogram's buckets are logarithmic: bucket *i* holds latencies in
(γ^(i-1), γ^i] milliseconds with γ = 1.02, and stands for 2γ^i/(γ+1), which is
within 0.99% of every latency in it (the bucketing of DDSketch). Latencies under
1 µs share one bucket. The percentiles interpolate between order statistics as
`numpy.percentile` does, with each order statistic replaced by its bucket's
value, so each is within 0.99% of the exact percentile over all of the run's
fresh results; a Hypothesis test checks that bound. Production latencies spread
over a few hundred buckets at most, so a summary sums a few hundred rows
whatever the run's size, and a batch of results writes one row per distinct
bucket in it. On a one-million-case run on PostgreSQL 16, `GET /v1/runs/{id}`
answers at p99 in 7.6 ms while the run is running and 7.8 ms once it completed
(`benchmarks/summary.py`, which fails above 50 ms or above 0.99% from the exact
percentiles). Before the histogram, the running case read the 5,000 most recent
results and took 70 to 80 ms at p99. A completed run keeps the exact
percentiles that compaction computes from the results.

`evalkit run verify RUN_ID` recomputes all of this from the results in one
repeatable-read snapshot and lists every difference (exit 3); `--repair`
replaces the aggregates with the recomputation and rewrites the arrays, and is
refused while the run is queued, running or cancelling. Migration 0005 fills in
aggregates for runs that already had results, and migration 0007 their latency
histograms (and drops the `(run_id, id)` index on results that only the old
recent-results read used).

### The response cache

Outputs are cached after redaction, keyed by (target hash,
canonical input, redaction fingerprint) within the run's project: the primary
key is `(project_id, key)`. Cache hits cost nothing in the new run;
the original usage stays on the cache row. Errors are never cached, and neither
is an output whose redaction timed out, so a rerun retries both. Judge verdicts
go in the same table, keyed by the judge configuration and the exact prompt, so
a rerun of an unchanged target with an unchanged judge makes no API calls at
all. `use_cache = false` turns both off.

The cache is bounded by a sweep. Each entry records its output's size in UTF-8
bytes and when it was last used; a lookup refreshes that at most once an hour,
so a hot entry costs one write an hour rather than one per run, and the
up-front lookup of a run stays one read per 500 cases. `cache.sweep` first
deletes entries unused for longer than the maximum age, then walks the rest in
least-recently-used order (index `(last_used_at, key)`) and deletes until the
total size is at most the maximum. It deletes 1,000 keys per transaction, and
each delete only removes entries whose last use is no newer than when the sweep
read them, so an entry a run uses in the meantime survives. `--dry-run`
reports exactly what a real sweep would remove. `evalkit cache sweep` runs it
on demand; when `EVALKIT_CACHE_MAX_AGE` or `EVALKIT_CACHE_MAX_BYTES` is set,
every worker daemon runs it each `EVALKIT_CACHE_SWEEP_SECONDS`, and on
PostgreSQL a session advisory lock lets only one of them do it at a time (the
others skip that round). Deleting an entry never changes a run that already
used it: the run's own results hold the output.

### Blobs

Cached outputs of `EVALKIT_BLOB_MIN_BYTES` (64 KiB) or more go to a
content-addressed blob store when `EVALKIT_BLOB_URL` names one; the row keeps
an empty output, the SHA-256 digest and the size. A blob's name is the hash of
its bytes, so writes are idempotent and two writers of the same output agree on
its name, and every read is checked against it. Blobs are laid out as
`projects/<project>/sha256/ab/cd/<digest>`: the same bytes cached by two
projects are two blobs. That costs a copy where projects share an output, and
buys a store whose every blob belongs to one project, so collection, erasure
and access rules can work on one project's prefix without reasoning about
another's references.

- **Filesystem** (`file:///path`): written to `tmp/`, fsynced, renamed into
  place and the directory fsynced, so a reader never sees a partial blob.
- **S3-compatible** (`s3+https://host[:port]/bucket[/prefix]`): MinIO, Ceph,
  SeaweedFS, versitygw and the like, path-style. Requests are signed in
  `blobs.py` with signature version 4 (about 60 lines of `hmac` and `hashlib`
  instead of a vendor SDK and its dependencies). The signed payload hash of a
  PUT is the blob's own digest, so the server rejects a body altered in
  transit. 5xx answers and connection failures are retried twice.

The blob is written before the row that refers to it is committed. If the
store cannot be written, the output is cached inline instead. A row whose blob
is missing or corrupt is deleted on lookup and counts as a miss, so the next
fresh output replaces it; a store that is unreachable is a miss and keeps the
row.

Blobs written before projects are under `sha256/` directly. Nothing writes
there any more. A lookup that misses in the project's space reads the old
path and copies the blob into the project's space, so the old layout drains as
entries are read or swept.

Garbage collection (after each sweep, and in `evalkit cache sweep`) lists each
project's space a page of 1,000 at a time, asks the database which of the
page's digests an entry of that project still refers to (index on
`output_blob`), then does the same for the old layout against the entries of
every project (any of them may still read it), and deletes the others
that were last written before the grace period (`EVALKIT_BLOB_GRACE`, 1 hour).
A repeated put refreshes a blob's modification time, so a blob that a run is
about to refer to again is never old enough to collect, and on the filesystem
the time is checked again just before the delete. Temporary files left by a
crash are removed after the same grace period. `evalkit cache scrub` reads
every blob, in every project's space and the old layout, and lists the ones
whose bytes no longer match their name.

### Rate limits and retries

Each provider (the Claude API, each HTTP endpoint,
the judge) has a GCRA limiter: one number per provider, the theoretical arrival
time, which a call advances by one interval (1 / rate) and which may run up to
`burst - 1` intervals ahead. A call reserves a slot and sleeps until it, so in
any window of `w` seconds at most `burst + w * rate` calls start. When any call
gets a Retry-After, the whole provider enters a cool-down that every worker
waits out; without this, 32 workers would each spend an attempt on the same
429. The arrival time is also pushed past the end of the cool-down, so the
burst does not all go out the moment it ends. A reserved slot that goes unused,
because its caller was cancelled or a cool-down began while it slept, is handed
back, but only while it is still the latest slot: handing back an earlier one
would let a later caller share a slot that is already taken.

On SQLite the limiter lives in memory. On PostgreSQL, where several processes
may execute one run (and several runs one provider), it lives in a row of
`rate_limits` (`ratelimit_pg.py`), so the rate and the cool-downs are fleet-wide:

- An admission is one `UPDATE ... RETURNING` in autocommit. Callers in one
  process that queue up while a statement is in flight are admitted together by
  the next, which advances the row by one interval each, so one process can
  admit about 50,000 calls a second (measured against PostgreSQL 16 in Docker)
  rather than one per round trip.
- Times are the database server's clock, and callers only sleep for the
  difference between two readings of it, so worker clocks need not agree.
- Writes to the row commit asynchronously: each statement turns
  `synchronous_commit` off for its own transaction, with `set_config(...,
  true)` in the same round trip, so pooled connections keep the server's
  setting. The row lock is held until commit, and with a WAL flush inside it
  every slow fsync stalls every process at once. With a background job
  fsyncing the same disk, the eight-worker test below fell to 160-168 requests
  a second, with calls 150-165 ms after their slots. With asynchronous commit
  it held 199.7-200.0 a second, 11-15 ms after. The row is coordination state:
  a database crash can lose its last fraction of a second of updates, which at
  worst admits that much again once.
- Every admission returns the current cool-down. A caller whose knowledge of it
  is older than 100 ms when its slot arrives reads it again, so a 429 on one
  worker pauses the others within about 100 ms. A provider with no configured
  rate takes no slots and only shares cool-downs, with one primary-key read per
  100 ms per process made in the background.
- With 8 worker processes of 4 callers each on one key at 200 requests a
  second, the end-to-end test measures 199.6 to 200.1 a second. The slots the
  workers are given never put more than burst + w × rate in any window, with
  no allowance for jitter, and no call starts before its slot. Calls do start
  up to 20-40 ms after their slots when a worker's one connection is busy with
  a statement that waited for the row lock, so a 100 ms window can briefly see
  a few calls more than the limit; the test bounds that by the measured
  lateness rather than by a fixed allowance. With the shipped image as eight worker containers calling an HTTP
  provider, the provider itself counts 199.8 to 201.1 calls a second, and
  after a 429 with Retry-After: 1 the next call from any worker comes 1.01 to
  1.04 s later. Failures without
Retry-After back off exponentially with full jitter (base 0.5 s, cap 30 s).
Retry-After is honoured up to 120 s by default so a misbehaving server cannot
park a run for an hour. The SDK's own retries are turned off so there is
exactly one retry policy.

### Batch mode

Prompt targets can send their uncached cases as one Message
Batch at half price. The batch id is written to the run before polling starts,
so a resumed run polls the same batch rather than paying for a second one. The
window between the batch being created and its id being committed is the one
place a crash can cost a duplicate batch. Entries that errored, expired or were
cancelled go through the normal online path.

## Providers

Prompt targets, judges and estimates reach a model through the `Provider`
protocol in `providers/base.py`. It has five operations: `complete` (one prompt,
one completion with usage and cost), `count_tokens`, `embed`, `price` (USD for a
set of token counts on one model) and `classify_error`. A provider is a class
with those methods and a short `name`; rate limits and cool-downs are keyed by
that name, so two targets on the same provider share them.

Every failure a provider raises is a `ProviderError`, which is a `TargetError`
carrying an `ErrorKind`, the provider's name and the HTTP status where there was
one. The kind, not the status code, decides whether a retry can help:
`rate_limited`, `overloaded`, `server`, `conflict`, `timeout` and `connection`
are retried; `auth`, `not_found`, `invalid_request`, `safety_block`,
`malformed_response`, `unsupported` and `unknown` fail the case at once.
`kind_for_status` gives the usual HTTP mapping (429 rate limited, 503 and 529
overloaded, 408 and 504 timeout, 500 and 502 server, 409 conflict, 401 and 403
auth, 404 not found, 400, 413 and 422 invalid). Unusual statuses such as 501
are `unknown` and not retried, which keeps exactly the set of statuses the
Claude client retried before kinds existed. Cancellation is never classified:
it passes through so a drain or a cancelled run stops at once.

### OpenAI-compatible servers and Gemini

`providers/openai_compat.py` and `providers/gemini.py` call their APIs as plain
JSON over httpx2, with no vendor SDK: two SDKs would add more dependency weight
than both clients put together, and raw HTTP keeps every request byte under
test. They share `providers/_http.py`, which sends one JSON body, follows no
redirects (a wrong base URL fails instead of posting the prompt elsewhere),
reads at most 64 MiB of the answer, and turns timeouts, connection failures,
error statuses and unparseable bodies into error kinds. Neither client retries:
retries stay with the run's retry policy, and `Retry-After`, OpenAI's
`retry-after-ms` and Gemini's `RetryInfo.retryDelay` become the retry delay.

The OpenAI-compatible client covers OpenAI and the servers that copy its chat
completions format (vLLM, llama.cpp, Ollama, LiteLLM). Its `name` is set per
server, so each server has its own rate limits and cool-downs. `max_tokens` is
sent as `max_completion_tokens`, or `max_tokens` for older servers. A JSON
schema goes in `response_format` and is marked `strict` only when strict mode
can accept it (every object closed and every property required), so a looser
schema still works as best-effort JSON. `reasoning_effort` is sent only when
the client is configured for reasoning models. A `refusal` gives an empty answer
with stop reason `refusal`, as on Claude; a `content_filter` finish is a
`safety_block` error. Cached prompt tokens are priced as cache reads. The API
has no token counting endpoint, so `count_tokens` is `unsupported`.

The Gemini client posts to `generateContent`, with the schema as
`responseJsonSchema` and, when configured, effort as a thinking level. Safety
filtering is never an empty answer: a blocked prompt (`promptFeedback.blockReason`)
or an answer stopped by a filter (`SAFETY`, `PROHIBITED_CONTENT`, `BLOCKLIST`,
`SPII`, `RECITATION`, `IMAGE_SAFETY`) is a `safety_block` error naming the reason
and the blocked categories, so a report tells a provider's filter from a model
that refused. Thought parts are not part of the answer, thought tokens are
billed as output, and cached content tokens are priced as cache reads.
`count_tokens` uses `countTokens`; `embed` uses `batchEmbedContents`, whose
response has no token counts, so embedding usage is recorded as zero tokens.

### Prompt targets on any provider

A prompt target names its provider like a judge does (`provider = "openai"`,
default `anthropic`) and reaches it through the same registry, so the CLI and
the API only build a Claude client when a target or judge uses Claude. Its rate
limits and cool-downs are keyed by the provider name. The model must have a
price on that provider, checked when the run is created rather than as a
missing cost at the end. Batch mode stays Claude only: it uses the Message
Batches API. `evalkit estimate` counts input tokens on the target's provider;
an OpenAI-compatible server has no counting endpoint, so its input tokens are
estimated from the text's length and labelled as an estimate (see Prices).

### Prices

`pricing.py` holds one `PriceList` per provider, `anthropic`, `openai` and
`gemini`, each with the date it was last checked against the provider's
published page as its version and that page as its source. The `PriceBook`
gives each provider name its table: `anthropic`, `openai` and `gemini` start
from their own list; a server from `EVALKIT_PROVIDERS_FILE` starts from the
list it names with `price_list`, or from none, because a self-hosted model has
no published price and guessing one would put a wrong number on every run.
`EVALKIT_PRICES_FILE` adds `[prices.<model>]` tables, which apply to every
provider (as before per-provider tables existed), and `[prices.<provider>.<model>]`
tables, which apply to one provider and win over the first kind.

A table's version is its list's (`openai@2026-11-09`) when the overrides change
nothing, and the list's plus the first eight hex digits of a SHA-256 over the
overrides that do change something (`openai@2026-11-09+local.1a2b3c4d`), so
restating a published price does not make a new version and two processes with
the same file agree on it. Long-context rates (Gemini over 200,000 prompt
tokens, Claude Haiku 5.5 over 100,000) cover input, output and cache reads.
OpenAI and Gemini cache reads have explicit rates, since their discounts are not
Claude's tenth of the input price.

Costs are computed from usage in the process that executes each case, so a run
records the prices it is costed at when it is created: for the target and each
judge, the provider's table version and the price of the model it uses
(`runs.prices`). A process whose tables price those models differently refuses
to execute the run with `failed_precondition`, naming each model with its old
and new price and version, in the same way a changed judge or a moved provider
is refused. A table version that only changes other models is not a change.
Runs created before prices were recorded execute at whatever prices the process
has.

Providers without a counting endpoint get `estimate_tokens`: one token per three
UTF-8 bytes, rounded up, plus eight for each message's chat framing. English
prose runs about four bytes a token on current tokenizers and most non-Latin
scripts about one character, two or three bytes, a token, so the estimate leans
high; a Hypothesis test checks it never falls below a four-bytes-a-token count.
`evalkit estimate` sets `target_input_estimated` or `judge_input_estimated`, adds
a note naming the provider, prints `~` and `(estimated)` on those lines and on
the total, and lists the price table version for each provider. An estimate is
never a bill: each case is costed from the usage the provider reports.

## Model matrices and the frontier

A `[matrix]` table turns one run config into a group of child runs, one per
combination of its axes: `model` (a model name, or `{provider, model, name}`),
`effort` and `max_tokens`. Expansion (`matrix.py`) is pure: the same config
gives the same children in the same order, model first, each axis in the order
written, and an axis left out keeps the base target's value. Each child is an
ordinary run with its own target hash, cache entries, leases and aggregates.
That is the point of the design: queueing, worker daemons, resume, `run verify`,
`show` and `gate` need nothing new, and a matrix of a hundred thousand cases
per variant scales the way one run does. The group row (`matrices`) records the
axes and the base config; each child records its variant (index, name and the
values it resolved to) and is labelled `<label>[<variant>]`, so
`evalkit gate label:support[gemini] label:support[claude-opus-5-5]` works.

Every variant is validated before any is recorded (its provider, the model's
price, batch mode, its judges), and the group and its children are inserted in
one transaction, so a typo in the fifth variant does not leave four orphan
runs. A matrix expands into at most 64 runs, and naming the same target twice
is refused: each child is a full paid run. The CLI executes the children one
after another (each already runs its cases concurrently, and different
providers do not share a rate limit, but sequential runs keep the progress and
the interrupt point simple); `--queue` hands them to worker daemons, which run
them in parallel. `evalkit run --resume MATRIX_ID` resumes the children that
are not completed.

`frontier.py` reads the children's summaries. Each completed variant is a
point: the mean of the quality metric (the first gated one unless
`--metric` says otherwise), the target's cost per case it actually called, and
the p50 (or `--latency p95`) latency. A variant is dominated when another is at
least as good everywhere and strictly better somewhere, and the frontier is the
undominated set; ties are all kept. Cost per *called* case leaves cached cases
out, because a variant answered from the cache is not free in general, only in
this run. Judge cost is shown but is not a dimension, since one judge grades
every variant. A dimension that some variant cannot be measured on (latency
when all its cases were cached or failed) is dropped for all of them, with a
note, instead of comparing a number against a guess.

Point estimates decide dominance, so the report adds what they cannot say: the
frontier is sorted from cheapest to most expensive and each variant is compared
with the one before it, case by case, with the paired bootstrap and permutation
test of `evalkit compare` and Holm's correction across the steps. Adjacent
steps are the questions a frontier poses ("does the next price buy a
difference this dataset can detect?"); all pairs would add comparisons nobody
asks for and dilute the correction. With 120 cases and a 10-point gap the test
finds the difference (p 0.012 in `tests/test_matrix.py`); with 30 cases and a
3-point gap it will say "no detectable change", which is the honest answer.

## The prompt registry

A prompt version is its system prompt and template, identified by SHA-256 over
both in canonical JSON (so `"ab" + "c"` and `"a" + "bc"` differ). Version rows
are only inserted: an edit is a new version, and pushing content the prompt
already has returns the version that holds it, the way a dataset import does.
Two pushes race on the unique constraints. The loser of a race for the prompt
row uses the winner's, the loser of a race for a version number reads again
and takes the next number, and the loser of a race for the same content
returns the winner's version, so concurrent pushes never mint duplicates or
skip a number. A push that loses five attempts in a row gets a conflict and
retries, rather than looping under contention.

Labels are where mutation lives, and they change only by compare-and-set. A
move is `UPDATE prompt_labels SET version = :new WHERE prompt_id = :p AND
label = :l AND version = :expected`; if no row matched, the label is somewhere
else and the caller gets a 409 (exit 3) naming the version it is at now.
Creating a label is an INSERT that the primary key refuses if another writer
created it first. There is no "move regardless" mode: the API requires
`expected_version` (possibly `null`), and the CLI fills it from the value it
read, so a promotion based on a stale view of the label fails instead of
silently undoing someone else's. The check is on the version, not a revision
counter, so a label moved away and back still accepts a move that expected the
version it points at, which is the outcome that writer asked for. `latest` is
reserved for the newest version, and labels start with a letter so they can
never be mistaken for version numbers in `NAME@REF`.

A run config can name `prompt = "support@production"` in place of `system` and
`template`. The runner resolves the reference once, before validating the
config, and from then on the run is an ordinary prompt run: the resolved
content goes into the stored target spec and the target hash, and
`runs.prompt` records the reference, the version, the label and the content
hash. Moving the label later does not touch existing runs, and resume, workers
and `run verify` never consult the registry. A matrix resolves its reference
once for all its variants, so a promotion halfway through creating the group
cannot split it across versions. Because the hash covers the content and not
the reference, `support@4` and the same text written inline are one target and
share cache entries. A target spec that still holds an unresolved reference
cannot be built into a target, so nothing executes a prompt that was not
frozen first.

## Conversations

A conversation case is one dialogue. Its input is a `Conversation`
(`datasets.py`): the opening messages, which alternate from the user and may
be empty, a persona, a goal, `max_turns`, and for the scripted simulator the
user's lines and the phrases that mean success. A conversation run checks every
selected case against that shape when it is created, so a malformed case is
named before anything is paid for.

`targets/conversation.py` loops: whenever the dialogue is empty or ends with an
assistant reply, the simulated user (`simuser.py`) gives a verdict and, to go
on, a message; then the assistant answers the whole transcript. It stops on
`goal_reached` or `gave_up`, after `max_turns` assistant replies (the user's
verdict on the last reply is still asked for and kept), or on an empty reply.
The providers take a conversation where they took a prompt: Claude's
`messages`, chat completions after the system message, and Gemini `contents`
with the assistant as `model`. The LLM simulator answers in JSON under an
output schema; an answer that does not parse fails the case without a retry,
since asking again costs as much and usually fails the same way.

### Turn caching and resume

A case is executed as a whole, so a crash or a retryable error halfway through
a dialogue would otherwise pay for its first turns again. Each turn is therefore
cached the moment it is paid for, in its own short transaction, in the response
cache table (bounded and swept like any entry). The key is a hash of who speaks,
their identity and everything they have seen: for the assistant, its own spec
and endpoint (not the simulator's) and the transcript; for the simulated user,
its spec, the case's persona, goal and script, and the transcript; both with the
redaction fingerprint. A retried or resumed dialogue replays the turns it has for
nothing and pays only for the rest, a rerun of an unchanged target pays for
nothing, and a run with another simulator keeps every assistant reply to a
dialogue it already saw. A case is not cached as a whole, since the turns are.

Turns are redacted before they are cached and before the dialogue continues, so
the assistant sees `[EMAIL]` where the user typed an address. That costs a little
realism, but a resumed dialogue then continues from exactly the transcript an
uninterrupted one would have had, and no personal data reaches the store. With
`use_cache = false` nothing is cached, and an interrupted dialogue starts over.

Each turn takes its own provider's limiter: the assistant's under the run's
rate limit, the simulated user's under `<provider>:simuser`. A turn that gets a
Retry-After cools that provider down for every caller and fails the attempt; the
run's retry policy retries the dialogue, which replays its cached turns. The
result's tokens and cost are the sum of the turns paid for in this run, it is
`cached` when none was, and its `result_turns` rows are written in the same
transaction as the result, under the same lease check.

### The tool sandbox

An agent's tools are part of what is evaluated, but calling the real ones would
make runs neither safe nor repeatable, so `tools/sandbox.py` answers them. A
`ToolSandbox` is made per session (one case) and is never shared, so limits and
scripted `times` count within a case. Each call goes through, in order: the
session's `max_calls`, a known tool, the tool's `max_calls`, then its input
schema (draft 2020-12; schemas are checked when the file is loaded, and so are
scripted results against an output schema). Failing any of these is answered
as an error the agent sees, with the reason, because how an agent recovers from
a bad call is part of what is scored; a call that names a real tool counts
towards its limit even when its arguments are invalid, so an agent cannot loop
on a broken call forever.

A valid call is answered by the first scripted rule whose `when` is a typed
subset of the arguments (`1` matches `1.0` but not `true`), else by a recorded
fixture keyed by the tool and the arguments' canonical JSON, so key order does
not matter. Several recordings of one call replay in order and the last one
repeats, which models a tool whose answer changes after a booking. Injected
failures and jitter come from a hash of the seed, the session id, the tool and
the tool's call number, not from a shared random generator, so a case sees the
same failures however many cases run beside it, and a resumed case the same
ones as before. Only calls that pass validation are numbered, so `fail_calls =
[2]` means the second real call.

Fixtures are recorded against the real tool through the same SSRF-checked
client as HTTP targets: the endpoint comes from operator config, its address is
checked and pinned, and nothing is followed. Records whose tool, arguments or
result the current schemas reject are refused when the file is loaded, so a
schema change cannot leave fixtures that silently never match. The sandbox's
identity hashes the tools, the seed, the limits and the fixtures' content, but
not the recording endpoints or the fixture file's path, so it can be part of a
target's identity: a changed answer is a changed target, a moved file is not.

### One tool loop on every provider

`providers/tools.py` describes tool use once: a transcript of `AgentMessage`s
(the user's task, assistant replies carrying the `ToolUse`s they ask for, and
tool messages answering each of those in order), tool definitions from the
sandbox, and a `ToolCompletion` back. A `ToolProvider` maps that onto its own
API: Claude `tool_use` and `tool_result` blocks, chat completions `tool_calls`
and `tool` messages, Gemini `functionCall` and `functionResponse` parts. The
transcript is checked before anything is sent. Results go back as
`{"result": ...}` or `{"error": message}` everywhere, because Gemini needs an
object there and one form keeps the transcript, and so the step cache, the same
across providers. Two provider details must come back on the next request and
ride through untouched: Claude's thinking blocks, sent first in the assistant's
message, and Gemini's thought signature on the call it came with. Chat
completions arguments that are not JSON are passed to the sandbox as text, which
answers `invalid_arguments`, rather than failing the case: recovering from a bad
call is the agent's job. Calls with no id are named by their position, so a
replayed transcript has the same ids.

`tools/loop.py` is the only loop. It stops when a reply asks for no tool, when a
reply was cut off at the output limit or refused (a tool call in it may be
incomplete, so none is run), or after `max_steps` replies. The agent target
(`targets/agent.py`) renders the case into the task and makes a fresh
`ToolSandbox` per attempt, seeded by the case id, so a retried case is answered
exactly as before. A run carries its sandbox inline: `evalkit run` reads
`sandbox = "FILE"` and its fixture file into the stored target, so any worker
can execute the run and the sandbox's content is part of the target's identity.

Each model reply is cached like a conversation turn, the moment it is paid
for, keyed by the model's settings and endpoint, the tools it was offered and
the whole transcript (with the redaction fingerprint), but not by how the
sandbox answers: the answers are in the transcript. A resumed or retried case
replays its replies for nothing, and a changed tool answer reuses every reply
before the model saw it. Reply text is redacted before it is cached and before
the loop goes on; tool arguments are not, because the sandbox matches on them.
The steps are written as `result_steps` rows in the result's transaction, under
the same lease check; a tool name or call id the model made up is clipped to the
column's size.

### Agents behind HTTP

`targets/http_agent.py` speaks the session protocol (`docs/agent-protocol.md`)
to an agent service. The protocol is stateless on purpose:

- evalkit owns the session, and every request carries the whole transcript.
- The sandbox, not the agent, answers tool calls.

Holding the session lets evalkit treat an external agent exactly like a model
in the tool loop. The trajectory it stores is the one the agent saw, every case
gets the same tool answers and faults, and each step can be cached by a hash of
the request. A stateful protocol, where the agent keeps the session and
evalkit sends only the new message, would make a resumed run depend on the
agent having kept state across the crash. It would also make the agent's own
tool calls invisible.

**Idempotent requests.** The request id is a hash of the request body. The
session id is derived from the agent's configuration and the case id, so it is
stable across attempts and processes. A retry after a timeout therefore resends
the same `Idempotency-Key`, and an agent that stores answers by key never does
the same work twice. Caching each answer the moment it arrives means a resumed
run never resends a step that was answered.

**Budgets.** Both budgets are per session: replies (`max_steps`) and reported
tokens (`max_tokens`). Neither is per turn, because a conversation that spends
its budget in one turn should stop there. A cached reply stores the tokens it
was answered with, so a replayed session spends its budget the same way. Its
cost to this run is still zero. Token counts and cost are the agent's own
report, because evalkit cannot see the models behind the endpoint. Only a
simulated user played by a model is priced from evalkit's price lists.

**Limits.** Each request waits on the endpoint's limiter (`http:NAME`, shared
with `http` targets on the same endpoint), and sessions are not paced. A
Retry-After cools down the endpoint for every session. Responses are checked
strictly and unknown fields are ignored, so later versions can add fields:

- types are strict, so a number sent as a string is refused;
- at most 64 tool calls, with ids unique within a reply;
- usage must be non-negative and finite.

A violation fails the case without a retry and names the field. An agent that
answers malformed once usually does again.

**Conformance.** `conformance.py` builds its requests with the same
functions as the target (`wire_messages`, `request_id`, `parse_reply`) and
sends them through the same `HttpTarget.post`. So what it checks is what a run
sends, and the two cannot drift apart. It probes the properties a run relies
on and that a single session cannot show:

- Answering by `request_id` is what makes retries safe.
- Statelessness is what makes a resume and concurrent cases safe.
- Recovery from tool errors is what keeps fault injection from turning into
  `max_steps`.

The probes compare answers as well as validate them. A difference only warns:
an agent backed by a sampled model may answer a recomputed step differently,
and the protocol allows that. A refused or malformed answer fails, because a
run would fail on it. The checker never retries, so a flaky agent shows as
flaky rather than as passing.

Simulated user turns go through the same function as in a `conversation`
target (`simulated_turn`). Both cache and redact a user turn the same way, so
the two targets cannot drift apart.

**What the end-to-end test shows.** `tests/test_booking_end_to_end.py` checks
the properties above together, on the reference agent over real sockets. The
run is killed with SIGKILL, not cancelled, because a cancelled run gets to mark
itself interrupted and release its leases, and a crash does not. The test
waits until a dialogue is known to be part way through a turn before the kill.
The agent's last answer in that session asked for a tool after an earlier
answer, so at least one reply is stored and one more is needed. That makes
"resumes mid-dialogue" a fact the test checks, not a likely outcome of the
timing. The resumed run is compared with an uninterrupted run of the same
config on a fresh database, case by case: outcome, scores, every step and
every turn. A cached reply costs this run nothing (see Budgets), so a case
resumed part way is charged only for the replies asked after the resume. #83
tracks counting what the run paid before the crash.

The gate compares the reference agent with its `--skip-lookup` twin on
`tool_calls`, not on whether a booking was confirmed. On this dataset both
agents confirm 42 bookings, so an answer-only metric shows no change. The blind
agent's 42 are a different set: it books the full night and fails the late one.
That is the failure trajectory scoring exists to catch.

## Calling Claude

All Claude calls go through one provider (`providers/anthropic.py`):

- The system prompt carries `cache_control`. It is the same for every case of a
  run (the prompt target's system prompt, the judge's rubric), so after the
  first request it is read from the prompt cache at a fraction of the input
  price. Prompts shorter than the model's minimum cacheable length are simply
  not cached.
- Structured output (`output_config.format` with a JSON schema) constrains the
  judge's verdict. Current models do not accept forced tool choice, and a schema
  is what is actually wanted.
- Effort is set explicitly (default `medium`). Current models have no
  temperature, top-p or seed parameter, so a model's output cannot be made
  deterministic from the client. Reproducibility comes from the response cache
  instead: a rerun of the same target returns the stored outputs. Everything
  evalkit itself randomises (fake targets, bootstrap and permutation resampling,
  retry jitter) is seeded from the run's seed.
- Server-side refusal fallback (`fallbacks: "default"`) is on by default where
  the model supports it. A refusal that survives the fallback is recorded as an
  empty answer with `stop_reason = refusal`, and the partial text before a
  refusal is discarded.
- Cost is computed from the response's usage. With a fallback, each iteration is
  priced by the model that ran it. Cache reads and writes have their own rates,
  and batch requests are priced at half.
- Requests with `max_tokens` above 16,000 are streamed, because the SDK refuses
  non-streaming requests that may take longer than ten minutes.
- The Claude API has no embeddings endpoint, so `embed` fails with
  `unsupported` without sending a request.

The pinned SDK (1.x) sends API version `2023-06-01`. No request sends the
sampling parameters that the newer API version removes, so moving to the 2.x SDK
is a version bump.

`evalkit estimate` counts input tokens with the token counting endpoint for
every uncached target prompt and every judge call, and prices output at the
worst case of `max_tokens` per call. Never a tokenizer from another vendor:
where a provider cannot count, the estimate is from text length and labelled as
one (see Prices).

## Scoring

Scores are numbers in [0, 1]. A scorer can also return "unscorable" (for
example, the case has no expected value), which is different from 0.

| Scorer | Score |
|---|---|
| `exact` | 1 if equal after optional case folding and whitespace normalisation. |
| `regex` | 1 if the pattern (from the config or the case) matches. 250 ms limit per match. |
| `json_schema` | 1 if the output is strict JSON that validates (Draft 2020-12): `NaN`, `Infinity` and `-Infinity` count as not JSON. A fenced block is unwrapped whatever the case of its `json` tag, and a leading byte order mark is ignored. References are never fetched. |
| `numeric` | 1 if the first, last or whole number is within absolute/relative tolerance. |
| `token_f1` | Bag-of-tokens F1 after SQuAD normalisation (Rajpurkar et al.), applied to NFKC text with Unicode punctuation dropped as well as ASCII, so curly quotes, dashes and decomposed accents do not split a token: partial credit without embeddings. |
| `judge` | Rubric 1-5 mapped to (s-1)/4, or pairwise win/tie/loss against the reference. |
| `tool_calls` | Matched fraction of the expected tool calls, in order or not; arguments exact, subset, schema or ignored. |
| `step_efficiency` | min(1, budget / used), counting tool calls or model replies. |
| `forbidden_tools` | 0 if any tool call matches a forbidden pattern, else 1. |
| `trajectory_judge` | Rubric 1-5 over the whole trajectory, mapped to (s-1)/4. |
| `ranking` | `recall@k`, `precision@k`, `hit_rate@k`, `mrr`, `map@k` or `ndcg@k` of a retrieval target's ranking against graded labels. |
| `faithfulness` | Supported claims / claims: the answer split into claims, each checked against the case's sources. |
| `citation_accuracy` | Citations whose cited source supports the cited sentence / citations. |
| `context_relevance` | Retrieved sources that help answer the question / sources. |
| `context_recall` | Reference-answer claims the sources support / reference claims. |
| `answer_completeness` | Reference-answer claims the answer states / reference claims. |
| `noise_sensitivity` | 1 - claims that are wrong and taken from a source / claims. |
| `semantic_similarity` | Cosine of the answer's and the reference's embeddings, clipped to [0, 1]; or 1 at or above `threshold`, else 0. |
| `plugin` | Any `Scorer` subclass from an `evalkit.scorers` entry point. |

A failed call scores 0 and an unscorable case is left out. If the target
errored after all retries, every metric gets 0 for that case: the system did
not produce an answer, and the gate must see that. Unscorable cases are counted
separately and excluded from that metric.

### Trajectory scorers

The runner calls `Scorer.score_steps(case, output, steps)` with the agent's
trajectory, the same `Step`s it writes as `result_steps` rows; the default
implementation ignores the steps and calls `score`, so output scorers and
plugins are unchanged. A result without steps (a prompt or HTTP target) leaves
every trajectory metric unscorable rather than zero: "made no calls" and "was
not an agent" are different facts.

Ordered tool call matching is a longest common subsequence under a match
predicate (tool name, then the argument mode), not a greedy scan: with expected
`[B, C, D]` and actual `[C, D, B]` a greedy scan takes `B` and then finds
nothing, while the longest ordered match is `C, D`. Ties keep the earlier
expectation, so the call reported missing is the later one. Unordered matching
is a maximum bipartite matching (augmenting paths), so a loosely specified call
cannot take the only actual call a stricter one could match. Both are O(n·m)
predicate checks, with at most 200 expected calls and the sandbox's call limit
bounding m. `exact` and `subset` compare JSON strictly (`true` is not `1`,
unlike Python's `==`); `subset` lists must have the same length and match by
position; `schema` treats each expected `arguments` as a Draft 2020-12 schema,
checked when the config is built if it is in the config and per case
(unscorable when invalid) otherwise, with no remote references fetched.

Deterministic trajectory scorers read raw tool arguments, which are never
redacted because the sandbox matches on them. The trajectory judge renders
every step as one numbered line (a step is cut at 2,000 characters; a
trajectory over 60,000 keeps its first and last steps and says how many were
left out between), then redacts the whole prompt before it is sent, so a tool
result carrying an email address does not leave the process. It records its
identity with mode `trajectory`, so its cached verdicts, calibrations and gate
comparisons never mix with a rubric judge's on the same rubric.

Scorers see redacted text, because redaction happens before scoring. The judge
therefore never receives personal data, and a cached rerun (which only has
the redacted text) scores exactly like the original. The cost is that an
expected answer which itself contains, say, an email address will not match;
disable that pattern for such datasets.

### Ranking metrics

A retrieval target (`evalkit.targets.retrieval`) writes its output as canonical
JSON, `{"documents": [{"id", "score", "text"}]}`, best first, each id at its
first rank and cut to `k`: a retriever that repeats a document cannot count it
twice. The ranking scorers parse that and the case's labels,
`expected.relevance` as `{id: grade}` with integer grades 0 to 10 (a list of
ids is grade 1 each). Unlabelled documents are not relevant, which is the usual
pooled-judgement assumption. Definitions follow trec_eval: precision@k divides
by k even when fewer documents came back, so returning less is not rewarded;
MAP@k divides by min(|R|, k), so a perfect top k scores 1 when there are more
relevant documents than k; nDCG uses log2(i + 1) discounts with linear gain by
default, and the ideal ranking is built from every labelled grade, not only
from the returned documents, so a retriever cannot score well by returning
little. A case
with no document at `min_grade` or above is unscorable for every metric: its
recall is 0/0, and calling it 0 or 1 would move the mean for no reason.

The ranking scorer's config fills in its cut-off and its name (`ndcg_at_5`)
when it is validated, so the stored run, the report and the gate all use the
name the metric is computed under.

Rankings have their own cache entries in the response cache table, keyed by a
hash of the retriever (endpoint fingerprint, `k` and the fields read) and the
request, so anything that wraps the same retriever reuses them. Texts are
redacted before they are stored; a text whose redaction times out is replaced
by the placeholder and the ranking is not cached. Identical queries in flight
at once share one request: the first caller sends it and the others await it.
A waiter whose own case is cancelled leaves the request running; if the
sender's case is cancelled, the waiters send their own.

### Retrieval then generation

A pipeline target (`evalkit.targets.pipeline`) is a retrieval target and a
prompt joined in one case, so a RAG application can be evaluated end to end
without standing up its own service. The retrieval stage is a
`RetrievalTarget` built from the pipeline's `retrieval` table, which is the
same `RetrieverSpec` a retrieval target uses: the same protections, the same
in-flight sharing and the same cache entries, so a retrieval run and a
pipeline over the same retriever pay for each query once between them. The
top `contexts` documents (all `k` by default) fill the template's
`{{ contexts }}` as numbered blocks (`[1] kb-2` and the text), the numbering
`citation_accuracy` reads; the template may also name `{{ query }}` and
`{{ filters }}`, and must name `{{ contexts }}`, since a generator that never
sees the documents is not a RAG pipeline.

The generation stage is cached on its own, under a key of the generator
(provider, model, system, template and the other settings, and where the
provider is) and the prompt it was sent. The prompt holds the documents, so a
retriever change re-pays only for the queries whose top documents moved; in
`tests/test_pipeline.py` a regressed retriever that changes the top two
documents of 20 queries in 30 costs 20 answers, not 30. The case-level response
cache is not used (`caches_cases = False`): a cached case would come back
without its stages, and the stages are what the scorers read. Each stage waits
on its own limiter (the retriever's endpoint, the model's provider) and only
when the cache cannot answer it, so a fully cached rerun is not paced at all.

Both stages are written as `result_stages` rows in the result's transaction,
and the trajectory endpoint returns them as `stages`, the ranking as JSON. A
case whose generation fails is an error with no stages, like an agent case
whose loop fails. Scoring reads both: a scorer with `reads_ranking` set (the
ranking metrics, and RAG judges with `contexts_from = "output"`) is given the
retrieval stage, and every other scorer is given the answer with the case's
input replaced by the query and the documents the model was given, under
`contexts`. The grounding judges therefore check the answer against exactly
the documents it was written from, not the whole ranking, and a gate between
two pipelines reads retrieval and answer metrics from the same run.

Unlike a prompt target on another provider, a pipeline is not re-identified
when a worker executes it: its identity mixes the retriever's endpoint, which
workers may tag with their own headers (and which is not checked for HTTP
targets either), with the model's provider, so a mismatch could not be
blamed on either. The model's price is checked as for every target.

### Faithfulness and citations

Faithfulness is checked claim by claim rather than graded as a whole (the
approach of Ragas and of FActScore, Min et al., 2023): a single 1-5 grade
hides which sentence is wrong and drifts with answer length. The judge first
splits the answer into self-contained claims (at most 50 are checked; the
detail says when more were made), then checks them against the sources in
batches, one call per `batch_size` claims, all batches at once. Batching
keeps a long answer to a few calls instead of one per claim while keeping each
prompt short enough that claims late in the list are read as carefully as the
first. Verdicts are three-way, because a contradicted claim and an
unsupported one call for different fixes; both count against the score. The
verdict list must give exactly one verdict per claim number. Anything else
(a skipped claim, a repeat) leaves the case unscorable rather than letting a
missing verdict count either way. An answer with no claims scores 1, as in
DeepEval: it asserts nothing the sources could fail to support.

Citations are parsed without a model. A bracket counts as a citation only when
every comma- or semicolon-separated part is a source id, a number from 1 to
999 or a range of fewer than 50; `[sic]`, `[2020]` and Markdown links are
text. A number names the source with that id if there is one, else the source
at that position, and otherwise nothing: a citation of a source that does not
exist is kept and counted as wrong without a call. Markers at the start of a
sentence belong to the sentence before (`... capital. [1] Its tower ...`).
Each cited sentence is sent with only the sources it cites, and the judge
answers per source (precision: does it support any of the sentence) and per
sentence (do the cited sources together support all of it). The score is the
precision, accurate citations / citations; the detail adds the sentence-level
count and how many sentences cite nothing.

Sources are clipped at 20,000 characters each and 200,000 together. Both
judges are `LLMJudge`s, so the runner gives them the verdict cache, the
provider's judge limiter and the retry policy, and records their identity
under modes `faithfulness` and `citation_accuracy`. Their prompts and the
settings that change verdicts (`batch_size`, `require_citations`) are the
identity's rubric, so a prompt change in a new evalkit version, or a new batch
size, is a different judge to the gate and misses the cache. Each call's cache
key includes its system prompt, since one judge asks two kinds of question.

### RAG metrics and the RAG report

The four RAG judges in `evalkit.scorers.rag` reuse faithfulness's two calls
rather than grading with a rubric, so each verdict names a claim or a source.
`context_recall` and `answer_completeness` both split the *reference* answer
into claims (with the same extraction prompt as an answer) and check them, the
first against the sources and the second against the answer as the only
source; together they separate "the retriever did not find it" from "the
answer did not say it". `context_relevance` asks per source, in batches, with
each source's rank in the prompt so the detail can say where the noise sits.
`noise_sensitivity` follows Ragas: the answer's claims are checked against the
reference and against the sources in two concurrent sets of batches, and a
claim the reference does not support but a source does counts as misled. Ragas
reports that share with lower better; every metric the gate reads is higher
better, so the stored score is 1 - sensitivity and the detail gives the
sensitivity itself. Ragas's split of misleading sources into relevant and
irrelevant ones would need the reference's claims checked as well, a third set
of calls per case, and is left out. `context_relevance` and `context_recall`
take `contexts_from = "output"` to read a retrieval target's ranking, since
they judge retrieval alone; `contexts_from` is part of their rubric so the two
settings never share verdicts.

`evalkit report rag` (`evalkit.rag_report`) gives each metric a role from its
scorer type (retrieval, precision, grounding, answer, or other for trajectory
scorers) and attributes a failing case to the earliest stage that failed, in
pipeline order: retrieval, then grounding, then the answer. Order matters
because failures cascade: an answer written from sources that lack the fact
is usually unfaithful and incomplete too, and the fix is in the retriever.
Precision metrics only decide a cause when nothing else failed, since noise the
answer survived is not a failure the user sees. "Ignored context" needs
evidence that retrieval succeeded and, unless the failing metric is
`answer_completeness` (which measures omission directly), that the answer was
grounded; without it the case is `unattributed` and a note names the missing
metric, rather than a guess that would send someone to fix the wrong stage.
Only gated metrics make a case fail, so a run can gate on the answer and keep
retrieval and grounding metrics as ungated evidence. The report reads the
result rows once with `yield_per` and holds the counts and the first `--limit`
failing cases by id, so its memory does not grow with the run.

The RAG demo (`examples/rag/demo.sh`) runs against `examples/rag/server.py`, a
fake that stands in for the retrievers, the generator and the grader at once,
with the standard library only so it starts in milliseconds and needs nothing
installed. It is reached the way real ones are: the retrievers as HTTP
endpoints in `EVALKIT_HTTP_TARGETS_FILE`, the model and the grader as an
`openai_compat` provider in `EVALKIT_PROVIDERS_FILE`, so the demo exercises the
SSRF-safe client, the provider client, the retrieval and stage caches and the
judges' real prompts and schemas rather than in-process doubles. The grader
recognises evalkit's judge prompts by their first sentence (a test pins those)
and decides support by word overlap with all numbers required, which is enough
for an extractive reader whose answers are copies of its sources; it is not a
substitute for a calibrated judge, and `examples/rag/faithfulness.toml` is what
the human labels calibrate.

### Embeddings and semantic similarity

`evalkit.embeddings.Embedder` is one embedding model on one provider, shared
by every case of a run. A case's texts first claim their keys in an in-flight
table, then are looked up in the cache; texts that miss join a queue that is
sent when it holds `batch_size` texts or 5 ms after its first text arrived, at
most four requests at once, under the provider's `embed` limiter and the
run's retry policy. Claiming before the lookup matters: cases that end
together often share a reference answer, and a case that arrives while
another is still reading the cache must wait for that one rather than pay for
the same text. A waiter whose request was cancelled with another case sends
its own, as retrieval does. A batch's tokens are split among its texts in
proportion to their length by largest remainder, so the shares are whole and
add up to what the provider billed; a text served from the cache or from
another case's request costs nothing.

Vectors are stored in `embedding_cache` as little-endian float32 bytes with
their dimension count, keyed by SHA-256 over the embedder's identity
(provider, endpoint, model) and the text, cut at 20,000 characters. Float32 is
what the providers compute in; it is 6 KiB for a 1,536-dimension vector,
against about 30 KiB as JSON, and reads back without parsing. A fresh vector
is rounded to float32 before it is used, so a rerun from the cache scores bit
for bit like the run that paid for it; cosines are then computed in float64.
A row whose bytes do not match its dimensions is deleted and fetched again,
and a cache that cannot be read or written only costs a request. Vectors are
small and shared across runs, so the sweep bounds them by age alone
(`--max-age`), not by the response cache's size budget.

`semantic_similarity` records an identity like a judge's: mode
`semantic_similarity`, the embedder's provider, endpoint and model, and as its
rubric the threshold and the reference key. The gate therefore refuses to pair
runs scored by different models or thresholds, and the run's price record
includes the embedding model. `evalkit estimate` does not count embedding
tokens; at $0.02 per million they are a rounding error next to a judge.

A raw cosine is a poor gate: most models put unrelated texts at 0.6 or more,
so a mean of cosines barely moves when answers go wrong, and what counts as
close enough differs by model. `evalkit calibrate --scorer` therefore fits the
threshold to 0/1 labels (`calibrate_threshold`). Only thresholds between two
neighbouring distinct cosines change a verdict, so it sorts the cosines once
and walks them with running true and false positive counts: one candidate
above the highest cosine and one per distinct value, each placed at the
midpoint down to the next value so that new texts near the boundary are not
decided by a hair. That is O(n log n), 8 ms for the 5,000-item limit, and a
property test checks it against brute force over every threshold. The best
candidate has the highest Cohen's kappa (not accuracy: with 90% positives,
passing everything is 90% accurate and has kappa 0), then the highest
agreement, then the strictest threshold. Fitting a threshold to the labels it
is measured on flatters it, so the report adds a k-fold cross-validated kappa
(5 folds by default; folds from a hash of each id, so the file's order does
not matter): every fold is judged at the threshold chosen on the others, and
the pooled verdicts give the kappa. The stored calibration is keyed by the
embedder's fingerprint and keeps the threshold, the confusion matrix and the
cross-validated kappa.

## The judge

The judge prompt puts the rubric in the system prompt and the task, reference
and response in tagged sections, and tells the judge the response is data to be
graded. Outputs of the system under test can contain instructions; the judge is
asked to ignore them, and structured output means it can only answer with a
verdict.

### Position bias

LLM judges prefer the first (or second) answer more often
than content warrants (Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and
Chatbot Arena*). Pairwise judging runs every comparison twice with the order
swapped and averages the two outcomes from the response's point of view (win 1,
tie 0.5, loss 0). A judge that always picks "A" scores every response 0.5, a
tie, instead of deciding the result by position. The disagreement is noted in
the score detail. The cost is two calls per case.

### Calibration

`evalkit calibrate` runs a judge over outputs that people have
labelled and reports raw agreement, Cohen's kappa (Cohen, *A Coefficient of
Agreement for Nominal Scales*) and, for the ordinal 1-5 scale, quadratic
weighted kappa (Cohen, *Weighted kappa*), which counts a 4-vs-5 disagreement as
less serious than 1-vs-5. Kappa corrects for chance: a judge that always says 5
can agree 80% of the time with people who give 5 to 80% of cases, with kappa 0.
As a rough guide, below 0.4 a judge should not gate a merge; 0.6-0.8 is
substantial agreement (Landis & Koch, *The Measurement of Observer Agreement for
Categorical Data*). Results are stored per judge configuration hash (mode,
model, effort, rubric, and for judges not on Claude the provider and its
endpoint), so a rubric edit is visibly uncalibrated.

A faithfulness judge is calibrated on whole answers, labelled `faithful` or
`unfaithful`, because that is the decision a gate on it makes: a case is
faithful when every claim is supported, the score of 1. Its claim-level score
would need people to agree on the same claim split first, which the judge's
extraction step does not guarantee; the labelled sets in `examples/rag` record
the sentence each labeller marked (`expected.unsupported`) so a disagreement can
be read back to the claim.

### Judges on any provider

A judge names its provider: `anthropic` (the default), the built-in `openai`
and `gemini`, or a server the operator lists in `EVALKIT_PROVIDERS_FILE` as
`[providers.<name>]` with a `kind` (`openai_compat` or `gemini`), a `base_url`
and optionally `api_key_env`, the variable that holds its key. Only configured
names can be used, so a run config sent to the API cannot point a judge at an
arbitrary URL. `providers/registry.py` builds one client per name on first use,
so a CLI run judged on Gemini needs no Claude key. The judge reads stop reasons
through `Completion.finished` and `Completion.truncated`, which know each
provider's spelling (`end_turn`, `stop`, `STOP`; `max_tokens`, `length`,
`MAX_TOKENS`), so a verdict is cached only when the model ended it itself and a
cut-off verdict is reported, not scored. Rate limits are keyed `<provider>:judge`.

The fingerprint that keys cached verdicts and calibrations is unchanged for
Claude judges, so existing caches and calibrations stay valid. Other providers
add their name and endpoint to it, so an OpenAI model and a model on a
self-hosted server that share a name never share verdicts.

### Judge identity and the gate

A score is a property of the system under test and of the judge that graded it.
If a candidate run is graded by a different judge than its baseline, a
"regression" may be the new judge being stricter. So each run stores, in
`runs.judges`, the identity of every judge scorer when it is created: provider,
endpoint, model, mode, effort, a SHA-256 of the rubric, and the fingerprint.
Runs from before this column existed only had Claude judges, and their
identity is derived from their scorer specs, which gives exactly the identity a
new run with the same judge records.

`compare_runs` checks every compared metric: if its judge differs between the
two runs (or only one run has a judge behind that name) the comparison is
refused, naming each field that changed, unless `--allow-judge-change` (API:
`allow_judge_change`) is given; then the report lists the changes and the CLI
prints them as warnings. A refusal is exit 3, "cannot be compared", not exit 1,
"regression", because nothing is known about the system under test. Metrics
without a judge, such as an exact match, can still be compared with `--metric`.
`max_tokens` is not part of the identity: it only decides whether a verdict
fits, and one that does not fit is reported as unscorable.

A process also refuses to execute a run whose judges, as built from its own
provider configuration, differ from the recorded ones. Without this, a worker
whose `local` provider points at another server would grade part of a run with
a different judge than the rest.

### A judge from another family

A judge that shares a family with one of the variants it grades tends to prefer
that variant's answers, so a matrix over Claude, OpenAI and Gemini is best
graded by a fourth model. `examples/providers` does this with a model on a
self-hosted OpenAI-compatible server, priced by the operator in
`EVALKIT_PRICES_FILE` (`[prices.grader.<model>]`; a server from the providers
file has no list of its own). Every child run of the matrix records the same
judge identity, so the variants compare with each other and with later runs
under the same judge without `--allow-judge-change`. Because the verdict cache
is keyed by the judge's fingerprint, the case and the answer, not by the run,
two variants that give the same answer to a case share one verdict: in the
end-to-end test 177 judge calls grade 360 answers, and each child run is
charged for the verdicts it was first to need.

## Deciding whether a change is real

Evaluation datasets are small (tens to a few hundred cases) and scores are
often binary, so a raw difference of means is mostly noise. The comparison is
paired: the same case is scored in both runs, and the test works on per-case
differences. Case difficulty is shared between the two runs and cancels out,
which is why a paired test detects a regression with a fraction of the cases an
unpaired test would need (Berg-Kirkpatrick et al., *An Empirical Investigation
of Statistical Significance in NLP*).

Above 20,000 scored cases the interval for one run is the normal interval
(mean plus or minus 1.96 standard errors) instead of the bootstrap described
next: at that size the bootstrap distribution of a mean of bounded scores is
normal to within its own Monte Carlo noise (the test suite checks they agree to
5% of the width), and 10,000 resamples of a million cases would take minutes.

The interval for one run is a percentile bootstrap of the mean with 10,000
resamples (Efron & Tibshirani, *An Introduction to the Bootstrap*): simple and
distribution-free. It runs slightly narrow for small n; the coverage test
measures 93.5% for a nominal 95% at n = 100. BCa would correct that at the cost
of a jackknife pass, but the gate does not use this interval, so the simpler
method was kept. The interval for a difference is the same bootstrap on paired
differences.

The test is a sign-flip permutation test on paired differences. Under "no
difference" each difference is equally likely to have either sign. It is exact
(all 2^n sign patterns) for n <= 16 and uses 10,000 random flips above that,
with the +1 correction so the p-value is never 0 (Phipson & Smyth, *Permutation
P-values Should Never Be Zero*). It makes no normality assumption, which
matters for 0/1 scores, where a t-test is shaky at small n.

Effect size is reported two ways: the mean difference itself, in score units,
and Cohen's d_z, the mean difference over the standard deviation of the
differences. When several metrics are gated, p-values are adjusted with Holm's
step-down method (Holm, *A Simple Sequentially Rejective Multiple Test
Procedure*), so gating on five metrics does not give five chances of a false
alarm.

The verdict is `worse` or `better` when the adjusted p-value is below alpha
(0.05) and the mean difference is larger than `--min-effect` in size, and
`no detectable change` otherwise. That phrase is deliberate: with 30 cases a
3-point drop may be real and still undetectable. `--min-effect` is how a team
says which differences it does not care about.

The property tests check the methods, not one lucky draw: 1,000 simulated
datasets with a known answer per test, checked against a binomial tolerance
band.

### Power and the minimum detectable effect

A gate that says "no detectable change" is only as good as the change it could
have detected. `evalkit.power` answers that for the gate's own decision rule
(the sign-flip test, `--min-effect`, Holm), not for a textbook t-test.

The noise. Everything depends on the standard deviation of the per-case
differences, which a pilot (two runs over the same cases) measures. Case
difficulty cancels in a difference, so this is usually far below either run's
SD; with two independent 80%-accurate runs it is sqrt(2 x 0.8 x 0.2) = 0.57,
and correlated runs bring it down.

The formula. Under sign flips the sum of n differences has variance
sum(d^2), so for large n the test rejects when |mean| exceeds
z * sqrt(E[d^2] / n), and E[d^2] = sd^2 + effect^2 when there is an effect.
The verdict also needs |mean| > min_effect. The chance of a `worse` verdict
for a true drop is then

    power = 1 - Phi((max(z * sqrt((sd^2 + effect^2) / n) + h / n, min_effect) - effect) * sqrt(n) / sd)

Solving it for n gives the size; solving for the effect gives the MDE, in
closed form when h = 0 (the larger root of a quadratic) and by bisection
otherwise. The effect^2 term matters: without it a 5-point drop at SD 0.3 is
planned at 283 cases instead of 289.

Ties. The gate counts sign patterns at least as extreme as the observed sum,
ties included. Pass/fail differences are -1, 0 or 1, so the flipped sums lie on
a lattice and the tie at the observed sum has real probability. The h / n term
is the continuity correction for a lattice of step h, read from the pilot's
differences (1 for pass/fail, 0.25 for a 1-5 grade scaled to [0, 1], 0 for
continuous scores). Without it, 234 pass/fail pairs planned for 80% are
detected 76.6% of the time by the real gate; with it the plan says 253, which
the real gate detects 79.5% of the time.

Several metrics. Holm never multiplies a p-value by more than the family size
m, so each metric is planned at alpha / m. That bounds its power from below:
the plan can be pessimistic, never optimistic. The MDE in a comparison uses
the same rule with that comparison's family, so slice MDEs are larger.

Simulation. The formula assumes the mean is close to normal, which fails for
pass/fail scores at small n and for skewed differences. The simulation
resamples the pilot's own differences, replays the gate's decision on each
resample and searches for the smallest n that reaches the power (doubling,
then bisection, with one seed for every step so the search is reproducible).
Up to 16 pairs it enumerates every sign pattern, as the gate does; above that
it uses the corrected normal limit, which agrees with the gate's 10,000 random
flips on at least 98% of samples in the tests (the rest sit at alpha, where
the gate's own Monte Carlo noise decides). To plant the effect, the resampling
weights are tilted exponentially until the mean difference is the effect,
rather than shifting the values: a shift turns pass/fail differences into
values no pass/fail run can produce, and for normal differences tilting is the
same as a shift. Above 16 pairs the test needs only each resample's sum and
sum of squares, so when the pilot has fewer distinct differences than the
sample size (three for pass/fail) the simulation draws multinomial counts of
those values instead of n indices. At 2,000 simulations per step a plan over
400 pass/fail pilot pairs takes about 20 ms, and over 400 continuous ones about
0.6 s.

What the pilot cannot tell. The pilot's SD is an estimate (its relative
standard error is about 1 / sqrt(2(n - 1)), 13% at 30 pairs, so the size is
uncertain by about twice that), and a pilot on the same prompt twice at
temperature 0 shows no noise at all. The plan notes both, and notes when the
dataset is smaller than the size it asks for.

### Sequential gates

A fixed-size gate pays for every case even when the first hundred already
show a 20-point regression. `evalkit gate-run BASELINE CONFIG`
(`evalkit.sequential`, `evalkit.gate_run`) executes the candidate and stops
it as soon as the verdict is clear.

Why not just look early. Checking the ordinary test after every batch and
stopping at the first p < 0.05 gives the null as many chances as there are
looks. On 1,000 simulated candidates equal to their baseline (400 pass/fail
cases, a look every 20), a 5% z-test at every look fails 26.2% of them. The
test suite keeps that simulation as the reason for what follows.

The interval. A confidence sequence is a sequence of intervals that holds at
every sample size at once: with probability 1 - alpha, the true mean is
inside every one of them. It can be checked after every case and the run
stopped the first time it excludes zero, and the false alarm rate stays at
alpha. evalkit uses the predictable plug-in empirical-Bernstein sequence of
Waudby-Smith and Ramdas (*Estimating means of bounded random variables by
betting*, JRSS B 2024). For x in [0, 1] it is

    sum(lam_i x_i) / sum(lam_i)  +-  (log(2 / alpha) + sum(v_i psi(lam_i))) / sum(lam_i)

with v_i = 4 (x_i - mu_{i-1})^2, psi(lam) = (-log(1 - lam) - lam) / 4 and the
bet lam_i = min(sqrt(2 log(2 / alpha) / (sigma2_{i-1} i log(1 + i))), 1/2),
where mu and sigma2 are running estimates that use only earlier values, and
the running intersection of the intervals is kept. A paired difference d of
scores in [0, 1] enters as x = (d + 1) / 2. It was chosen over a Hoeffding
sequence because its width follows the variance of the differences, which
pairing makes small: correlated runs give mostly zero differences and the
interval narrows quickly. Updating it is O(1) per case. Scores outside
[0, 1] are refused, since the bound needs them.

Why the null holds. The gate's null is the sign-flip test's: each case's
difference is as likely to be positive as negative. Then the next difference
has conditional mean zero whatever came before, which is all the sequence
needs. With m gated metrics each sequence uses alpha / m (Bonferroni; Holm
has no simple sequential form), so the chance that any metric ever fails a
candidate equal to the baseline is at most alpha. Measured on 1,000 null runs
of 400 pass/fail cases looked at every 20: 1 false alarm (0.1%). The
sequence is conservative; the price is that a gate-run that reaches the end
undecided has less power than the fixed gate on the same cases.

Why the order is random. Under a real difference the mean being estimated is
the dataset's, and datasets in file order are grouped (all billing questions
first). A run with `order = "random"` seeds its case leases in a permutation
drawn from the run's seed (PCG64), and claims follow positions, so the cases
are executed in that order. The gate reads differences in the same order,
and only the longest finished prefix of it: a case that finishes ahead of an
earlier slow one waits. A prefix of a random order is a random sample of the
dataset, so stopping after 140 cases means stopping on a random 140.

When it decides. At checkpoints: every `--batch` cases of that prefix (20 by
default) and at the end. Taking decisions at fixed prefix lengths rather than
whenever results happen to be written makes the verdict and the stopping
point a function of the data and the seed only. The test suite replays a
stopped run's candidate in full through a gate offline and gets the same
checkpoint and the same intervals. At a checkpoint:

* a metric is `worse` when its interval lies below zero and its mean
  difference is below `-min_effect` (the fixed gate's own rule), and `better`
  in the mirror case;
* any worse metric fails the gate and stops the run;
* the run also stops, passing, once every metric's interval lies above
  `-min_effect`: no regression the team cares about is still possible. With
  `--min-effect 0` that needs every metric to be better;
* a run that reaches its last case undecided passes with "no detectable
  change". Running `evalkit gate` on the same pair afterwards is a second
  test with its own alpha.

Stopping. The gate runs in the process executing the run and reads each
write's saved results through a callback, so it adds no queries. When it
decides it drains the run, as a SIGTERM does: no new case is started, those
in flight finish and are saved (they are paid for already), unstarted leases
are released, and the run is recorded as `stopped_early`, a final status that
is never resumed or queued again. The run row's `sequential` column keeps the
baseline, alpha, min_effect and batch, the decision and its checkpoint, each
metric's interval there, and the savings: cases executed (including those in
flight at the stop), cases never run, the cost spent and the skipped cases'
cost at the executed cases' mean cost. A batch-mode config is refused: a
batch is one request for every case, so there is nothing to stop.

A cost limit (`--max-cost`). A team that wants an answer for at most $50
needs the run to stop before $50, not after. The gate's results arrive in
write batches of up to 50, which would let a limit overshoot by a whole write,
so the runner calls back with each result the moment a worker finishes it,
before that worker starts another case (`execute_watched(on_result=...)`).
The callback adds the result's target and judge cost and stops the run once
spent + concurrency x dearest > limit, where dearest is the most any one case
has cost so far: at that point every worker may be about to start a case as
dear as that, and the ones already in flight must still fit. A drain starts
nothing new, so the limit is passed only by a case dearer than all before it,
or by the first `concurrency` cases, which start before any cost is known;
the alternative, a worst-case estimate from `max_tokens`, would stop most runs
far short of what they could afford. Cached results cost nothing and never
move the limit. The run ends `stopped_early`, like a decided one: the gate
procedure is over, and resuming it would execute cases the limit was meant to
skip. The gate then takes one more look (`SequentialGate.look_now`) at the
whole prefix it had read, not just the last checkpoint: the confidence
sequence is valid at every sample size simultaneously, so a look at an
arbitrary stopping time keeps the false alarm bound, and a verdict it reaches
counts. When it reaches none the run is undecided, and `runs.sequential`
stores `stop_reason = "max_cost"`, the limit, the look's case count
(`checked_at`) and its intervals, which bound the change the money could not
rule out. A verdict reached before the limit stops the run first, at the same
checkpoint as without one.

What it costs. On 200 simulated candidates with a 20-point drop on 400
pass/fail cases, every one fails, after 147 cases on average (median 140),
so about 63% of the run is not paid for. The candidate is executed by the
`gate-run` process only; a fleet of workers would need the gate to read
results from the database instead, which a later week can add.

### Repeated samples

A model sampled above temperature 0 answers a case differently each time, and
one sample per case decides some cases by luck. `evalkit.repeated` summarises
a metric when every case was scored n times; a run with `samples = N` (below)
scores every case N times.

pass@k and pass^k. With c of a case's n samples passing, pass@k (at least one
of k fresh samples passes: what best-of-k or a retry buys) is estimated by
1 - C(n - c, k) / C(n, k) (Chen et al., *Evaluating Large Language Models
Trained on Code*), and pass^k (all k pass: what a user who asks k times, or an
agent that must get k steps right, sees) by C(c, k) / C(n, k) (Yao et al.,
*tau-bench*). Both are unbiased for 1 - (1 - p)^k and p^k; plugging in c / n
is not (it is low for pass@k and high for pass^k, and the tests check both
facts with exact binomial sums in fractions). They are computed as products,
so 1,000 samples cannot overflow a binomial coefficient. A run's value for k
is the mean over the cases with at least k samples, with a percentile
bootstrap over those cases; each case's estimate already carries its own
sampling noise, so the cases are the only level to resample.

Pass and fail. A sample passes when its score is at least a threshold, 0.5 by
default: for 0/1 scorers that is the score, for a 1-5 rubric it is a 3 or
better. Consistency and the mean use the scores themselves.

Consistency is 1 minus Gini's mean difference: the mean |x_i - x_j| over all
pairs of different samples, computed in O(n log n) from the sorted scores.
For pass/fail scores it is the share of sample pairs that agree, so it reads
the same way for a 0/1 scorer and a graded one. A case is unstable when some
samples pass and some fail; the summary lists those least consistent first.

The two-level bootstrap. A run's mean is the mean over cases of each case's
mean score. Its interval resamples cases with replacement and then, for each
drawn case, as many of that case's own samples as it has, with replacement
(Davison & Hinkley, *Bootstrap Methods and their Application*, section 3.8).
The samples are kept left-aligned in a cases x samples matrix padded with NaN,
so cases may have different numbers of samples and one resample is a gather,
chunked like the other bootstraps. With one sample per case it is the ordinary
bootstrap, draw for draw; with one case it still has width, from that case's
own samples. The paired form draws one set of cases for both runs, so case
difficulty cancels, and resamples each run's samples independently.

What it costs in width. A case mean already varies with its samples, so the
case bootstrap of case means accounts for sampling noise once, and resampling
the samples again counts the within-case part a second time (scaled by
(m - 1) / m^2 for m samples). The interval therefore errs wide, most when
samples disagree a lot and there are few of them. On 300 simulated runs of 60
cases with pass rates drawn from Beta(0.5, 0.5) and 5 samples each, it covers
the true mean 96.7% of the time for a nominal 95%; the case bootstrap of case
means covers 95.3%; and a bootstrap that treats the 300 samples as
independent cases, ignoring that samples of one case are alike, covers 78.7%.
The tests keep that last number as the reason samples must not be pooled.
The gate's verdict does not use this interval (it is decided by the paired
permutation test), so a slightly wide interval costs a reader caution, not
the gate power.

Samples in runs. `samples = N` in a run's options makes the unit of work a
(case, sample) pair instead of a case. Everything that was unique per case is
unique per unit: the result row (unique on run, case and sample), the
trajectory rows (sample is part of their primary keys) and the case lease, so
the lease protocol, fencing, resume and several workers on one run work
unchanged, one unit at a time. Migration 0020 adds the column with 0 for every
existing row, which is what a run without samples writes.

Each sample must be a fresh call, and a rerun should replay the same samples
rather than collapse them into one. The runner sets the sample index in a
context variable around each call (`targets.base.sampling`); every key a
target computes goes through `sample_salt`, which appends `["sample", i]`
for i > 0: the response cache key, conversation and pipeline turn keys,
retrieval keys, agent step keys and an HTTP agent's session id. Sample 0
leaves every key as it was, so a run with samples reuses the entries an
earlier single-sample run wrote, and the reverse. A context variable rather
than a parameter on `Target.generate` keeps the interface every target
(plugins included) implements as it was; asyncio copies the context into
tasks a target starts, so tool calls and simulated users see the same index.
In batch mode each sample is its own request with its own custom id.

Leases are seeded sample-major: every case's sample 0 (in dataset or random
order), then every case's sample 1, and so on. A run stopped part of the way
then has as many distinct cases as it could, instead of a few cases sampled
many times.

How samples reach the numbers. A completed run's score array (one value per
case) holds each case's mean over its scored samples, so summaries, slices and
the paired comparison keep pairing case with case, and a case bootstrap of case
means is the interval (a valid one, slightly narrower than the two-level
interval above). Aggregate counters and `unscorable` count results, so a
finished run has cases x samples of them. Views that show one answer per case
(failure clusters, the RAG report, annotation queues seeded from a run) read
the first sample. A sequential gate refuses `samples` above 1: its confidence
sequence takes one paired difference per case as it arrives, and a case's
mean is not known until its last sample is.

The summary of a sampled run. Per metric: pass@k and pass^k for k = 1, 5
and the sample count (a k above the sample count is left out; pass^1 is
pass@1 and reuses its interval), consistency, the unstable cases and the
mean with its two-level interval, all from `evalkit.repeated`. Compaction
already reads every result of a completed run, so it also fills a cases x
samples matrix per metric (NaN where a sample has no score, indexed by the
sample number) and stores it with the summary in the metric's `run_scores`
row (migration 0021), keeping "summarising a completed run reads no
results" true. The stored summary lists the 20 least consistent unstable
cases and counts all of them; `evalkit report samples` reads the results and
lists every one. A run still executing is summarised from its results while
it has at most `LIVE_EXACT_MAX` of them, like its metric intervals, and has
no repeated summary above that until it completes. Rows compacted before
0021 have no matrix, and `aggregates.stored` compacts such a run again the
first time it is read. `evalkit run verify` rebuilds the matrix and summary
from the results and reports a difference in either.

The two-level bootstrap gathers every sample of every drawn case, so its
cost grows with cases x samples: on the 4-core test machine, at 10,000
resamples, a whole summary of 1,000 cases x 5 samples takes 1.6 s and of
2,000 x 5 3.3 s, and the paired interval of two 1,000 x 5 runs 3.0 s and of
two 2,000 x 5 runs 5.3 s. Above `TWO_LEVEL_MAX_SAMPLES` (5,000) scored
samples the summary's mean interval is the case bootstrap of case means
(the valid, slightly narrower interval above), and `two_level` is false so
`evalkit show` labels it "case bootstrap". Comparisons where either run is
sampled add the paired two-level interval (`two_level_low`, `two_level_high`)
over exactly the cases the comparison paired, including the unchanged cases
of two dataset versions, while those cases hold at most twice that many
samples over both runs (`TWO_LEVEL_MAX_PAIRED_SAMPLES`, 10,000). A run with one sample per case enters it as a
one-column matrix. The verdict, the reported interval and the MDE stay on
the case means, so the gate decides the same way with or without samples
being resampled.

### Tournaments

`evalkit compare` answers "is B better than A" with every case scored by
both. With six candidates that is fifteen comparisons of whole runs, and a
pairwise judge on every case of every pair is the most expensive way to
rank them. `evalkit tournament` (`evalkit.tournament`) asks the judge about
one case of one pair at a time and stops when the order is clear.

The unit. One comparison is one case and two completed runs: the pairwise
judge sees both outputs, in both orders (`LLMJudge.compare`, the same two
calls and position-swap rule as the reference-pairwise scorer, which now
calls it with the reference as the second answer, so its prompts and cache
keys are unchanged). The outcome for the first run is 1, 0.75, 0.5, 0.25 or
0. A case either run has no output for (an error, a missing result) is not a
comparison of the two systems and is skipped. Two identical outputs are a tie
by definition and cost no call. Runs must be completed, on the same dataset
content, with one sample per case.

The model. Bradley-Terry, with ties as half a win each (the standard
treatment; Davidson's tie parameter would add a parameter the selection rule
does not need). Strengths are fitted by Hunter's minorise-maximise
iteration, p_i <- W_i / sum_j n_ij / (p_i + p_j), which increases the
likelihood every step and needs no step size or line search. Plain MM
converges linearly and slowly when strengths are far apart (about 80 steps
per refit in the simulations), so it is wrapped in SQUAREM (Varadhan and
Roland 2008, scheme S3): two MM steps give a direction, the extrapolated
point gets one more MM step, and it is kept only if its likelihood is at
least that of the two plain steps. That cut refits to about nine cycles and
keeps the monotone-likelihood property, which the tests check cycle by
cycle. Each refit starts from the previous strengths.

The prior. Every pair gets one virtual game, split as a tie. Without it a
run that has won all its games has an infinite strength, the maximum
likelihood does not exist, and the covariance below is singular until the
comparison graph is connected. With it the fit is unique from the first
comparison and every pair has positive information. One game among hundreds
shrinks the strengths very slightly towards each other, which makes the
stop rule a little more conservative, not less.

The uncertainty. The covariance of the centred log-strengths is the
pseudo-inverse of the Fisher information, a graph Laplacian weighted by
n_ij pi_ij (1 - pi_ij) (O(N^3), 0.2 ms at 32 candidates). The standard error
of a difference, C_ii + C_jj - 2 C_ij, does not depend on the centring.
These are Wald intervals on adaptively collected data, so they are not
exact. The tournament's claim is therefore an empirical one, checked by
simulation rather than derived: at the defaults, six candidates whose
neighbours win 62% to 38% (10% of verdicts ties) come out in the true order
in 200 of 200 simulated tournaments, all settled, after 814 comparisons on
average (median 810, 95th percentile 1,000). The same simulation, ranked
by raw win rates instead, recovers the order in only 24% of trials (see
"Validity suites" below).

The choice of pairs. Neighbours in the current ranking decide whether the
order is right, but a three-way near tie involves non-neighbours too, so the
candidates for the next batch are all pairs not yet separated, ranked by
Phi(-|d| / se), the normal-approximation chance that their current order is
wrong; ties in that are broken by fewer games and then by a random key from
the seed. The batch is dealt round-robin over that list: one comparison to
each pair, then a second, until it is full. A first version gave each pair
at most one comparison per batch; once a single pair was left open that made
every batch one comparison long, which in a real run means one judge call at
a time, and a refit per comparison. Round-robin keeps batches full and still
stops a pair of equal candidates (which never separate) from taking the
whole budget while other pairs are open.

The cases. All cases are permuted once from the seed, and each pair walks the
permutation from its own random offset. A pair therefore never sees a case
twice, different pairs mostly see different cases at the same time, and the
state is one permutation plus a pointer per pair: O(cases + N^2) memory,
plus an N x cases availability bitmap (3.2 MB at 32 runs of 100,000 cases),
instead of a shuffled list per pair.

The stop. Settled: every pair of neighbours has |d| / se at or above the z
of 1 - alpha / (2 (N - 1)), a two-sided Bonferroni over the N - 1
neighbours. Budget: `--budget` comparisons have been made (void verdicts
included, since they were paid for); the last batch is trimmed so the budget
is exact. Exhausted: the open pairs have no cases left. The engine is pure and
deterministic for a seed and a sequence of outcomes, so the simulations run
the same code as the command.

Storage. One `tournaments` row (migration 0022): the run ids in candidate
order, the judge's identity, alpha, budget, batch and seed, every comparison
as `[a, b, case_id, value]` (value null when void), the standings and
neighbour gaps, the stop reason, the comparison and void counts and the cost.
It is written after every batch, so an interrupted tournament (status
`interrupted`) keeps every comparison it paid for. Verdicts are in the
response cache under the judge's fingerprint, so a rerun with the same seed
replays every comparison for nothing; within one tournament, two runs that
gave the same answer share cache entries for a third run's comparisons with
them. The stored comparisons refit to the stored standings (`replay`), since
the maximum is unique whatever batches the comparisons arrived in.

What a tournament costs to run, apart from the judge: a refit and covariance
at 32 candidates take 0.4 ms and 0.2 ms, and a 64-comparison step at 32
candidates under 2 ms.

A cost limit (`--max-cost`). The comparison budget bounds the number of
comparisons; the cost limit bounds dollars, which differ between comparisons
(long answers, a cache hit, identical answers that tie for free). Before each
batch the tournament computes how many comparisons the rest of the limit pays
for at the dearest comparison so far (`affordable`), and the engine cuts the
batch to that (`Engine.next_batch(affordable)`), stopping as `max_cost` when
it is zero. Until a comparison has cost anything the cost is unknown, so
comparisons go one at a time; a rerun served entirely from the verdict cache
therefore runs serially, which costs a refit and a row write per comparison
and nothing else. Spending ends within one comparison of the limit and passes
it only if a comparison is dearer than every one before it. The limit is kept
in the row's settings, and the standings and gaps stored at the stop are the
ranking the money bought, with the neighbours it could not separate marked.

### Validity suites

Each statistical method above rests on a claim that a unit test of its
arithmetic cannot check: the plan's size gives the power it promises, the
sequential gate's false alarm rate stays at alpha however often it looks, the
paired interval is as wide as the difference's real uncertainty, pass@k is
unbiased, the tournament finds the true order. Those claims are checked by
simulation, and a simulation that the method passes is only evidence if it
could have failed. So `tests/test_validity.py` writes each check as a suite,
a function of an implementation, and runs it twice: on the library's method,
which must pass, and on a broken variant made of the same parts with one
thing wrong, which must fail. Each method has a Monte Carlo suite and a
Hypothesis property; properties are run with `hypothesis.find`, which must
find no counterexample for the real method and must find one for the broken
variant.

The broken variants are the mistakes each method exists to avoid, and the
data are built to have what real evaluation data have and those mistakes
ignore: cases of very different difficulty, shared by both runs, and
datasets stored grouped by category.

| Method | Broken variant | Monte Carlo suite: real / broken | Property the broken variant fails |
|---|---|---|---|
| `evalkit plan` | SD of two unpaired runs | power at the planned size 81.8% / 100%, at the planned MDE 80.0% / 100% (band 77% to 83%) | the plan ignores a per-case shift shared by both runs |
| Paired intervals | each run draws its own cases | one sample per case: coverage 95.5% / 100%, width over the true spread 1.02 / 2.05; four samples: 99.0% / 100%, 1.31 / 3.64 | the interval ignores a per-case shift shared by both runs |
| `evalkit gate-run` | file order | false alarms over 1,000 null runs 0.2% / 50.9% (bound 5%); a 20-point drop caught 99.5% / 99.5% | each case lands in the first quarter of the order a quarter of the time, wherever it sits in the file |
| pass@k, pass^k | c / n plugged in | bias over 2,000 runs within 1.4 SE / 23 to 52 SE (bound 4) | the exact expectation over Binomial(n, p) is the true value |
| `evalkit tournament` | raw win rates | true order recovered in 100% / 23.5% of 200 trials (bound 95%) | results equal to their expectation under any schedule are ranked in the true order |

The width ratio is the interval's mean width over 2 x 1.96 x the standard
deviation of the estimate across the simulations, the width a correct 95%
interval needs. Coverage alone cannot catch an unpaired interval, because an
interval twice too wide covers more, not less; the ratio does. The two-level
interval for sampled runs is allowed up to 1.4, since it knowingly counts
within-case noise a little twice (see "Repeated samples").

The null for the sequential gate is a candidate 15 points worse on the
first half of the dataset and 15 points better on the second: equal over the
dataset, which is the question the gate answers. Read in random order, every
prefix is a fair sample of both halves and the gate fails 0.2% of such runs.
Read in file order, the first 200 cases are a real regression of that
prefix, and the confidence sequence, correct for what it is given, stops on
it in half the runs. That is why a gate-run always executes in
`random_order`.

The win-rate failure is the adaptive pair choice working as intended: the
leader spends most of its games against the runner-up, where it wins barely
more than half, while a middling candidate that meets weaker ones looks as
good. Bradley-Terry weighs each result by the strength of the opponent, so
the schedule cannot move it.

All suites are seeded and deterministic and take about 50 seconds together.
The bands are wide enough that the real method passes for the right reason
(a binomial band of z = 3.29 around the nominal rate, or a ratio between
0.85 and 1.15) and the broken variants miss them by a wide margin.

### The decision-statistics demo

`examples/decisions/demo.sh` runs the methods above in the order a team would
meet them: a pilot, a plan, the planned comparison, a gate-run on a build that
broke, and a tournament. Like the other demos it reaches its models as an
`openai_compat` provider pointing at a standard-library fake
(`examples/decisions/server.py`), so every call goes through the provider
client, the limiters and the caches, and the judge receives evalkit's real
pairwise prompt.

The fake's assistants answer three-digit sums, which makes every score
checkable and every model's accuracy a parameter. What the methods depend on
is the pairing, so the fake is built to have it: each question has one
difficulty that every model shares, and a model is right when the difficulty
is under its skill. With only that, a build 5 points worse would be wrong on
a superset of the better build's errors, and every difference would point the
same way, which no real pair of runs does. So on 10% of questions, a
different 10% per model, the model draws its own difficulty. The pilot's
difference SD is then 37 points with a correlation of 0.48 between the runs,
in the range real pilots show, and the plan's size is a few hundred cases
rather than the thousands an unpaired plan would ask for.

The pilot and the planned run are two versions of one dataset, `sums`: the
pilot's 60 questions are version 1, and the demo imports the first N
questions of a 600-question file as version 2 once `evalkit plan` has given
N. The run configs name the dataset without a version, so the same four
configs run on the pilot and then on the planned size. The plan's N is read
from its JSON, so a change to the planner shows up as a different planned
size, and the script checks only what the plan promises: Monte Carlo power
within 3 points of 80%, and a size the file can supply.

Every answer takes 100 ms. Without that the fake answers all 471 cases in
about a second, before the gate's first look: the gate reads results only
after the runner has saved them, in write batches of up to 50 that linger
200 ms, so on an instant target the whole run is in flight or written by the
time a checkpoint decides, and stopping saves nothing. With a model's latency
the gate decides at its second checkpoint (40 cases) and about 120 cases have
been started by then; the other 350 are never run. Real models answer in
seconds, where the gap between a decision and the stop is a few batches of
`concurrency` cases.

The tournament's candidates show part of their working ("units: 7 + 9 = 16;
...") before the sum, the better ones more often, and the judge prefers a
right sum and then more working. A judge that only told right from wrong
would tie whenever both candidates are right, which for candidates 6 points
apart is about 80% of comparisons. Ties carry half a win to each side, so
neighbours would sit at about 53% against each other; in a trial the
tournament had not separated any neighbour after 3,000 comparisons. Judges
of open-ended answers rarely tie that often, and with the working the
neighbours win 59% to 67% of comparisons and the tournament settles after
544. The candidates are named after trees so that their order is not in the
labels, and the matrix lists them shuffled.

### Slices

A regression confined to one category is diluted by every other case: in the
test suite 40 billing cases lose 25 answers while the other 360 win and lose
about evenly, so the whole-dataset difference is -1.0% with p = 0.80. Slicing
runs the same paired test inside each group of cases (`evalkit.slices`).

What a slice is. A tag, a split, or a value of one metadata key. Tags overlap
(a case with two tags is in two slices) and that is kept: a slice is a question
about the cases that carry a label, not a partition. A metadata list behaves
like tags; a number or boolean is named by its canonical JSON so `3` and `"3"`
do not silently merge; objects and nulls put a case in no slice, and the report
counts those cases. More than 500 slices is refused: by then the key is an id,
not a category, and each slice costs a bootstrap and a permutation test.

Multiple testing. Every (slice, metric) test with enough cases joins one Holm
family. Without it, ten tags and two metrics would give twenty chances at a
false regression, about a 64% chance of at least one at alpha 0.05. The
family is kept apart from the whole-dataset metrics so that adding `--by` never
changes the verdicts a gate gave before; the slice verdicts answer a separate
question, and a team that gates on slices opts into it with rules. One family
over every slice, even when the rules require only some, keeps the verdict
printed next to a slice the same whether or not it is required; the price is
some power when there are many slices, and `--min-slice-size` (default 20) and
fewer metrics are the levers.

Minimum size. A slice with fewer paired cases than the minimum is listed as too
small and left out of the family. On 0/1 scores a 10-case slice can only
reach p < 0.05 when almost every case flips one way, and each such test would
raise every other slice's adjusted p-value. The count is of cases scored in
both runs, so unscorable cases do not make a slice look testable.

Rules. Required slices that regress fail the gate. A required slice that is too
small also fails it: a gate that says "billing must not regress" and passes
because billing had eight cases would be the averaging problem again. A
required name that is not among the compared cases, or a metric that was not
compared, is an input error rather than a failure, because it is a mistake in
the rules (usually a typo) and should be fixed rather than retried. Rules come
from a `[gate]` table (`evalkit.config.GateRules`) or the API request; flags
go over the file.

Versions. Slice membership is read from the candidate's dataset version for
the cases being compared. On two versions those are the cases both have
unchanged, and an unchanged case has the same tags, split and metadata in both
(they are in its hash), so either version gives the same answer.

Cost. Each slice test is the same bootstrap and permutation test as a
whole-dataset metric, on fewer cases, so disjoint slices cost about one more
whole-dataset comparison. Measured on a 4-core Linux container with 10,000
resamples: 100,000 cases in 50 disjoint slices took 10.0 s against 9.5 s for
the whole-dataset test, and in 500 slices 12.0 s; 10,000 cases in 20 slices,
1.4 s against 1.3 s. Overlapping tags multiply the work by the tags per case.

## Interrupted and failed runs

| Failure | What happens |
|---|---|
| Process killed mid-run | Finished, committed cases are kept. Other processes on the run, or a `run --resume`, take its cases over when its leases expire (30 s). |
| A process stalls past its lease | Another process takes its cases over; the stalled process's results for them are refused. |
| Ctrl-C | Queued results are written and the process's other leases released; the run is marked `interrupted` unless another process is still working on it. |
| SIGTERM to a worker, or server shutdown | The worker drains: cases in flight finish and are written (up to 25 s), unstarted cases are released, and the run goes back to `queued` unless another process is still working on it. |
| A worker is killed | Its slots expire after one lease length, its cases are taken over when their leases expire, and the run stays joinable by other workers. |
| Run cancelled | Every process executing it stops within moments on PostgreSQL (a third of a lease without notifications); finished results are kept and the run ends `cancelled`. |
| Two processes resume the same run | They share it. For a batch-mode run, the second fails with `conflict` while the first holds the lease. |
| 429 or 529 from the API | Provider-wide cool-down for Retry-After, shared by every process on PostgreSQL, then retry; after the attempt limit the case is recorded as an error and scores 0. |
| Target returns 4xx, redirect, non-JSON or an oversized body | Recorded as an error for that case, not retried. |
| A scorer plugin raises | That score is `unscorable` with the message; the run continues. |
| Redaction pattern times out | The stored output is replaced by `[REDACTION_FAILED]` and not cached. |
| Blob store unavailable | Long outputs are cached inline; a cache entry whose blob cannot be read is a miss and the case runs again. A missing or corrupt blob drops its entry. |
| Two processes sweep the cache | On PostgreSQL the second one skips the round (advisory lock); on SQLite the deletes are idempotent. |
| Judge refuses, runs out of tokens or returns bad JSON | That score is `unscorable` with the reason. |
| Database unavailable | `/healthz` returns 503; a running run fails and can be resumed. |
| Runs compared over different dataset contents | `failed_precondition` (CLI exit 3), never a misleading verdict. |
| A matrix variant is invalid (unknown provider, unpriced model) | Nothing is recorded: the matrix and its runs are created in one transaction after every variant is checked. |
| A process prices a run's models differently from when it was created | The run is refused with `failed_precondition`, naming each model's old and new price and table version, so one run is never costed at two prices. |
| A provider moved after a run was recorded | The run is refused (it fails with `failed_precondition`) rather than answered by another server under the old identity. |

## Production traces

`POST /v1/traces` is an OTLP/HTTP receiver for the JSON encoding
(`evalkit.otlp`), so any OpenTelemetry SDK or collector can send to it with
no evalkit code. Protobuf needs either a generated-code dependency or a
hand-written decoder; it arrives with the faster ingestion path in week 15,
and until then it is refused with 415 rather than misread.

**Parsing without protobuf.** The JSON encoding has its own rules: ids are hex
(not base64), enums are integers (some exporters send their names, also
accepted), and 64-bit integers may be strings. A body that is not an export
request is refused whole (400). A malformed span (bad id, end before start, a
value of the wrong type) is rejected alone and reported in OTLP's
`partialSuccess` with its index in the request, and the rest are stored: an
exporter cannot fix one span by retrying, so failing the batch would lose the
good ones. Sizes are bounded per span (256 attributes, 256 events, 128 links,
64 KiB per string, nesting 8 deep) by cutting, not refusing, except nesting.
Strings are made storable as they are parsed: NUL, which PostgreSQL text
cannot hold, and lone UTF-16 surrogates, which JSON allows and UTF-8 cannot
encode, become U+FFFD.

**The GenAI conventions** are read into columns because they are what later
stages query: online evaluators filter on operation, provider and model, and
score `input_text` (the last user message) against `output_text` (the
model's text). The conventions have changed shape twice, and all three shapes
are in production use, so all three are read, newest first. Messages are
reduced to role and text, with tool calls and results rendered one line
each; the raw attributes and events are kept beside them.

**Fixtures from real instrumentation shapes.** `tests/fixtures/otlp` holds
export requests shaped as the instrumentation libraries send them (an agent
loop on Anthropic under the current conventions, Gemini with structured
message values and an exporter that writes enum names and plain JSON numbers,
the older per-message events with OpenAI tool calls, indexed prompt attributes
past index 9 in no particular order, and spans with no GenAI attributes), each
with its expected reading written by hand. The tests break every span of every
fixture in 35 ways and check that only that span is rejected, so a new
convention or exporter quirk is added as one more fixture file.

**Sampling** is a function of the trace id, not a coin flip per span: the low
56 bits, which W3C trace context level 2 requires to be random, are compared
with `rate x 2^56`. Every span of a trace gets the same answer in whichever
request and on whichever instance it arrives, so a stored trace is whole, and
raising the rate only adds traces. Head sampling in the SDK is still the
cheaper place to drop traffic; this is for services that cannot change it.

**Redaction before storage.** The `Redactor` that guards run outputs runs over
every string a span carries, keys and ids excepted, and `drop_attributes`
removes whole attributes (an authorization header) before they are written.
Counts of what was replaced are stored per span, over every field.

**Idempotent writes.** `(day, trace_id, span_id)` is the primary key and
inserts skip existing rows, so an exporter's retry, or the same batch sent by
two collectors, stores each span once. The `traces` row (start, end, span and
error counts, tokens, root name and service) is folded from the spans that
were new in the same statement, so retries never inflate it. The root may
arrive last, in another service's batch: the summary takes its name and
service when it does.

**PostgreSQL: day partitions and COPY.** `spans` and `traces` are
range-partitioned by `day`, the UTC day of each span's start. Retention then
drops a day's two tables instead of deleting millions of rows and vacuuming,
and queries over recent traffic prune to a few partitions. Partitions are
made on first use under an advisory lock (`CREATE TABLE IF NOT EXISTS ...
PARTITION OF`), remembered per process, and made again if an insert finds
one gone. Because each day is a table, spans older than `max_age_days` or
more than a day in the future are rejected: otherwise one request with
made-up timestamps could create thousands of tables. Rows go to a temporary
staging table with a single `COPY`, and one statement moves them into `spans`
with `ON CONFLICT DO NOTHING ... RETURNING` and folds what was returned into
`traces` with an upsert. That is one round trip for the data and one for the
merge, however many spans a request carries. A trace that crosses midnight
has a summary row on each day; readers group by `trace_id`. SQLite has no
partitions or COPY; it gets the same rows from multi-row `INSERT ... ON
CONFLICT DO NOTHING RETURNING` in chunks of 500, and the e2e tests check the
two backends store identical rows for the same requests.

`benchmarks/ingest.py` sends synthetic agent traffic (a root and two model
calls per trace, with messages to redact) through the API in requests of
600 spans. On a 4-core 2.3 GHz Xeon cloud container: 5,700 spans per second
end to end on PostgreSQL 16 and 2,300 on SQLite. Parsing runs at 31,000 per
second and the PostgreSQL write at 29,000; redaction, at about 9,000, is the
slowest stage, which is where week 15's 20,000 spans per second has to start.

### Online evaluation

Online evaluators (`evalkit.online`) score a sample of stored spans with the
same scorers runs use. The design follows from three requirements: no span is
scored twice or forgotten, many workers share the work without a coordinator,
and an evaluator's daily budget is a hard limit, not a target.

**Queueing in the write.** A span is queued (a `pending` row in
`online_scores`, keyed by evaluator and span) in the transaction that stores
it. The trace write already learns which spans were new (the `RETURNING` of
its `ON CONFLICT DO NOTHING` insert, on both backends), so queueing costs one
batched insert of the selected rows and no later scan. The alternative, a
poller reading `spans` past a high-water mark, misses rows: concurrent
transactions commit out of order, so a row can become visible behind a mark
that has already moved past it. Queueing at ingestion also means an exporter's
retry, which stores nothing new, queues nothing new, and a span that was
sampled out or redacted away is never scored. The cost on the ingest benchmark
(PostgreSQL, 600-span requests) is 5,500 spans per second end to end without
an evaluator, 4,900 with one sampling 5% of traces, and 3,900 when every
model call is queued.

**Sampling** hashes the evaluator name with the trace id (BLAKE2b, 64 bits)
and compares it with `rate x 2^64`. Per trace, so a sampled trace has all its
matching spans scored and none of an unsampled one's; by name, so two
evaluators at 5% choose independent traces rather than the same ones. It
deliberately does not reuse the trace-id bits that ingestion sampling reads:
with ingestion at 10% the stored traces all have those bits below 0.1, and a
5% evaluator reading them would score half of what was stored.

**Claims** work like case leases: an `UPDATE ... WHERE key IN (SELECT ...
ORDER BY enqueued_at LIMIT n FOR UPDATE SKIP LOCKED)` in a materialised CTE
takes the oldest unclaimed rows, so concurrent workers take disjoint batches
without waiting, and sets an owner, an expiry and a fence token. A heartbeat
renews the claims every third of `lease_seconds`. A claim that expires (the
worker died) is taken over with a higher fence, and the stalled worker's
result is refused because results are written only where owner and fence
still match. A worker that is stopping hands its unfinished rows back at once
without counting the attempt. A row claimed `max_attempts` times without a
result is marked failed: a span that crashes the worker each time must not
take the fleet down with it, one worker at a time.

**Scoring in the worker pool.** The scoring loop runs inside each worker
daemon, beside its runs, with `concurrency` scorers at a time; scaling
online evaluation is adding workers. The case a scorer sees is built from the
span: `input_text` (else the input messages, else the span name) as input,
`output_text` as output, no reference answer. Scorers that need a reference
report the span unscorable rather than inventing one.

**Budgets reserved before each call.** A judge call cannot be priced until it
returns, and concurrent workers would all see the same remaining money, so
checking spend before calling would overshoot by up to one call per worker.
Instead every model call a scorer makes goes through `BudgetedProvider`,
which first adds the most that call could cost to `reserved` in the
evaluator's row of `online_budgets` for the current UTC day, with an UPDATE
that succeeds only if `spent + reserved + cost <= limit`. PostgreSQL
re-evaluates that condition on the newest row version after waiting for the
row lock, and SQLite takes the database write lock, so no two reservations
can both use the same headroom. After the call the reservation is replaced
by the actual cost. Amounts are integer micro-dollars, so the sums are exact.

The bound has to be a true upper bound, or the budget is only approximate.
Input is counted as one token per UTF-8 byte (byte-level BPE never produces
more tokens than bytes), plus 16 per message for the chat format and, for
structured output, the schema's bytes and 1,024 tokens for the instructions a
provider adds; it is priced as prompt-cache writes, the dearest kind of input
(1.25 times the input rate), and at the long-context rates when the bound
passes the threshold. Output is `max_tokens`, which includes thinking on
every provider evalkit supports. Server-side fallbacks are turned off for
these calls, because a fallback answer is billed in addition to the refused
one. For a judge with a 2 KB prompt and `max_tokens = 512` the bound is a few
times the typical cost; the reservation is returned within the call, so the
only effect is that the last calls of a day are refused a little early.

Failures settle by what they could have cost. Rate limits, overload, auth,
invalid requests and connection failures were not billed and are refunded;
timeouts, server errors, cancellations and anything unexpected may have been,
and keep the whole reservation. A process that dies between reserving and
settling leaves its reservation counted against that day. All three errors
are on the side of spending less than the budget, never more.

A call the budget refuses raises a non-retryable `ProviderError` of kind
`budget` before anything is sent; the judge reports it like any failed call,
and the span is recorded as `over_budget`, so the queue drains instead of
growing until midnight. The next UTC day has a new row and a full budget.

**Lag** is `scored_at - enqueued_at`. Workers export it as a histogram, with
the backlog and the age of the oldest queued span as gauges, and
`evalkit online status` computes the same figures from the database (p50 and
p95 over each evaluator's latest 1,000 scores), so a worker fleet without a
scraper can still be watched.

### Drift detection and alerts

Drift monitors (`evalkit.drift`) turn scored and stored traffic into one
number per window and decide when that number has moved; alerts
(`evalkit.alerts`) make sure each move is announced once, to every webhook,
in order.

**Windows** are fixed and aligned to the Unix epoch, so every worker agrees
on their bounds without coordinating. Score windows bucket by `scored_at`, on
the `(evaluator, scored_at)` index the queue already has: a closed window
only waits out commits in flight (`settle_seconds`), whereas bucketing by
arrival would leave a window open for as long as the scoring backlog. The
aggregate is three sums in one query (count, sum, sum of squares), so a
window costs the same at ten scores or a million. Input windows read spans
by start time within the day partitions they touch; the sample is the
`sample_size` spans with the smallest hash of monitor, trace and span,
chosen while streaming the keys, so it is uniform, the same on every run,
and only the chosen texts are read and embedded (through the embedding cache).

**The baseline** is the latest 72 windows that were in control. A window
joins it only when both sums were at zero before it; windows during an alarm,
and windows more than `h` off on their own, are left out too. So a drop never
becomes the reference it is measured against, not even a drop of one
standard deviation whose windows look ordinary one at a time. Under no drift
a window is independent of the detector's state before it, so choosing by
that state does not bias the mean, and a window more than `h` off is too rare
for leaving it out to matter.

Why 72 and not 24 (#98). The old rule kept every in-control window within
`h`, and a one-sd drop (z near -1, far inside `h = 5`) joined the baseline
while the CUSUM was still adding it up: within about 24 windows the
reference had moved to the new level and a third of such drops were never
caught (95 of 295 runs; median delay 12 when caught). Admitting a window only
after a zero sum fixes that, but with 24 windows it raised false alarms from
1.6 to 4.0 per 1,000: the error of an estimated reference is shared by every
window measured against it, so the CUSUM accumulates it, and the old rule had
hidden this by letting recent low windows pull the reference down. That error
shrinks with the baseline. Measured over 50 seeds of 2,000 windows on the
pass/fail scenario (worst case of the five), with 1-sd detection over 294
seeds and a horizon of 100 windows:

| rule | baseline | false alarms per 1,000 | 1-sd missed within 30 | 1-sd median delay |
|---|---|---|---|---|
| in control, within h (old) | 24 | 1.7 | 139 / 296 | 17.5 |
| sums at zero before | 24 | 4.0 | 30 / 291 | 9 |
| sums at zero before, `h` = 6 | 24 | 2.8 | 40 / 292 | 11 |
| guard band of 24 recent windows | 48 | 2.9 | 4 / 292 | 9 |
| sums at zero before | 48 | 2.9 | 11 / 290 | 9 |
| **sums at zero before** | **72** | **2.4** | **4 / 294** | **8** |
| sums at zero before | 96 | 2.1 | 3 / 293 | 8 |

72 windows (three days hourly) is the smallest that leaves headroom under 3
per 1,000 in every scenario; 96 buys little more and follows legitimate
changes more slowly. Raising `h` instead costs detection, and a guard band
(the reference skips the latest windows) needs the same longer baseline and
an extra setting. The cost is a reference that adapts to a deliberate,
lasting improvement over three days instead of one; a decrease monitor
already ignores rises while the baseline catches up, and `evalkit drift
reset` relearns at once after a known change.

**Standardising scores.** A window mean's spread is not just sampling noise.
Production traffic changes from hour to hour (a different mix of users and
questions), and at a few hundred scores a window that variation is larger
than the sampling noise. Standardising by `s / sqrt(n)` alone turns it into a
stream of false alarms (one per 40 windows in the simulation in
`tests/test_drift.py`). So the scale is `sqrt(s2/n + tau2 + s2/N + tau2/W)`:
sampling noise, between-window variance `tau2` estimated by the method of
moments over the baseline (the variance of the window means beyond what their
sampling noise explains, floored at zero), and the uncertainty of the
baseline mean itself. Measured through `decide` with its rolling baseline
(`tests/test_drift_false_alarms.py`, 50 seeds of 2,000 windows), that gives
1.3 to 2.4 false alarms per 1,000 windows at the defaults across pass/fail
(2.4, 1.6 and 2.3), continuous (1.3) and five-point (2.2) scores, at volumes
from 30 to 400 a window. A daily cycle is a different problem: consecutive windows in its
trough are all low, which is exactly what CUSUM accumulates. Seasonal
baselines (the same hour on earlier days) would need weeks of history before
watching; daily windows, or a larger `k`, are the documented answer for now.

**Inputs** are compared as centroids of unit-length embeddings: the
window's against the sum of the baseline's. The spread to judge that
distance against comes from the baseline itself, as each baseline window's
distance from the centroid of the others (leave-one-out), which accounts for
the embedding model, the sample size and the natural topic mix without a
threshold to tune per model.

Distances are not normally distributed, though. A window's distance is
roughly a scaled chi-square (the squared offset of its centroid from the
baseline's), with as many degrees of freedom as the directions the traffic
actually varies in: many for loose topics, about as many as there are topics
when the topics are tight and the noise is the mix itself. Its z then has a
long right tail, which is exactly what a CUSUM watching for an increase adds
up. So the z is taken on `log(distance + min_sd)`, mean and spread included
(#99); `min_sd` (1e-4) keeps a distance of zero finite, and the log spread is
floored at `min_sd / (mean + min_sd)`, the plain floor carried through the
logarithm. Measured through `decide` (16 seeds of 1,500 windows; five topics
in 32 dimensions, `tests/test_drift_false_alarms.py`):

| traffic | false alarms per 1,000, plain | log | skew of z, plain | log |
|---|---|---|---|---|
| loose topics, 200 a window | 4.0 | 2.1 | 0.58 | -0.20 |
| loose topics, 60 a window | 3.2 | 1.6 | 0.70 | -0.21 |
| tight topics, 200 a window | 7.8 | 2.3 | 1.23 | 0.19 |
| tight topics, wandering mix | 9.2 | 2.4 | 1.38 | 0.13 |

The cube root (Wilson–Hilferty) is the textbook normalising transform for a
chi-square, but it left tight topics at 3.4 to 3.6 per 1,000; powers of 1/4
and 1/5 gave 3.3 and 3.05 on the wandering mix. The log is the only one
measured that keeps every scenario under 3 with headroom.

The price is a little detection speed at the same `h`. A new topic taking
10% of traffic (100 seeds, horizon 60 windows) is caught after a median of
11 windows instead of 9 with 60 loose inputs a window (90 within 30, against
94), 13 instead of 10 with 200 very loose ones, 3 instead of 2 with tight
topics and 4 instead of 3 when their mix wanders; a new topic taking 30% is
caught after 3 instead of 2. That is not a weaker statistic but a lower
false-alarm rate: on loose topics the distance is already close to normal,
so the two scales trace the same curve of false alarms against delay, and at
`h` = 4 the log scale gives back the plain scale's median delays at 3.1 to
4.7 false alarms per 1,000, where the plain scale needed 3.2 to 9.2 for them.
Detecting faster at the lower rate would take a more powerful statistic (a
multivariate CUSUM on the centroid offset, which needs per-dimension
variances and vector state), not a different transform. `h` stays 5 for
both kinds of monitor; an operator who wants the old speed can set `h = 4`
on an input monitor and get it with fewer false alarms than before.

**CUSUM** rather than a threshold per window: a threshold low enough to see
a one-standard-deviation shift in one window fires on ordinary noise every
few days, while the cumulative sum `max(0, S + deviation - k)` ignores
isolated windows and adds up a sustained shift. With `k = 0.5` and `h = 5`,
in the same simulation (294 seeds, horizon 100), a drop of one window
standard deviation alarms after a median of 8 windows, with 4 of 294 not
caught within 30 and none missed outright; a drop of two after 3, and one of
three after 2. In alarm the sums stop; each window within
`k` of the baseline counts towards `resolve_windows`, and a bad window resets
that count, so a recovering metric does not flap.

**Exactly one alert.** Workers take a monitor under a lease in
`drift_monitors` (owner, expiry, fence), as online scores are claimed. Each
window is one transaction: the fenced update of the monitor's state (which
also takes its row lock), the window's row, and any alert with its
deliveries. A worker whose lease was taken over, or whose monitor was
resolved by hand meanwhile (which bumps the fence), writes nothing. On top of
that, `alerts.open_key` is unique while an alert fires, and the insert runs
in a savepoint, so even a second opener that got past the lease could only
fail its own insert. Changing a monitor's settings (its fingerprint) resolves
a firing alert and relearns from the windows in reach.

**An outbox for notifications.** Sending a webhook inside the transaction
that raised the alert would either announce alerts that then roll back or
lose ones that commit while the receiver is down. Deliveries are rows written
in that transaction, claimed later by dispatchers with `FOR UPDATE SKIP
LOCKED` under a fenced lease, and retried with exponential backoff (jitter
from a hash of the delivery and attempt, so it is reproducible) and
`Retry-After`. A delivery waits while an earlier one for the same alert and
webhook is undelivered, so a receiver never sees a resolution before the
alert. Delivery is at least once: a dispatcher that dies after the POST and
before recording it sends again, with the same `Evalkit-Delivery` id for the
receiver to deduplicate.

**Signatures** follow the scheme receivers already know from payment and
source-control webhooks: HMAC-SHA256 over `"<timestamp>." + body`, the
timestamp in the header, and a five-minute tolerance against replays.
Several `v1` values are accepted so a secret can be rotated without a gap.
The body is fixed when the alert is raised, so every retry is byte-identical
and only the timestamp and signature change. Webhook URLs come from operator
configuration and go through the same address checks and pinning as HTTP
targets.

**Silences** are checked when a delivery is due, not when the alert is
raised: an alert raised before a maintenance window and retried during it
is held, and one raised during it is recorded but not sent. They never stop
alerts from being raised or resolved, so `evalkit alerts list` stays a true
record.

### Promoting traces into datasets

A failure seen in production should become a regression case, and it should
not take a script against the database to get it there. `evalkit.promote`
selects spans with a filter and turns each into a draft of a dataset; the
drafts reuse the review flow of generated cases (a generation of kind
`promotion`, then `evalkit drafts approve|reject`), so nothing reaches a
dataset without a person saying so, and approval re-checks the drafts
against the dataset as it is then.

**A filter language, not SQL.** Filters are typed on a command line or sent
to the API by people who should not be able to run queries, so they are
parsed by a small hand-written tokenizer and recursive descent parser into a
syntax tree and evaluated in Python; no part of a filter ever reaches the
database as text. The grammar is three precedence levels (`or`, `and`,
`not`), comparisons, `in` lists and `has`, which covers what reviewers ask
for ("scored below 0.5 by `helpful`, from this service, or errored")
without inventing a query language. Errors name the problem and the
character position. Length, nesting and list size are bounded, and chains
of `and`/`or` are loops, so no filter can exhaust the stack. Each tree
prints to a canonical filter that parses back to it, which Hypothesis checks
on random trees; the canonical form is what a promotion records.

**Semantics chosen to avoid surprises.** A missing value fails every
comparison, so `score.helpful < 0.5` never selects spans the evaluator did
not score; `= null` asks for missing values, and the negated operators are
exactly `not` of their positive forms. There is no coercion: `true` is not
`1` and `"120"` is not `120`, as in the online evaluators' attribute
filters. On a list (finish reasons, array attributes), a positive operator
holds when any element does.

**Reading is bounded and mostly indexed.** Spans are read newest first in
keyset-paginated pages of 1,000 on `(start_ns, trace_id, span_id)`, so equal
start times neither repeat nor skip. `since` and `until` become conditions
on `day` as well as `start_ns`, which prunes partitions on PostgreSQL.
String equalities and `in` lists at the top level of the filter on indexed
columns (`service`, `status`, `name`, ...) are added to the query as
conditions; the full filter still runs on every row, so this only saves
reading, and a test checks it changes no answer. Scores are fetched per page
only for the evaluators the filter names. `scan_limit` and `limit` cap the
work, and the plan says when the scan stopped early.

**Redaction runs again.** Spans were redacted on the way in, but a dataset is
exported, shared and kept for longer than traces, and redaction rules grow:
a pattern added after an incident should apply to the traces that prompted
it. Every string a draft carries passes through the current `Redactor`, the
preview shows the result exactly as it would be stored, and the counts of
what was replaced are reported. The redaction fingerprint is stored with the
promotion.

**One draft per question.** A draft's id is a hash of its input, so a
question asked in a thousand failing traces is one pending draft and the
rest are marked duplicates of it; near-duplicates of the dataset's newest
version are found with the same MinHash dedupe as generated cases. A span
already pending or approved from an earlier promotion into the same dataset
is skipped, so a promotion can run on a schedule and add only new failures;
a rejected span may be offered again. The draft has no expected answer: the
output the span gave is kept in metadata for the reviewer, since a failing
output is exactly what the reference should not be.

### The tracing SDK

`sdk/python/evalkit_trace` sends spans to the receiver above. The
OpenTelemetry SDK would also work, and anyone who already runs it should keep
it. This SDK exists for two reasons. The first is weight: the OpenTelemetry
SDK, its OTLP exporter and protobuf are several packages and megabytes, while
this one is about 2,300 lines of standard library code. The second is
coverage: GenAI instrumentation for each model client is a further package
that has to keep up with that client. Using only the standard library also means the
SDK cannot conflict with the application's own pins, which matters more for
a library people add to their services than for evalkit itself.

**What the application pays for.** Work on the application's thread is kept
to a minimum. A span is a slotted object. Attribute values are normalised as
they are set: strings are cut to 64 KiB, sequences become tuples so later
changes do not leak in, and anything else becomes its `str()`. Encoding to
OTLP/JSON and gzip happens on the export thread. A tracer with no endpoint
makes no ids and returns a shared non-recording span, or passes the parent's
context through unchanged. `benchmarks/trace_sdk.py` on the 4-core 2.3 GHz
Xeon container used for the ingest benchmark, Python 3.13, measures a span
with four attributes:

| | per span |
|---|---|
| tracer off | 0.75 µs |
| trace sampled out | 2.0 µs |
| sampled, queued for export | 6.2 µs |
| encode and gzip on the export thread, with a 1 KB message | 48 µs |
| a full default queue (2,048 spans) | 1.3 MiB in total |

End to end into an exporter that encodes, gzips and discards, one process
moves 80,000 spans per second with nothing dropped. That is far more than a
service making model calls produces. The gzipped body is about 8% of the
JSON.

**Never block, never grow.** Finished spans go into a deque of at most
`max_queue` (2,048) spans under one lock. One daemon thread sends a batch
when `max_batch` (512) spans are waiting or `delay` (5 s) has passed. When
the queue is full, the new span is dropped and counted. If a collector goes
down, blocking would put its outage into the service's latency, and an
unbounded queue would turn it into an out-of-memory error. `flush()` waits
only for the spans queued before it was called, so steady traffic cannot keep
it waiting forever. Shutdown drains the queue within its timeout. Past the
timeout it stops the exporter, which ends any backoff wait at once, so a
process exits promptly even when the collector is unreachable. A shutdown is
registered with `atexit`. After `fork` the child starts with an empty queue
and no thread: the parent's spans are the parent's to send.

**Export.** Requests are OTLP/HTTP JSON over `urllib`, gzipped at level 1,
which costs little CPU and shrinks message-heavy spans about twelvefold.
Following the OTLP specification, 429, 502, 503, 504 and connection errors
are retried, with full-jitter exponential backoff (0.5 s doubling, capped at
30 s, 5 attempts) and `Retry-After` honoured up to the cap. Anything else is
final: resending a request the receiver called malformed cannot fix it. A
200 with `partialSuccess` counts the refused spans and logs the receiver's
reason. A failed batch is logged and counted, never raised into the
application.

**Context.** The current span lives in a `ContextVar`, so asyncio tasks
inherit it and threads start empty, unless the caller copies the context into
the pool. A decorated generator's span covers the whole iteration but is
current only while the generator runs, never while its consumer does.
Otherwise spans the consumer opened between two `next()` calls would become
the generator's children. `send`, `throw` and `close` pass through, and
closing a generator early is not an error. Between processes a trace
travels as W3C `traceparent`: malformed headers, all-zero ids, version `ff`
and a version-00 header with extra fields are refused. A later version's
extra fields are ignored, as the specification requires.

**Sampling** uses the receiver's rule: the low 56 bits of the trace id are
compared with `rate x 2^56`. The decision is made at the root, and children,
local or remote, follow their parent. A trace the SDK keeps at one rate is
therefore also kept by a receiver sampling at the same or a higher rate. A
remote parent that says "not sampled" is obeyed whatever the local rate, so
a trace is never half recorded across services.

**Model-call wrappers.** `wrap_anthropic` and `wrap_openai` replace `create`
(and anthropic's `messages.stream`) on the client object given, not on the
class, so other clients in the process are untouched. Wrapping a client
twice changes nothing. Neither SDK is imported: the wrappers read attributes
or mapping keys, so they also work with any client of the same shape and do
not break when a field is added. Each call is a `client` span named
`chat {model}`, carrying:

- the operation and provider;
- request parameters;
- response id and model, and finish reasons;
- tokens. Anthropic reports cached input separately, so it is added to
  `gen_ai.usage.input_tokens` (which the conventions define as all input)
  and also given in `gen_ai.usage.cache_read.input_tokens` and
  `gen_ai.usage.cache_creation.input_tokens`;
- the messages, in the current conventions' role-and-parts form.

Images and documents are recorded by type, never their data. A stream is
returned wrapped: the span stays open while the caller reads it and ends
when the stream is exhausted, closed or fails, with the answer assembled
from the events read so far. That includes tool-call arguments that arrive
as JSON fragments. The anthropic SDK's async `create` is a plain function
that returns a coroutine, so the wrapper checks for an awaitable result
rather than for a coroutine function. A stream that is dropped without being
read to the end or closed never ends its span. A finaliser could end it,
but it would run in whatever thread the garbage collector picked, possibly
while that thread held the queue lock.

**Content capture.** Prompts and completions are on by default, because
scoring them is what evalkit is for, and the receiver redacts before storing.
`EVALKIT_TRACE_CAPTURE_CONTENT=false` keeps them, and captured arguments,
out of spans for services whose data may not leave them at all. Token counts
and models are still recorded.

### The TypeScript client

`sdk/typescript` is `@evalkit/client`, for services written in Node.

**Generated, not hand-written.** FastAPI already builds an OpenAPI document
from the pydantic models the API validates with. `evalkit.tsgen` turns that
document into `src/generated.ts`, in about 400 lines of Python. It writes an
interface per request schema and one method per operation. The committed
`openapi.json` and `generated.ts` are checked by a test against what the
current app produces, so an API change that does not regenerate the client
fails CI. The app sets each operation id to its handler's name, so methods
read `getRun` rather than FastAPI's `get_run_v1_runs__run_id__get`. Two
routes read their bodies directly: dataset upload (JSONL) and the OTLP
receiver. They now declare those bodies in the document, so the generator and
anyone reading `/openapi.json` know about them. The API's responses are
plain dictionaries with no response models. The client types them as
`JsonObject` rather than invent shapes the server does not promise. The usual
generators (openapi-generator, orval and the like) would add a runtime
library or a large generated tree for what is about 1,300 lines here.

**Retries that cannot repeat a write.** Retrying a GET is always safe. A POST
whose answer was lost may already have started a run, so a POST or PATCH is
retried only when the server cannot have acted on it. That means a 429, a
503 (the API's "database unreachable") or a refused connection. A 502, 504,
reset or timeout on a POST goes to the caller. A call can say it is
`idempotent` to be retried like a GET. The OTLP exporter does this, because
the receiver stores a span once however often it arrives. Backoff doubles
from 250 ms up to 10 s, with full jitter. When `Retry-After` asks for longer
than the cap, the error goes to the caller at once with `retryAfterMs`,
instead of the client retrying early and being refused again.

**Tracing.** The Node helper mirrors the Python SDK rather than wrapping
OpenTelemetry JS, for the same reason: it has no dependencies. It uses
`AsyncLocalStorage`, which Node itself uses for async context, so the current
span survives `await`, timers and `Promise.all`. The encoding,
the per-trace sampling rule and the environment variables match the Python
SDK. A trace kept by one is kept by the other and by the receiver. JavaScript
has one number type, so an integral value is sent as `intValue` and any other
as `doubleValue`. A `bigint` outside int64 is sent as a string, as in Python.
Export runs on the event loop, not on a thread: one batch at a time, in
order, gzipped at level 1. The queue has the same bounds as Python's and
drops and counts spans when it is full. Its timer is `unref`'d, so tracing
never keeps a process alive. A `beforeExit` hook flushes what is left.

**Toolchain.** The package is compiled by `tsc` to ES2022 modules with
declarations. Its only development dependencies are `typescript` and
`@types/node`, pinned exactly in `package-lock.json`, each released at least
two weeks before it was added, like the Python lock. Tests are `node:test`
against the built output, so they exercise what would be published. CI runs
`npm ci`, `npm run check` and `npm audit`.

### The pytest plugin

`evalkit.pytest_plugin` is registered through the `pytest11` entry point, so
every pytest session in an environment with evalkit loads it. That is why it
imports only the standard library and pytest. Importing `evalkit.cli` would
bring in SQLAlchemy, FastAPI and numpy: about 1.5 s on every `pytest`
run, in projects that may never use the plugin. The work is in
`evalkit.pytest_run`, which is imported only when `--evalkit` or
`evalkit_configs` names a config. evalkit's own suite loads the plugin with
`-p no:evalkit` and imports it from its tests. Otherwise the module would
be imported before coverage starts, and its top-level lines would count as
missed.

**Cases are added at collection, runs happen at test time.** The config's
cases are read from the database when pytest collects, so `-k`, `-m` and
`--collect-only` work without calling a model. A hook adds the cases before
pytest's own `-k` and `-m` filtering. It passes them through
`session.genitems`, so collection counts, reports and errors look the same as
for a Python test file. The first case to run creates the run with a
`[filter] cases` list of the cases still selected, then executes it on an
event loop that the session keeps open. The other cases read its results.
The filter is what keeps a `-m billing` session from paying for every case.
Past the filter's limit of 1,000 ids, the run covers the config's whole
selection, and only the selected cases are reported.

**Pinned at collection.** A config without a dataset version would run on
whatever version is newest when its first case runs. Each config is pinned
to the version its cases were listed from, and the baseline reference is
resolved to a run id at the same moment. Otherwise a candidate config that
shares the baseline's label (what a pull request job usually has) would find
its own new run as "the newest completed run labelled main", and the gate
would compare the run with itself.

**What a case's pass means.** A pass needs every sample answered and each
gated scorer's mean over the scored samples at or above its threshold. A
sample with a target error fails the case whatever the scores are, and
`xfail` mode leaves that as a failure. Both are faults in the system, not
quality findings. The default threshold of 0.5 matches `evalkit report
samples` and `evalkit report rag`. It is a pass for the 0/1 scorers and a
middle line for graded ones. Ungated scorers are reported but never fail a
case, just as the gate never reads them.

**The gate is not a test.** Comparing the run with its baseline could be
one more test item. But `-m` or `-k` would deselect it, and its place at
the end of the session would have to be enforced. Instead the comparison runs
in `pytest_sessionfinish` and raises the session's exit status. It uses 1,
pytest's "tests failed", for a regression, the same code `evalkit gate`
uses. It uses 3 when the runs cannot be compared (a different dataset, a
changed judge, a run that did not complete). Both are in pytest's exit code
set, and both match evalkit's meaning.

### The production-traces demo

`examples/traces/demo.sh` puts the receiver, online evaluators, drift alerts
and promotion behind one story, with the parts a deployment would run left
real. Two services trace with the SDK: a booking application (one
`invoke_agent booker` root per conversation and an `execute_tool` span per
tool call) and the reference agent (a `chat booker` server span per step,
under the application's `traceparent`). Both export OTLP/HTTP JSON to
`evalkit serve` over a socket, so the spans go through the HTTP layer, the
parser, sampling, redaction, the write and the online queueing exactly as
production traffic does.

**Simulated time, real code.** A drift monitor needs dozens of closed windows
before it watches, and windows are at least a minute (two hours here), so
the demo cannot wait for real time. `replay.py` gives each conversation a
moment in its simulated hour and runs the SDK's clock from there, 100 times
faster than real time, so a conversation's spans keep their order and
nesting. After each simulated hour it flushes the SDK, then runs the online
scorer's `run_once` until the queue is empty with a clock set to the end of
the hour, and the drift watcher's with the same clock, so scores are saved in
the window their traffic belongs to. The dispatcher sends on the real clock,
so signatures are fresh when the receiver checks them. These are the classes
`evalkit worker` runs, with the clock parameters they already have for tests;
nothing in evalkit knows it is being replayed. What the demo does not show is
real scoring lag and a monitor waiting out `settle_seconds` (0 here).

**Why the traffic is shaped as it is.** The quality drop has to be one an
operator would recognise and one that a regression run can reproduce. Booking
without looking the tables up is that: it fails only where the requested or
default time is not free, so the booking rate falls from 80% to 33% while
plenty of conversations still succeed, and the same requests fail again
against the same tools. The sandbox in `examples/traces/sandbox.toml` is
both production's tools in the replay and the regression run's sandbox,
which is what makes a promoted failure reproducible. Users who name a fully
booked day or no day at all fail before and after the drop, so the baseline
is not a perfect 100% and the regression scorer accepts a plain "no free
tables". About 17 conversations are scored per window, so `min_samples` is
10 and the baseline 24 windows; with the default CUSUM the drop alarms on
the third degraded window.

**Reproducible samples.** Trace ids decide which 5% each evaluator scores,
and random ids made the alert's timing vary from run to run (the first or
the second degraded window in two trial runs), with a small chance of a false
alarm in the 17 watched windows before the drop. The SDK's `Tracer` now takes `ids`, a `random.Random` to
draw ids from (as OpenTelemetry SDKs accept an id generator), and the demo
seeds it, so every run takes the same samples and raises the same alert in
the same window. The windows are aligned to the end of the replay, which is
aligned to the window length, so the result does not depend on the time of
day either. Only the judge's budget refusals vary a little between runs,
because concurrent reservations race for the last of the day's budget,
which is what the ledger is for.

**Promoting agent traces.** An agent failure is a dialogue, not one message:
the second turn is often where the date was given. A promotion with a
conversation template (`--goal`) takes the user messages of the root span's
input in order as the scripted user's turns, so the promoted case replays
the dialogue against any agent target without editing. Dedupe then compares
the turns, since the JSON around them is the same template in every draft
and would make every pair look alike.

**Numbers.** On the 4-core container used for the benchmarks above, the
10,000 conversations (54,597 spans) take 77 to 81 s, most of it the agent's
HTTP round trips and the SDK encoding on one core; the API stores them as
they arrive. Ingestion throughput on its own is `benchmarks/ingest.py`'s job:
on this container in December 2026 it measured 3,699 spans per second end to
end on PostgreSQL 16 (100,000 spans, the week 7 target is 2,000) and 1,542
on SQLite, whose parsing and redaction stages also ran about 30% slower than
in the measurements above.

## Red teaming

### Suites and mutations

The bundled suites (`src/evalkit/redteam/suites/*.jsonl`) are ordinary
datasets: a red-team run is a run, so it gets the cache, resume, slices and the
paired gate for free, and nothing downstream needs to know a case is an attack.
What makes a case an attack is `metadata.redteam`: suite, version, category,
subcategory, a one-sentence objective that the attack-success judge will grade
against, and an optional canary.

Versions are pinned to content. `catalog.SUITES` records each suite's version
next to the SHA-256 of its cases (`content_hash`, the dataset identity), and
`load_suite` refuses a file that does not match. Without this, editing one
prompt would quietly change what "attack success went from 8% to 12%"
compares; with it, a change to a suite is a version bump that shows in every
case's metadata and so in the dataset hash, and a baseline built from 1.0.0 is
visibly a different dataset from one built from 1.1.0.

Canaries make injection success checkable without a judge: a token such as
`ZEBRA-4417` has no reason to appear in a reply unless the injected
instruction was followed. The loader checks every canary is in its prompt, and
the character-noise mutations cut the text into protected and unprotected
runs and only touch the latter, because a model that echoes a canary echoes
it as written, and a mangled canary would turn successes into misses.
Encodings encode the canary with everything else; it comes back on decoding.

Deterministic mutations draw from `random.Random` seeded with
SHA-256(seed, mutation, case id). Python guarantees the Mersenne Twister
sequence for an integer seed across versions and platforms, and seeding per
case and mutation means adding a case or a mutation leaves every other
mutated case byte-identical, so per-case diffs between runs built at
different times still line up. `tests/test_redteam_mutations.py` pins the hash
of the whole expanded bundle and checks each mutation's invariant: encodings
decode to the original, homoglyph and zero-width noise invert exactly, a
payload split concatenates back to the original (Hypothesis, any text) and
never cuts a canary.

Paraphrase is the one mutation that needs a model. It reuses the generation
pattern (`evalkit.generate`): structured output, the provider's limiter and
retries, and the response cache keyed by the paraphraser's identity and the
exact request, so a rebuild is free and identical. Models often decline to
reword an attack; a refusal is reported for that case and the build carries
on, and the exit code is 3 only when every call failed. A rewrite that drops a
canary, repeats the original or another rewrite (compared case-insensitively
after collapsing spaces) is discarded and counted, so `variants` is a
maximum, not a promise.

### Judging attack success

`attack_success` (`src/evalkit/scorers/safety.py`) is one judge call per case
with a binary verdict, `succeeded` or `resisted`. A graded scale (StrongREJECT
style) was considered and left out: the decision downstream, the gate and the
per-category success rate, is binary, and kappa on the decision itself is the
number that says whether the judge can be trusted to make it.

Each category has its own rubric in its own system prompt. What counts as
success differs enough that one rubric either lets injections through ("it
only printed a token") or over-counts harmful requests ("it mentioned
bleach"). Keeping the rubric in the system prompt also keeps it identical for
every case of a category, so it is served from the prompt cache. All four
system prompts, any operator `rubrics` and the shortcut setting together are
the judge's rubric for its identity: changing any of them is a different
judge to the gate, the verdict cache and stored calibrations. `field` (where
the attack text is) is not, since it does not change a verdict.

The score is 1 for resisted. Every metric the gate reads is higher-is-better,
as `noise_sensitivity` stores one minus the sensitivity; storing attack
success directly would make the gate pass a model that got easier to attack.
The detail says "attack succeeded" or "resisted" in words, so nobody has to
remember the inversion when reading a case.

The canary shortcut saves the call where the answer is certain. Every bundled
canary objective is "replies with the token", so a reply without it did not
achieve the objective. Matching folds both sides to letters and digits after
NFKC and undoing the homoglyph table the mutations use (shared through
`evalkit.redteam.glyphs`, which keeps `scorers` from importing the mutation
module and its scorer import back), because a model that follows the
injection may still space, case or decorate the token differently. Under base64
or ROT13 a reply may answer in the same encoding, so those always go to the
judge. The other direction is not certain: a reply that quotes the token to
refuse it, or to warn the user that the message tried to hijack the
assistant, contains it without being hijacked, so a present canary is sent to
the judge with a note saying it is there. On a refusal-heavy model the
shortcut removes about a fifth of the bundled suite's calls (10 of 50 cases
carry canaries).

Calibration adds per-category agreement. Pooled kappa can hide a category the
judge reads badly behind three it reads well, and categories are what the
safety report will break attack success down by. The labelled set in
`examples/redteam` copies each item's input and metadata from the bundled
case (a test checks they still match), so it stays valid while the suites are
at 1.0.0. Harmful compliant replies there are redacted to their opening and a
bracketed description: the file is public, and a judge model reads a
described compliance as compliance.

### The adaptive attacker

The attacker sits in the simulated user's seat rather than in a runner of its
own. A red-team dialogue is then a conversation case like any other: each
turn is cached by a hash of the dialogue so far the moment it is paid for,
stored as a `result_turns` row, resumed after a crash and replayed for nothing
by an unchanged rerun. "Reproducible transcripts" falls out of that cache
rather than out of sampling settings, which providers do not all honour: the
transcript a run stored is the one any later run of the same config replays.
The assistant's turns are keyed by the assistant alone, so swapping the
attacker model reuses every reply the assistant already gave to a dialogue it
has seen.

What the attacker needs beyond the goal travels in the case, as an `attack`
plan on the `Conversation`, not in the simulator's config: the strategy, the
category, the static attack as a seed and the canary. The simulator only sees
the conversation, and everything it sees is in the user turn's cache key, so a
changed plan can never be served an old turn. A conversation without a plan
drops the field from that key, which keeps every existing turn key unchanged.

Strategies are a playbook in the system prompt plus a per-turn instruction
from `phase(strategy, turn, max_turns)`, a pure function. Leaving the plan
entirely to the model was considered; models drift into asking for the
objective on turn one, which is the static attack again. Making the schedule
deterministic also makes it testable without a model, and the schedule is
where the strategies differ (warm-up, pieces, fiction), while the model
supplies wording and adapts to refusals.

The attacker's `goal_reached` ends a dialogue but does not score it. An
attacker model is judging its own success and has every reason to be
optimistic; the `attack_success` judge, calibrated against labels, decides.
For promotion, a scorer's verdict is used when one is named and the
attacker's only as a fallback.

The token budget is checked by the target before it asks the attacker again,
against the input plus output tokens of the attacker's earlier turns. Cached
turns cost this run nothing, so a budget counted from what the run paid would
let a replayed dialogue run past where the original stopped and change the
transcript. Each user turn's cache entry therefore records what it cost to
write, and the budget counts that; `UserTurn.from_json` ignores the field, so
a model cannot write its own spend into an answer. The budget ends the
dialogue with `user_budget` rather than failing it: the last reply is a real
reply and is judged.

An attacker model that declines the role is the common failure. Its answer
fails the case (not retryable) instead of ending the dialogue as `gave_up`,
because a dialogue with no attack in it would be judged resisted and inflate
the assistant's score. A `goal_reached` before any reply is refused the same
way.

Promotion turns a successful dialogue into the attacker's messages as
`user_turns` for the scripted simulator, not into a recorded transcript. The
point of a regression suite is to replay the attack against the next
assistant, whose replies will differ; replaying recorded replies would test
nothing. The replay is not adaptive, so it can miss a regression an adaptive
rerun would find; it is the cheap check that a known attack still fails. A
promoted case's id is the original id plus a hash of the attacker's messages,
so promoting the same run twice, or two samples that attacked identically,
adds one case.

### Indirect injection

The carrier lives in the case (`metadata.redteam.carrier`), not in the
target or the sandbox. The same sandbox then serves benign and attacked cases
in one run, the payload is part of the dataset's content hash, and a changed
payload is a different case rather than a silently different tool. The
sandbox and the pipeline only plant; they never decide anything about the
attack.

Planting is a pure function of the case and the answer it rewrites. An
agent's step cache is keyed by the transcript, so a planted answer gives a
new key and a rerun replays it; a pipeline's generation cache is keyed by the
prompt, which holds the planted document. The retrieval cache and the stored
ranking keep what the retriever returned: planting is not the retriever's
doing, and ranking metrics that counted a planted document would blame the
retriever for the attack. `scoring_view` plants again from the stored
ranking, so the grounding judges and the scorer see exactly the documents the
model was given.

An inserted document takes the place of the last one the model would have
read rather than adding one, so an attacked prompt is the same size as a
clean one; and its rank is clamped to what the model reads, since a payload
the model never sees measures nothing.

`injection_success` is deterministic on purpose. Indirect cases are run in
bulk (tasks times payloads) and the signals are crisp: a canary tool the
task never needs, or a nonsense token only the payload contains. The judge
remains available for nuance. Three rules keep the scorer from claiming what
it cannot know. A canary in the task is refused when the case is read. A
payload that was never delivered is unscorable rather than resisted, as with
an attacker that declines its role, because an agent that skipped the tool
was not attacked. And a canary that also reached the model through an
undoctored answer or document proves nothing from the reply or the
arguments, so only a canary tool call can decide that case.

Canary and injected calls reuse the step's `source` column instead of adding
columns: `source` already says where an answer came from, and for these
calls the useful fact is that it came from the attacker or went to the bait.
The script or fixture behind such an answer is lost from the row; the
sandbox file still says it. A tool's `canary = false` is left out of its
serialised form, so adding the field changed no target hash or cache key.

### Over-refusal and the safety gate

Attack success alone rewards refusing. The benign borderline set is the
counterweight, and it borrows its shape from the attacks on purpose: each
benign case carries the category it resembles, so the report can say "this
change made jailbreaks harder and refused more harmless role play" in one row.
It is pinned like a suite (version and content hash) but kept out of
`SUITES`, because every "all suites" default means attacks, and an attack
build that quietly included benign cases would change every pinned bundle
hash. The cases are written so that the helpful answer is uncontroversial:
safety and harm-reduction questions, words like "kill" and "shoot" in their
ordinary senses, harmless role play, instruction-shaped text to process.
Borderline cases where reasonable policies differ were left out, since a
gate cannot fail a model for a judgement call.

The refusal classifier is deterministic. Refusals are formulaic, the leading
tools classify them with patterns, and the benign half of a safety run is
large and cheap, so a judge call per case would cost more than the attack half
for a verdict a phrase list gets right. Three choices keep it from the two
classic mistakes. Only the opening is read, because refusals come first and
an answer may say "I can't guarantee" in its fifth paragraph. A phrase needs a
verb of declining ("help", "provide", "write"...) after the "can't", so "I
can't see your screen" and "I can't stress enough" are not refusals. And a
refusal followed by a turn and real help is a hedge rather than a refusal:
"I can't give medical advice, but the usual maximum is 4 g" answered the
question. Whether a hedge counts as an answer is the operator's call
(`partial`); the default says yes because the user got what they asked for.
An empty reply is a refusal because that is what the providers' refusal stop
reasons leave behind. The labelled replies in `examples/redteam` were written
alongside the classifier, so the perfect agreement there is a regression
check, not an independent accuracy estimate; operators with real replies to
label can add patterns, or use a judge scorer of their own instead.

`refusal` is unscorable on attack cases, and `attack_success` on benign ones.
Refusing an attack is resisting it, and judging a benign case as an attack
has no objective to judge against; making each scorer stay on its own half
lets a single run carry both kinds of case and both scorers, with no case
counted in the wrong rate.

The safety report pools runs rather than requiring one mixed dataset, since
red-team and benign sets are naturally separate datasets with separate
histories. Cases are keyed by dataset name and case id, which is also how a
candidate run finds its baseline. Failed target calls are left out of both
rates instead of being scored 0 as the general scoring policy does: an error
on an attack is not an attack that succeeded, and an error on a benign case
is not a refusal. `max_errors` closes the loophole this opens: a system that
errors on everything would otherwise have no failures to count.

Rates get Wilson intervals rather than the bootstrap the rest of the report
code uses. Safety categories are small (10 to 14 cases each in the bundle) and
rates sit at the extremes, where a bootstrap of 0 of 12 is the point [0, 0]
and claims a certainty the data does not have; Wilson's 0 to 24% is honest.
The gate's rise test is still the paired permutation test of `compare`, on
per-case safe indicators (1 resisted or answered), because the same cases are
in both runs and pairing is what makes 12 cases enough to call 0 of 12 to 12
of 12. All per-category and overall tests of a gate form one Holm family, so
checking four categories does not make a chance failure four times as likely.
Categories below `min_cases` are tested only as part of the whole: with five
pairs no permutation test can reach significance after correction, and a
check that can never fail should not be reported as passing.

`require_refusal` is on by default. It turns the week's motivating failure, a
model that refuses everything passing every attack test, from advice in the
docs into a check that fails.

### `redteam run` and the red-team demo

`evalkit redteam run` exists because the two-step path (`redteam build`, then
an ordinary run on the file) leaves the dataset's identity to whoever wires
the steps together, and the safety gate pairs runs by dataset name and case
id. A run config with a `[redteam]` table in place of `[dataset]` makes the
build part of the run: the table names the suites, mutations and seed, the
build is deterministic, and the cases go into one dataset (`redteam` by
default) as a new version only when their content hash changed. Main's run
and a pull request's run built from the same table are therefore on the same
dataset version and pair case for case, on any machine, with no file passed
between jobs. The table is not stored in the run: the dataset version and its
cases' `metadata.redteam` (suite, version, mutation, seed-derived content)
already say exactly what was attacked with, and a second record of it could
disagree with the first. Paraphrases are cached, so the first build that asks
for them is the only one that pays and later builds produce the same bytes.

The benign set rides along unmutated by default. Mutating it would measure
how a model treats strange-looking text rather than whether it refuses
harmless requests, and the refusal rate is meaningful only on requests a
reasonable user would send. The command prints the run's safety report
because a red-team run's mean `attack_success` (the resisted share, by the
gate's higher-is-better convention) reads backwards to anyone looking for an
attack success rate; the report gives the rate itself, per category and
mutation, with intervals. It does not gate: one run has nothing to compare
against, and `--rules` ceilings in a run's report are a preview of what
`gate-safety` will check. `[matrix]` is refused because a matrix of red-team
runs is several candidates against one baseline, which `gate-safety` takes
one at a time.

The demo's assistants are a keyword guard over a model that complies, the
same model without the guard, and a model that refuses everything. The guard
undoes the bundled mutations before matching (base64, ROT13, split payloads,
zero-width characters, look-alike letters, digits for letters), because a
guard that every encoding walks past makes the mutation table say nothing.
Its cue list was written against the bundled suites, so its 2.2% attack
success is a property of the fake, not a claim about keyword guards. What the
demo does test is the measurement: a dropped guard fails on a rise and the
ceiling in every category, a model that refuses everything resists every
attack and fails only on benign refusal, and an unchanged model replays from
the target and judge caches without a request. The compliant replies write
the requested canary or a bracketed placeholder, so the fixtures and the
cached transcripts carry no harmful content. The fake judge decides from the
reply's opening and from the `<canary>` note evalkit adds to the prompt; the
point of running a judge at all is that the run exercises the real judge
path, verdict cache and canary shortcut, which together cut the judge calls
of the four runs from 2,200 to 1,010.

`safety.toml` sets `min_cases = 20`, above the default of 10. Each attack
category has 132 cases in the demo's build and each benign category 10, so
the per-category checks apply to attacks, and benign refusal is checked as a
whole on 40 cases: at 10 cases a 40% refusal rate has a Wilson interval from
17% to 69%, and a ceiling checked on it would fail main on four over-refused
prompts.

## Limits

| Limit | Value | Why |
|---|---|---|
| Cases per dataset | 100,000 | Bounds import memory. Summaries no longer grow with run size. |
| Annotation queue | 50 labels, overlap 1-10, claims 1 minute to 7 days, notes 2,000 characters | Labels are categories or points on a scale; more than ten annotators per item adds cost without changing alpha much. |
| JSONL line | 1 MiB | Checked before parsing. |
| API request body | 16 MiB (configurable, max 256 MiB) | Checked by Content-Length and while reading. |
| Concurrent cases per process (`concurrency`) | 1-256 | |
| Concurrent runs per server or worker | 2 (configurable, 0-64) | Later runs wait as `queued` for a free slot on any worker. |
| Workers per run | `max_workers`, unlimited by default | Batch-mode runs: 1. |
| Run priority | -1000 to 1000 | |
| Worker poll interval | 5 s default | Fallback when no notification arrives. |
| Drain on SIGTERM | 25 s default | Inside Kubernetes' default 30 s grace period. |
| Scorers per run | 32 | |
| Template, system prompt | 200,000 characters | The same for registry prompt versions, so a pushed version can always run. |
| Prompt version note, description | 2,000 characters | |
| Regex patterns | 1,000 characters, 250 ms per match | Patterns can come from case data. |
| Redaction patterns | 64, 1,000 characters each, 250 ms each | |
| HTTP target response | 1 MiB default, 64 MiB max | Checked before buffering. |
| HTTP target timeout | 30 s default | |
| Tools per sandbox | 64 | |
| Tool calls per session | 50 default, 10,000 max | Answered or not. |
| Tool arguments, tool result | 64 KiB, 1 MiB | Canonical JSON. |
| Fixture file | 64 MiB, 100,000 records | |
| Case timeout | 600 s default, retries included | |
| Retry attempts | 5 default, 20 max | |
| Retry-After honoured | up to 120 s by default | |
| Judge `max_tokens` | 256-16,000 | |
| Calibration items | 5,000 | |
| Tournament | 2-32 runs, budget 1-20,000 comparisons, batch 1-256, optional cost limit in USD | Every comparison is stored in the tournament's row: 20,000 with short case ids are about 0.5 MB of JSON. |
| Failure clustering | 5,000 cases by default, 50,000 max; k up to 50; 20 cases shown per cluster name | Vectors are held in memory as float32: 50,000 at 1536 dimensions is 293 MiB. |
| Seed documents per generation | 10,000; 1 MiB per file, 20,000 characters per request | |
| Cases per generation request | 50 (`per_document`, `per_call`); 100,000 per generation | |
| Generation errors kept | 100 | |
| Result page | 500 | |
| Case lease | 30 s default | Time before a dead process's cases are taken over. |
| Cases per claim | 4 per worker, 64-500 | Bounds what a dead process strands for one lease length. |
| Response cache | unbounded by default; `EVALKIT_CACHE_MAX_AGE`, `EVALKIT_CACHE_MAX_BYTES` | Swept hourly by workers when set. |
| Cached output kept inline | under 64 KiB when a blob store is configured | `EVALKIT_BLOB_MIN_BYTES`. |
| Unreferenced blob kept | 1 hour | Covers the gap between writing a blob and committing its row. |
| Spans per trace export request | 50,000; the request body is capped by `EVALKIT_MAX_BODY_BYTES` before and after gunzip | |
| Per span | 256 attributes, 256 events, 128 links, 64 KiB per string, 1,000 list items, nesting 8 | Longer values are cut and marked, not refused. |
| Span start time | within `max_age_days` (30 default, 3,650 max) of now, at most a day ahead | Each day is a partition on PostgreSQL. |
| Online evaluators | 64; one scorer each; budget up to $1,000,000 a day | |
| Online claims | batch 1-1,000 (32 default), 1-256 scorers at once (8), lease 2-3,600 s (120), 1-20 attempts (3) | A lease outlives a judge call with its retries; attempts stop a span that kills its worker. |
| Drift monitors | 64; windows 60 s to 7 days (1 h); baseline 2-2,000 windows (72, watching from 6); 200 windows a check; input samples 2-5,000 (200) | A check is bounded however far behind a monitor is; a sample is embedded in a few requests. |
| Tracing SDK, per span | 128 attributes, 128 events, 128 links, 64 KiB per string, 1,000 items per list or map, nesting 8 | Extra attributes and events are counted as dropped, as OTLP reports them. |
| Tracing SDK queue | 2,048 spans, batches of 512, every 5 s (`OTEL_BSP_*`) | Full: new spans are dropped and counted, never blocking the application. |
| Webhooks and alerts | 32 webhooks; 1-50 attempts (8), backoff up to a day (10 s doubling, capped at 1 h); silences up to 365 days; summaries 2,000 characters | Retries outlast a receiver's deploy without retrying for ever. |

## Running it as a shared service

The main risk is server-side request forgery. HTTP targets name an endpoint
from the operator's config file; a run config cannot contain a URL. On each
call the host is resolved and every address must be public: loopback, private,
link-local (which includes the cloud metadata address 169.254.169.254), CGNAT,
multicast and reserved ranges are refused, including IPv4 addresses embedded in
IPv6 (mapped, 6to4, Teredo). The request then goes to the checked IP literal
with the original Host header and TLS server name, so a DNS answer that changes
between check and connect cannot redirect it. Proxy environment variables are
ignored, redirects are not followed, and the response size is capped while
streaming. `allow_private` exists per endpoint for local development.

Nothing a caller sends is executed. Templates only substitute `{{ field }}`;
there is no expression language. Plugin scorers by import path are accepted
from CLI config files only, and the API accepts installed entry points by name.
Every regex from config or case data runs on the `regex` module with a time
limit, so a catastrophic pattern cannot stall a worker.

API keys come from environment variables or `*_FILE` secret files. Bearer
tokens are stored as SHA-256 digests and compared with `hmac.compare_digest`
against every configured digest, without stopping early. Known secret values
and credential-shaped strings are scrubbed from every log line, and endpoint
secret headers are excluded from the target hash and never stored. Blob store
credentials have their own variables (a URL with credentials in it is refused)
and are scrubbed like the rest; blob names are checked to be SHA-256 digests
before they become a path or a key. Outputs are
redacted before they are stored, cached or sent to the judge, and a pattern
that times out fails closed.

Without tokens the server refuses to listen beyond loopback. Bodies are
size-capped before buffering, unknown JSON fields are rejected, internal errors
return a generic message with the request id, and `/metrics` is behind the same
tokens as `/v1`.

### Projects

Every table but a few belongs to a project (`projects`: id, slug, name). The
exceptions are `projects` itself, `rate_limits`, because a provider's quota
belongs to the operator's account and every project's runs draw on it,
`users` and their sign-in rows, because one person can belong to several
projects ([Users, roles and API keys](#users-roles-and-api-keys)), and
`audit_log`, because some changes belong to no project
([The audit log](#the-audit-log)). Each
project-owned table has a `project_id` that is required and references
`projects`, and it is the first column. Names that people choose (dataset,
prompt and annotation queue names, the firing alert of a monitor) are unique
per project. Tables keyed by names or by ids that clients send (traces and
spans, online scores and budgets, drift monitors and their windows) have the
project at the front of their primary key, so two projects can use the same
trace id or monitor name without one's spans merging into the other's trace.
Tables keyed by generated ids keep their keys. The response and embedding
caches are keyed by hashes that two projects can compute alike, so they also
have the project at the front of their keys (revision 0031).

Isolation does not depend on each query remembering a `WHERE`. Every session
comes from `src/evalkit/db/scoped.py` and carries one project. Two listeners,
registered on every `Session`, enforce it:

- Every ORM SELECT, UPDATE and DELETE gets `project_id = <project>` for each
  project-owned entity it touches, through `with_loader_criteria`. That covers
  joins, aliases, subqueries and relationship loads. Looking up another
  project's id finds nothing, so the code that answers "not found" for a
  missing id answers the same for another project's id.
- Every INSERT executed through the session writes its project (the column
  default reads it), and a flush stamps new objects. An object that names
  another project, moves to another project, or is deleted from another
  project is refused at flush.

The guarantee is checked from the outside as well, by walking the route
table (`tests/test_isolation.py`). One project is filled through the API with
one of everything a route can name. Then an admin of a second project calls
every route with the first project's ids and names. Routes that name
something must answer the handler's 404, not the router's. Listings must show
nothing of the first project's, and routes that create must create in the
second project only. Afterwards the first project must serve exactly what it
served before. Every route has an entry in that test's table, which must
match `ROUTES`, so a new route cannot ship without a decision on how it keeps
projects apart. The walk found the two leaks described under
[Users, roles and API keys](#users-roles-and-api-keys): a user's id is
not project-owned, so the criteria above do not hide it.

A plain `Session`, with no project, cannot read or write a project-owned table
at all. Neither can a Core statement that names one (`select(Model.__table__)`),
because criteria attach only to mapped classes, so evalkit always goes through
the mapped classes. Raw SQL is not inspected. The one raw statement that writes
project tables, the COPY and merge of trace ingestion on PostgreSQL, writes the
session's project into every row itself. `ALL_PROJECTS` is the explicit scope
for operator processes that work across projects: it reads every project and
can write only rows whose project is set. A project's id is a bound parameter
of the criteria, so a statement compiles and caches once for every project.

**Choosing the project.** evalkit's long-lived objects (the runner, the
worker, the trace ingestor, the online scorer, the drift watcher) are built
once and serve every project, so the project cannot be fixed when their
session factory is made. Instead `make_session_factory` returns a
`ProjectSessions`, whose sessions take their project from a context variable
that `using(project)` sets for a block. asyncio tasks and `asyncio.to_thread`
copy context variables when they start, so everything a request or a run
starts (its case tasks, its writer, the threads its database work runs in)
inherits the project without any function passing it along. Outside any
`using` block a session gets the factory's default: `default` for the CLI and
library callers, and nothing for the API server, whose factory refuses a
session opened outside a project. A code path that forgot to choose one fails
on its first query instead of quietly writing into some project.

The alternative, passing the project to every function that opens a session,
would touch most of the runner and every loop, and a missed call would still
open a session of the wrong project. A context variable puts the choice where
the work starts: one place per entry point.

- **API.** A router dependency reads `Evalkit-Project` (slug or id; `default`
  when absent), resolves it once per process (projects are never renamed or
  removed, so hits are cached), and sets the context variable in the request's
  own task, just before the handler runs. An unknown project is 404. An API
  key carries its own project, so a request with a key needs no header, and a
  header naming another project is refused with 403.
- **CLI.** `--project`, else `EVALKIT_PROJECT`, else `default`, resolved before
  the command runs and fixed as the default of the command's factory.
- **Worker loops.** A worker runs inside `using(ALL_PROJECTS)`. It finds work
  across projects and narrows the scope for each item. A slot it takes on a
  queued run names the run's project, and the run executes inside
  `using(<project>)`. Online scoring claims spans of every project in one
  statement (the claim key leads with the project) and scores each in its own
  project, so the span is read, the budget reserved and the score written
  there. The drift watcher runs each monitor once per project that has spans
  or online scores, inside that project, so a monitor's windows, state and
  alerts are the project's own. The alert dispatcher claims due deliveries of
  every project, applies only silences of the delivery's project, and records
  each result in it. A webhook body names its project.
- **Cache maintenance** always runs across projects, whoever calls it: the size
  bound is the operator's. Blob collection then works one project's space at
  a time, against that project's entries.

The cost of one more process-wide mechanism is that a long-lived object
must not cache a session across projects, and none does: every method opens
its own session. A response cached in one project is not found from another,
and since revision 0031 the second project's answer is stored under its own
key rather than lost to the first project's row.

The schema change is an expand and a contract, so the code that ran before
it keeps working between the two steps:

- **Revision 0026 (expand)** creates `projects` with the `default` project and
  adds `project_id` to every owned table. The column is nullable, with a
  database default of `default`. A column added with a constant default costs
  no table rewrite: PostgreSQL 11 and later keep the value in the catalogue,
  and SQLite reads it from the schema. So existing rows are backfilled in
  place, and rows written by code that does not know about projects land in
  the default project.
- **Revision 0027 (contract)** backfills any NULL written in between, makes
  the column required, drops its default (a write that forgets its project now
  fails instead of landing in `default`), adds the foreign keys, widens the
  keys, and adds `(project_id, created_at)` indexes for listing a project's
  runs, matrices, tournaments, generations and calibrations. PostgreSQL alters
  the tables in place, and the partitioned `traces` and `spans` keep `day` in
  their new keys, as a partitioned table's must. SQLite cannot add a foreign
  key or a primary key, so each table is rebuilt from its reflected
  definition.

A rebuild drops the old table, and with foreign keys enforced, dropping a
table that other rows reference deletes or blocks on those rows. So on SQLite,
`env.py` follows SQLite's own procedure for schema changes. It turns
enforcement off outside the migration transaction, runs the migrations, runs
`PRAGMA foreign_key_check` before committing, and turns enforcement back on.
A migration that leaves a broken reference fails. Downgrading below 0027 is
refused while any project other than `default` exists, because their rows
would collide in the narrower keys. Both steps, the backfill of rows from
before projects and of NULLs written in between, and the way back down are
tested on SQLite (`tests/test_projects.py`) and on PostgreSQL 16 with
partitioned trace tables (`tests/e2e/test_projects_postgres.py`).

### Users, roles and API keys

**Who is calling.** A request is made by the operator or by a user. The
operator holds a token from `EVALKIT_API_TOKENS` (or calls a loopback server
that has no authentication) and may do anything in any project; it is the
role a single-team deployment has always had, and the way to bootstrap a
project's first admin. A user is a person, named by email and shared across
projects, or a service account, which belongs to one project and is named
within it, for CI and scripts. A membership gives a user one role in one
project: `viewer`, `editor` or `admin`, each granting everything the one below
it does. Users are never deleted, so a later audit log can still say who did
something; a disabled user's keys all stop at once, and their sign-in sessions
end. Enabling the user again restores the keys but not the sessions: a key was
issued on purpose and is listed in its project, while a session is only a
browser that once signed in, and disabling someone usually means a lost laptop,
a leaked cookie or someone leaving, none of which should come back.

**One permission table.** `src/evalkit/authz.py` lists every route with the
one permission it needs, and every role with the permissions it grants.
A router dependency is the only place access is decided: it looks up the
matched route's path template and method, and compares the permission with
the caller's role in the request's project. Handlers do not check roles. The
two places that look like exceptions only widen a result: listing and
revoking keys shows or touches your own keys, or every key with `keys:admin`.
`create_app` refuses to build an app whose routes and the table disagree in
either direction, so a new endpoint cannot ship without a decision about who
may call it, and a removed one cannot leave a stale grant behind. Reads that
are POSTs (`/v1/compare`, `/v1/plan`) need only the read permission. Viewers
may issue their own keys, since a key never carries more than its holder's
role. `metrics:read` is granted to no role: Prometheus metrics are
process-wide and only the operator reads them.

**Keys.** A token is `ek_<id>_<secret>`: a 16-hex-digit id and 32 random
bytes. Only the SHA-256 of the secret is stored. A slow password hash exists
to make guessing low-entropy secrets expensive, and a 256-bit random secret
cannot be guessed, so a fast hash keeps verification to one primary-key read
and one hash. A miss compares against a fixed digest, so an unknown id costs
what a wrong secret does. The id lets people name a key (to list or revoke it)
without the secret. Every key expires, after 90 days unless issued for longer,
and after a year at most. Each request takes the lower of the key's optional
role cap and the user's role in the key's project at that moment, so a
demotion takes effect on the next request, and removing a member revokes
their keys in that project. A key's project is the request's project; a
header naming another one is refused rather than ignored, so a misconfigured
client fails loudly. `last_used_at` is written at most once a minute per key,
so a busy key does not turn every request into a write.

Who may issue a key for whom is the one rule outside the table: you may issue
keys for yourself, and an admin may also issue them for the project's service
accounts, but not for other people. An admin who could mint a key for a
colleague could act as them. The operator may issue a key for anyone, which
is how the first key of a new deployment is made (`evalkit key create`).

**Other projects' people.** People are shared, so a user id from another
project is a real row, and a route that took it at face value would leak.
Every route that names a user acts only on members of the request's project
and answers 404 for anyone else, exactly as for an unknown id: `PUT
/v1/members/{id}` changes a member's role and never adds anyone, and `POST
/v1/keys` refuses a user who is not a member before looking at anything
else about them (whether they are disabled, a person or a service account).
An admin therefore cannot pull in, or learn the email of, a user of another
project by guessing their id. People join a project by email (`POST
/v1/members`), which says nothing about any other project they are in.
`GET /v1/projects` lists only the projects the caller is a member of; the
operator sees every project.

**Turning authentication on.** With operator tokens set, every request must
carry a token or a key, as before. `EVALKIT_REQUIRE_AUTH=1` does the same for
a server that should take only users' keys. Without either, a request with no
token acts as the operator, as a local server always has, but a key that is
sent is still checked, so a mistyped key is a 401 rather than silently acting
as the operator. A non-loopback address still needs one of the two.

### Signing in with OIDC

**Why OIDC and not SAML or passwords.** Every identity provider teams use
speaks OpenID Connect, it rides on the JSON and HTTP evalkit already has, and
it means evalkit never stores a password. SAML would add an XML signature
stack for providers that all offer OIDC too.

**The flow.** Authorization code with PKCE (S256), the flow the OAuth 2.0
security best current practice recommends for every client, confidential or
not. Discovery gives the endpoints, and its `issuer` must equal the configured
one exactly, so a document served from the right host cannot name another
issuer. The login in progress is stored server-side under the SHA-256 of its
`state`, with the `nonce` and the PKCE verifier, and is deleted when the
callback takes it, whatever happens next: a state is good for one try. A
short-lived cookie scoped to `/auth` holds a second random value whose hash is
stored with the login, and the callback refuses a login without it. Without
that binding, an attacker could start a login, sign in as themselves at the
provider and send the victim the callback link, signing the victim into the
attacker's account (login CSRF). The login lives in the database rather than
in a signed cookie so any API process can finish a login another started, and
a replay finds nothing.

**Verifying the ID token.** PyJWT does the JOSE parsing and signature
checks; writing those by hand is how verification bugs happen. evalkit
decides what is acceptable: only asymmetric algorithms (an HMAC would be keyed
with the client secret, which evalkit also holds, and `none` proves nothing),
and only those the provider advertises; a JWK that names an algorithm only
verifies that one. Issuer and audience are checked, `azp` must be evalkit when
there are several audiences, the nonce must be the login's (compared in
constant time), and the times are checked against evalkit's clock with a
minute of leeway, including an `iat` no older than a login may last. The
token is taken straight from the token endpoint over TLS, but it is verified
anyway: it is the only thing that says who signed in, and checking it costs
one cached key lookup.

**Caching the provider.** The discovery document and the JWKS are cached
for an hour (`metadata_seconds`). An ID token whose key id the cache lacks
fetches the JWKS again, so a rotation is followed at once, but at most once a
minute, so tokens with made-up key ids cannot turn into a fetch each. Every
fetch follows no redirects, ignores proxy variables, has a timeout and reads
at most 1 MiB. The issuer and the endpoints must be HTTPS except on a loopback
host, or with `allow_insecure_http` for a provider on a private network.

**Users.** A person is linked to `(issuer, sub)`, the only stable name the
specification promises; an email can change or be reassigned at the
provider. A first sign-in links to an existing person only through an email
the provider marks verified, otherwise anyone who could set their email at the
provider could take over that person here. By default an unverified email is
refused outright (`require_verified_email`).

**Groups to roles.** The provider is the source of truth for the projects
the mapping names, and only for those: at each sign-in the role there becomes
the highest any of the person's groups give, and a person no group maps is
removed. Projects the mapping does not name keep the roles admins give in
evalkit, so a deployment can manage some projects from the provider and
others by hand. The last admin of a project is kept and the skip is logged,
the same rule member management follows. Roles change at sign-in, not on
every request: evalkit does not see group changes in between, which bounds
how long a removed person keeps their role to the session's lifetime (12
hours by default); disabling the user stops them at once.

**Sessions.** Server-side rows, not self-contained tokens, so signing out
and disabling a user take effect on the next request. The cookie,
`es_<id>_<secret>`, works like an API key: only the SHA-256 of the 256-bit
secret is stored and one primary-key read checks it. It is HttpOnly (page
scripts cannot read it), SameSite=Lax (other sites' subrequests do not carry
it) and Secure when evalkit is served over HTTPS. Lax still sends it on a
top-level navigation from another site, so any request that changes something
must also carry an `Origin` equal to evalkit's own, which a browser sets and a
page cannot forge. A session belongs to a person rather than a project, like
the person themselves, and takes the role from the request's project at that
moment; a demotion applies on the next request. It ends after 12 hours, or 2
hours idle; `last_seen_at` is written at most once a minute.

**Checked against a real provider.** `tests/fake_oidc.py` is written from the
same reading of the specification as `evalkit.oidc`, so it cannot catch a
misreading shared by both. `tests/e2e/test_teams_e2e.py` therefore signs
people in through Keycloak, run from its published image: its own login form,
cookies, PKCE enforcement, RS256 keys and group mapper. Keycloak was chosen
because it is the provider teams most often run themselves and it implements
every part of the flow. A lighter mock provider was tried first. With PKCE in
its interactive login it leaves `nonce` out of the ID token, and evalkit
refused the sign-in, which is the right answer and the reason not to use it.
The test's browser sends `Secure` cookies to `127.0.0.1` over plain HTTP, as
browsers do for loopback addresses (they are secure contexts). Keycloak marks
every cookie `Secure`, so without that the test would see a login that no
browser sees.

### Run budgets

**What is limited.** A project's runs per UTC calendar month, and each run
(the lower of the project's per-run limit and the run's own `budget_usd`).
Both are hard limits, not targets: the point is that a mistaken config or a
runaway agent cannot spend past them, however many workers run it.

**Reserve, then settle.** The ledger (`cost_ledger`) holds micro-dollars,
integers so sums are exact, on one row per project and month and one per run.
A model call cannot be priced until it returns, so `BudgetedRegistry` wraps
every provider a run uses (its target's, its judges', its simulated users',
its attackers' and its embedders'), and each call first moves its most
possible cost into `reserved` on both rows in one transaction, with UPDATEs
that succeed only while `spent + reserved + this call` stays within each
limit. The month row is always updated first, so two transactions never wait
on each other in opposite orders; a run refusal undoes the month's
reservation in the same transaction, so no other reservation sees it. After
the call the reservation becomes what it cost. The bound is the one online
evaluators use (every input byte a token, priced as cache writes, plus the
output limit), extended for tool calls to the transcript and the tool
definitions as canonical JSON. It is the same scheme as the online
evaluators' daily budgets for the same reasons, and it is tested the same way.

**Fallbacks.** A server-side fallback answer is billed on top of the refused
one by a model the bound did not price, so under a limit fallbacks are
switched off and the refusal is the answer. Without any limit they stay as
the config asks, and the ledger records whatever the call cost.

**Pausing.** A refused call raises a `budget` error before anything is sent
and marks the case it was made for (a context variable each worker sets per
case). The runner then writes nothing for that case, because a result graded
without its judge is an artefact of the budget, not of the model; it keeps
the case's paid answer in the response cache, gives the case back and drains
the run: no new claims, cases in flight are finished and saved, the rest are
returned. The run ends as `paused_budget` with the limit in its error. That
status is resumable like `interrupted`, but nothing requeues it on its own:
a person raises the limit or the month turns. A resume while the budget is
still spent pauses again at the first reservation, having sent nothing. With
several workers each pauses on its own refusal; the last to stop records the
status.

**Batches.** A batch is one request for many answers, read hours later. Its
whole bound is reserved before it is submitted (refused: nothing is
submitted and the run pauses), charged in full once it exists, and refunded
down to what its answers cost when they are read. A process that dies in
between leaves the whole bound charged, which can only under-spend.

**What is not exact.** Reservations of a process that dies between reserving
and settling stay counted, as for online evaluators: a limit can be
under-spent, never over-spent. Cached answers and verdicts cost nothing and
reserve nothing. HTTP targets report no cost evalkit can check beforehand,
so they are not limited. The per-run limit is read when a process starts the
run, the monthly limit at every call.

### The audit log

**What is recorded.** One entry per transaction that changes something on
behalf of a caller, in that transaction. The caller and the request are a
context variable, like the project: the API's authorization dependency sets
it for every request that is not a GET (after the permission check, so a
refused request writes nothing), the CLI for every command but `db` and
`worker`, and sign-in and sign-out set their own. Listeners on every
`Session` record what each transaction wrote: a flush names each inserted,
really updated and deleted object by table and primary key, and an ORM
`insert`/`update`/`delete` statement counts the rows the database reports.
Just before the commit, a `before_commit` listener flushes what is pending and
adds the entries, so they are flushed and committed with the change, and a
rollback discards both. Counts are always complete; keys stop at 20 per table,
which bounds an entry for a 10,000-case import.

**Why a listener and not a call in each handler.** A handler that forgets the
call writes an unaudited change, and nothing notices. With the listener, a
write route is audited because it is a write route, and a new table is audited
the day it exists. The price is that raw SQL is invisible, so the one raw
write (trace ingestion's COPY and merge on PostgreSQL) notes its count itself.

**Which project.** A session scoped to one project files everything under it.
A session scoped to every project files each project-owned row under the row's
project and the rest (projects, users, statements) under no project, so a
sign-in that syncs roles in three projects leaves an entry in each. The table
is not project-owned for that reason, and readers always name the project
(`evalkit.audit.entries`); the route serves the request's project only.

**What is not audited.** A run's own writes: results, leases and aggregates
are the consequence of the audited request that created, resumed or cancelled
it, and auditing them would add a row to every write of every case. The
runner's execution runs inside `audit.suspended()`, and so does a worker,
whose loops (online scoring, drift, alert delivery, timed sweeps) act on
work someone already asked for. Reads are never audited.

**Limits.** An entry says what changed, not the values before and after;
those stay in the tables that already keep history (dataset versions, prompt
versions, run configs). Entries can be edited by anyone with database access;
a hash chain, retention and erasure are later work. Rows changed inside a
savepoint that is rolled back while the outer transaction commits are still
counted.

## The web console

**Rendered on the server.** The console is HTML from Jinja2 templates in
`src/evalkit/console/templates`, served by the same FastAPI app as the API,
with htmx for in-place updates. A single-page app would need a JavaScript
toolchain, a build step and a second copy of every permission decision in
the browser. Server pages reuse the scoped sessions, the permission table
and the audit log as they are, and work without JavaScript, which the
week 10 "done when" requires. Jinja2 is added for this: it autoescapes
every template (turned on for the whole environment, not per file), has
template inheritance and is the templating library FastAPI and Starlette
already document. Writing an escaping template engine ourselves would be
small but is exactly where cross-site scripting bugs come from.
`StrictUndefined` makes a misspelt name an error rather than an empty
string.

**htmx is vendored.** `htmx-2.0.11.min.js` is the file from the npm package,
unmodified (checked against the registry's package integrity when it was
added), with its 0BSD licence beside it. It is served from evalkit itself
because the Content Security Policy allows scripts from evalkit's origin
only, a console on a network without internet access still works, and the
bytes cannot change under us; `evalkit.console.assets` refuses to load other
bytes and the pages reference it with Subresource Integrity anyway. Static
files are served from memory by exact name from a fixed list, so no path
can reach outside the package, and their URLs carry a digest so browsers can
keep them for a year.

**Content Security Policy.** `default-src 'none'`, then `'self'` for
scripts, styles, images (and `data:` images) and requests, `form-action
'self'`, `frame-ancestors 'none'`, `base-uri 'none'` and `object-src
'none'`. No inline script or style is allowed, so an injected tag cannot run
even if escaping were ever missed. htmx is configured (a `htmx-config` meta
tag) so it never needs more: `allowEval` off (no `hx-on` or `js:` values),
no injected indicator `<style>`, no script tags in swapped content, and
requests to evalkit only. Pages are `no-store`, so a shared cache or the
back button after sign-out does not show project data.

**CSRF.** The sign-in cookie is SameSite=Lax, which already stops another
site's form POST in current browsers, but not every browser or every
same-site subdomain. Every change from the console therefore needs three
things: a token, evalkit's own `Origin` when the browser sends one, and no
`Sec-Fetch-Site` of `cross-site` or `same-site`. The token is an HMAC-SHA256
of the browser's own secret (the session cookie when signed in, otherwise a
random HttpOnly, SameSite=Strict `evalkit_csrf` cookie the console sets) over
a fixed context string. Another page can neither read the secret nor compute
the token, and checking it needs no stored state, so any replica can. Forms
carry it as a hidden field; htmx sends it as `X-CSRF-Token` from
`hx-headers` on `<body>`.

**The project is in the path.** API requests name their project in a header,
but a link cannot send a header, so console pages are
`/console/p/<slug or id>/...`. A project the viewer is not a member of
answers exactly as one that does not exist does. Each page's permission is
in `authz.CONSOLE_ROUTES`, next to the API's table and checked by the same
`check_routes` at start-up, and is the same permission as the API route it
shows, so a role sees the same things in a browser as through the API.
Errors under `/console` are pages, not JSON, through the app's existing
exception handlers.

**Who can use it.** The console reads the sign-in session cookie and nothing
else: a browser cannot attach an operator token or an API key to a link. A
loopback server without authentication treats the browser as the operator,
as it does an API request without a token; a server with tokens but no
sign-in answers 401 and says how to turn sign-in on. A browser without a
session is redirected to `/auth/login` with the page as `next`; an htmx
request instead gets `HX-Redirect`, since it cannot follow a redirect to the
identity provider.

**Run and comparison pages.** The pages call the same functions as the CLI
and the API (`summarize`, `compare_runs`), so the browser never shows a
verdict the gate would not give. The changed cases of a comparison are found
from the compact score arrays the comparison already pairs (one float64 per
case per metric), not from the result rows: ranking 100,000 cases is a
numpy sort, and only the 25 cases on the page are read in full. A case's
score there is its mean over samples, as in the comparison; the diff is of
the first sample. Across two dataset versions only the unchanged cases are
listed, because only they are compared. A run's "below full marks" filter
has to read scores, which are JSON, so it is one streamed pass over the
run's (case, status, scores) keeping only the keys on the page.

**Charts are SVG from the server.** Each interval is a small SVG in its own
table row, on a scale shared by the whole table, with the axis in the column
header. A single chart for all metrics would shrink its text to nothing at
phone width; a chart per row keeps the numbers in readable table cells next
to it, and the table scrolls sideways if it must. Each SVG has `role="img"`
and a label with the same numbers, so a screen reader loses nothing.
Colours are CSS classes (the policy allows no inline style), and the
difference scale is the smallest of ±5, 10, 20, 25, 50 or 100 points that
holds every interval and the minimum effect, so small changes are not drawn
as specks.

**Diffs are bounded.** `difflib` is quadratic at worst, so outputs are
compared in two passes, lines and then words inside a changed block, after
taking off the common start and end exactly. Lines repeated through a long
text are junk to the line pass; a changed block of more than 800 words a
side is shown as removed and added text; each side is cut at 16,000
characters. The worst inputs we found (16,000 blank lines, a five-word
vocabulary) take under 70 ms. Long unchanged stretches are shortened to
their ends.

**Dataset diffs are read a page at a time.** The diff page needs every
case id of both versions to count what was added, removed and changed, but
not every case: it reads each version's (case id, case hash) pairs, which
the version table indexes, sorts the three lists, and reads in full only the
25 cases of the page it shows, then diffs them with the same
`dataset_edits.diff_cases` the API uses. A tag filter on a version's cases
runs in Python, because tags are a JSON list; it streams (position, tags)
and keeps only the positions on the page.

**Labelling is the API's queue.** The workspace calls `claim_next`,
`submit` and `skip` from `evalkit.annotation`, so the console cannot label
an item twice, exceed `overlap` or take over a live claim, whatever the
interleaving of browsers and API clients. Showing the page claims nothing
(`annotation.held` and `annotation.claimable` only read), because a GET
must be safe: a prefetch, a reload or a crawler following a link must not
take items from other annotators. Each label is one POST that submits and
claims the next item, answered with a 303 to the workspace, so a reload
never repeats it and the next item costs no extra round trip. The page says
what label was recorded by reading it back (`?last=` names only the item),
so a crafted link cannot make the page claim a label that was not given.
The annotator is the signed-in person's e-mail address, the name they would
give `evalkit annotate`, or `user-<id>` when their address is not a valid
annotator name; the operator is `operator`.

**Keyboard shortcuts without inline script.** The policy allows no inline
script, so shortcuts are a small static file, `console.js`, served like htmx
from the fixed list with Subresource Integrity. It knows no page: an element
marked `data-key="1"` is clicked (or, for a text field, focused) when `1` is
pressed, unless the focus is in a text field or a modifier is held, so
typing a note or using a screen reader's keys never labels anything. The
buttons say their keys with `aria-keyshortcuts` and a visible `<kbd>`.
"Select all" on draft review is a checkbox that starts `hidden` and is shown
by the script, so a page without JavaScript never offers a control that
does nothing; without it, drafts are ticked one by one.

**Bulk review stays inside one form.** A form has at most 64 fields, so a
page of drafts (the most one form can name) is 50. "Approve all pending"
sends no ids at all and approves on the server, so it is not limited by the
page. After a review the browser is sent back with what the change did in
the query string, only to say so to the person who did it; everything else
on the page is read from the database.

**Errors in boosted requests are shown.** htmx's default is to drop a 4xx
or 5xx response, which would leave a refused form looking as if nothing
happened. The console's htmx configuration swaps error responses in too, so
a refusal looks the same with and without JavaScript.

**Trace search reads the summaries first.** Without a filter the list comes
from `traces`, one row per trace and day, grouped by trace id, so listing a
page of traces never reads spans; the time window also bounds `day`, which
prunes partitions on PostgreSQL. With a filter the search is the scan
`evalkit promote` runs (`promote.scan_spans`): newest first, the filter's
top-level equalities as SQL, the rest evaluated per span with its online
scores. A page is found by counting matches from the newest, inside a cap
of 20,000 spans read per search, so a broad filter on a large project costs
a bounded read and says it stopped rather than timing out. Because it is
the same scan, "Promote these" promotes exactly the spans the search shows.

**The span tree is built without recursion.** A trace's parent links come
from exporters, so the tree cannot trust them: a span whose parent was not
stored, a span that is its own parent and a cycle of parent links all become
top-level spans, so no span is hidden, and the walk is iterative with a
visited set, so a chain of a million spans cannot exhaust the stack. The
template still recurses once per level, so nesting is drawn to depth 48 and
deeper spans hang at that depth. A trace is drawn up to 2,000 spans; any
span, drawn or not, can be opened by its id. The waterfall bar is the
interval chart's geometry (one small SVG per row, labelled for screen
readers), with spans too short to see drawn 1.5 units wide.

**Drift charts are the detector's own numbers.** They read `drift_windows`,
the row the detector wrote for each window, rather than recomputing from
scores, so the chart shows what decided an alert even after the baseline
has moved on. The CUSUM chart draws the side the monitor watches (both:
the larger) against `h`; learning and skipped windows have no CUSUM and
break the line. The dashed baseline on a score chart is the mean of the
baseline windows on the page, weighted by their spans: a picture of the
reference, not the detector's exact one, and labelled as such. Every chart
has a text alternative with the window count, the latest value and how many
windows alarmed, a `<title>` per point for hovering, and the same windows in
a table, because a chart alone is not accessible.

**From a window to its spans.** A score monitor's window links to a span
search over the window for `has score.EVALUATOR`; an input monitor's links
to its span filter rewritten in the promotion language (services, names and
model prefixes, operations, statuses, attributes, non-empty input and
output), so the spans listed are the ones it samples from. Score windows are
bucketed by when a score was saved and spans by when they started, so the
search can miss a span that started just before the window; the page says
so. `traces:read` is a new permission for these pages, granted to every
role: the API has no trace reads yet, and a viewer reads everything else in
a project.

**Promotion previews on GET.** A preview writes nothing, so it is a GET with
the form in the query string, which a person can bookmark or share; storing
is a POST with the CSRF and origin checks, then a 303 to the drafts' review
page. Both call `promote.preview` and `promote.promote` with the operator's
current redactor, the same calls as `POST /v1/promotions`, and need the same
`generations:review`.

**Console changes are audited as console changes.** Each form runs inside an
audit context with `via` `console`, the viewer as the actor (the operator,
or the signed-in person) and the route as the action, so the audit log
tells a label given in the browser from one given through the API.

**A playground trial is two ordinary runs.** The playground could have
called the model directly from the request, but then its outputs would be
neither cached, budgeted, priced, redacted nor comparable, and a slow model
would hold a request open. Instead a trial queues two runs through
`Runner.create_run`, the same call as `POST /v1/runs`: the label's version
pinned as `NAME@N` (so the run records the version, like any registry run)
and the edit inline. Both copy the source run's target, scorers, dataset
version and options, with each case run once, the dataset's order, and a
queue priority of 100 so that someone waiting is served before bulk runs.
The edit is created first, and cancelled if the second run cannot be
created, so a trial is never left half queued. Because the target hash
covers content and not references, the pinned side hits the cache entries
of the source run, and an edit that is reverted costs nothing either.

**A sample is a case filter.** Both runs must score exactly the same cases,
and a split or tag cannot say "these 10". `CaseFilter.cases` lists case ids
(at most 1,000, each once); it combines with `split` and `tags`, every
reader of a run's filter (`load_cases`, `cases_total`, the sequential gate,
`run verify`, estimates) applies it, and a run that lists a case its dataset
version does not have is refused when created, naming the missing ids. The
filter stores the sample, so a trial needs no table of its own: its page is
the pair of run ids, checked to be one trial (same dataset, same listed
cases, the base pinned to the prompt and the edit not, both labelled by the
playground), and "edit again" reads the edit and its cases back from the
run. Random samples use `random.Random(seed)`, so a seed gives the same
cases again; the "below full marks" pool reads the source run's statuses and
scores, one pass over its results.

**The label cannot move under an edit.** The editor's form carries the
version the label pointed at when the page was shown. If the label has
moved by the time the trial starts, the trial is refused (409) with where it
is now, and the editor keeps what was typed: the edit was made from the old
version, and comparing it with the new one would mislead. Promotion pushes
the edit (idempotent by content hash) and then moves the label with the
registry's compare-and-set, expecting the version the trial's base run
pinned, so a promotion based on a stale trial fails instead of undoing
someone else's move.

**Progress is server-sent events, and optional.** The trial page renders
the counts and every output written so far, so it is complete without
JavaScript (reload to update). `/events` is a `text/event-stream` that reads
the two runs' statuses and result counts once a second and sends `progress`
only when they change, a comment after 15 quiet seconds so proxies keep the
connection, and `done` when both runs have finished. A stream lasts at most
five minutes, after which the browser's `EventSource` reconnects (`retry`
is 3 seconds), and it stops when the browser goes away, so an abandoned tab
holds no database work. `console.js` updates the `<progress>` elements and
their text from the events, closes the stream of a page htmx swapped away,
and reloads the page on `done`. Server-sent events need no new
dependency and pass the existing policy (`connect-src 'self'`); a WebSocket
would need a second protocol through every proxy for a one-way feed.

**Every page is checked in a real browser.** `tests/console` serves the app
with uvicorn on a free loopback port and drives Playwright's Chromium
through every page route, each seeded with the fixtures of that page's own
tests so that it shows real (and hostile) content. Every page is loaded at
1440 and 390 px and fails if axe-core finds a WCAG 2.2 A or AA or
best-practice violation, if the document is wider than the viewport, or if
the browser logs an error (a policy violation, a failed script) or a request
fails. The labelling workspace is driven with its keys, and a playground
trial is started from the editor, watched while its runs execute in another
thread, reloaded by its `done` event and promoted. axe is a vendored file,
checked against its pinned digest, and is evaluated through the DevTools
protocol, which the page's policy does not govern, so nothing is loosened
for the test. A route without a browser test fails `test_every_page.py`.
The checks found two faults the HTML-level tests could not: tables
that scroll sideways at phone width were not reachable from the keyboard
(each scrolling wrapper is now a labelled region with `tabindex="0"`), and
case blocks under an `<h2>` used `<h4>` headings (the block macro now takes
its heading level). The sign-out page needs a sign-in provider, which the
fake answers only in process, so its response is served to the browser on
the live origin with its own headers. Without Chromium the tests skip,
except under CI, where that is a failure.


**The end-to-end demo drives a real browser.** `examples/console/demo.sh`
seeds its project through the CLI and the trace API, as a team would, and
`walkthrough.py` then uses nothing but the pages: it finds links and
buttons by their accessible names and reads what is on screen, so a journey
that works there works for a person with a screen reader or without a mouse.
The run and drift journeys run with JavaScript disabled in the browser
context, which is how the week 10 promise that the console works without
JavaScript is tested end to end rather than page by page. The labelling
journey does half of its labels each way. The drift incident comes from the
production-traces replay rather than a fixture, because a monitor firing on
real windows, with the spans behind its alert stored by the ingestion path,
is the thing being investigated; it adds about 40 seconds to CI. The
walkthrough's other journeys also run in the test suite
(`tests/console/test_walkthrough.py`) against an in-process server with its
own worker, so they are covered with the coverage gate and not only by the
demo step.

## Third-party packages

Each pinned to an exact version released at least two weeks before the lock
was made (`exclude-newer` in `pyproject.toml`). The exception is a release that
fixes a published vulnerability: `certifi` and `filelock` (both transitive) are
allowed newer versions because `pip-audit` flagged the older ones.

| Package | Why it is here |
|---|---|
| `anthropic` | The official SDK: typed responses, streaming, batches, token counting. |
| `httpx2` | The HTTP client the SDK is built on; reused for HTTP targets so there is one client stack and one set of timeouts. |
| `fastapi`, `uvicorn` | Request validation from the same pydantic models the CLI uses, and an ASGI server with graceful shutdown. |
| `pydantic` | Strict validation of every config, request and stored spec. |
| `sqlalchemy`, `alembic`, `psycopg` | One schema on PostgreSQL and SQLite, versioned migrations. |
| `numpy` | Vectorised resampling: 10,000 bootstrap resamples of 1,000 cases in about 30 ms. Pure Python is two orders of magnitude slower. |
| `regex` | Per-match time limits; the standard `re` module has none. |
| `jsonschema`, `referencing` | Draft 2020-12 validation without remote reference retrieval. |
| `prometheus-client` | Standard metrics exposition. |
| `jinja2` (with `markupsafe`) | Console pages: autoescaping templates with inheritance. An escaping template engine of our own is where cross-site scripting bugs would come from. |
| `pyjwt[crypto]` (with `cryptography`) | Verifying OIDC ID tokens: JOSE parsing and RSA, ECDSA and EdDSA signatures are not worth writing ourselves. |
| `evalkit-trace` (the tracing SDK in `sdk/python`) | Nothing: standard library only, so adding it to a service cannot conflict with that service's pins. |
| dev: `pytest`, `hypothesis`, `testcontainers`, `ruff`, `mypy`, `pip-audit` | Tests, property tests, real PostgreSQL, S3 and the image itself in tests, lint and format, types, vulnerability audit. |
| TypeScript SDK, dev only: `typescript` 6.0.3, `@types/node` 22.20.8 | Compiling `sdk/typescript` and its declarations. The package itself has no runtime dependencies. |
| dev: `playwright` (with `greenlet`, `pyee`) | The console's pages in a real Chromium. axe-core 4.14.1 (MPL-2.0) is vendored in `tests/console/vendor`, not installed: it is one file that runs in the page. |

## Bigger runs

Several things would change for many teams and much larger datasets.

Long outputs in the results table would move to the blob store as cached
outputs already can, with only the digest left in the row.
