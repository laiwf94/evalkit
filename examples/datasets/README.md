# Datasets demo

A dataset made from documents rather than imported: ten help-centre documents
for an online shop become 50 reviewed test cases, three annotators grade a
support assistant's answers to them, and the grades decide how far the
automatic grader can be trusted before it gates a change. The files are the
inputs of `./examples/datasets/demo.sh` and of `tests/test_datasets_demo.py`.

| File | What it holds |
|---|---|
| `docs/*.md` | the seed documents: ten help-centre pages of "## question" and answer, two per topic (account, billing, orders, returns, shipping) |
| `docs-stale/*.md` | the two shipping pages as they were before prices and delivery times changed, which the build under review was indexed from |
| `generate.toml` | the generation: up to six cases per document, tagged `synthetic` and with their topic |
| `support.toml`, `support-next.toml` | the assistant in production (`assistant-1`) and the build under review (`assistant-2`), graded by the same judge |
| `queue.toml` | the annotation queue: each answer of a run graded 1 to 5 by three annotators |
| `judge.toml` | the grader of both runs, for `evalkit calibrate` |
| `gate.toml` | gate rules: compare inside each topic tag, and fail if shipping regresses |
| `clusters.toml` | the embedding model and namer for `evalkit report clusters` |
| `server.py` | the fakes: the case writer, both assistants, the grader, the cluster namer and the embedding model (standard library only) |
| `annotators.py` | three simulated annotators and an adjudicator, labelling through the HTTP API (standard library only) |
| `providers.toml`, `prices.toml` | operator config for the fakes on port 8767 |
| `demo.sh` | the demo, start to finish |

## What happens

1. `evalkit generate` asks the writer for six cases per document. It writes
   one per entry: 52 drafts. "How do I contact support?" and "When will my
   refund arrive?" are on two pages each, so the second copy of each is marked
   a near-duplicate, and `evalkit drafts approve --all` makes the other 50 the
   first version of `help-centre`, ten per topic.
2. The production build answers each question with the first sentence of the
   matching entry. Where the entry has a second sentence that matters ("The
   link expires after 60 minutes."), the answer is cut short: 35 answers are
   complete and 15 are cut short, which the grader scores 3 (6 answers) or 2
   (9, among them every answer that loses a number).
3. `annotators.py` creates the queue over those answers through the API, and
   ana, ben and cleo claim and grade items at the same time until none is left.
   Each grades the way a careful reader would (1 for a wrong number or no
   answer, 5 for a complete answer, 2 when a missing sentence holds a number, 3
   when at most half the answer is missing), and each has a habit: ana grades
   as above, ben gives one point more on 30% of the answers whose careful grade
   is 2 to 4, and cleo one point less on 15% of those whose careful grade is 3
   to 5. Every disputed item is settled by dee with the careful grade. Their ordinal alpha is 0.935.
4. `evalkit calibrate` measures the grader against the final labels: it
   agrees on 48 of 50 answers (quadratic-weighted kappa 0.986). The two it
   gets wrong are cut-short answers it grades 2 where people give 3.
5. The build under review answers with the whole entry, so every cut-short
   answer is fixed. But its index was built from `docs-stale/`: nine of the ten
   shipping answers give old prices or delivery times, or nothing for parcel
   lockers. Over all 50 cases the two builds are level (80.5% against 82.0%), so
   a whole-dataset gate passes; `gate.toml` compares each topic and fails on
   shipping (100% to 10%, p 0.023 after Holm's correction over six slices).
6. `evalkit report clusters` finds two kinds of failure: "wrong delivery
   figures", nine cases, all new in the build under review, and "cut-short
   answers", nine cases of the production build, all resolved.

Run it with `./examples/datasets/demo.sh`; it needs no key and leaves nothing
behind.
