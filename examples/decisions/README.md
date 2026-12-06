# Decision statistics example

A dataset of three-digit sums and fake models of known skill, for planning a
comparison, stopping a broken build early and ranking several runs. The files
are the inputs of `./examples/decisions/demo.sh` and of
`tests/test_decisions_demo.py`.

| File | What it holds |
|---|---|
| `pilot.jsonl` | 60 pilot cases (`p001` to `p060`): "What is A + B?" and the sum |
| `sums.jsonl` | 600 cases (`s001` to `s600`); the demo uses the first N the plan asks for |
| `production.toml`, `review.toml` | the build in production (`assistant-1`, skill 86%) and the build under review (`assistant-2`, 81%) |
| `broken.toml` | a broken build (`assistant-3`, 45%), run with `evalkit gate-run` |
| `candidates.toml` | six candidates as one matrix, child runs labelled `candidates[NAME]` |
| `judge.toml` | the tournament's pairwise judge |
| `server.py` | every model above, standard library only; `--write-cases` regenerates the case files |
| `providers.toml`, `prices.toml` | operator config for the fakes on port 8768 |
| `demo.sh` | the demo: pilot, plan, planned gate, gate-run and tournament |

## The fake models

A model is right on a question when the question's difficulty, a uniform draw
from its text that every model shares, is below the model's skill. On 10% of
questions, a different 10% for each model, the model draws its own
difficulty, so two runs agree on most questions but not all. A wrong answer is
off by 1, 10 or 100.

The tournament's candidates write out some of the column additions before the
sum, the better ones more often. The judge prefers the response with the right
sum, then the one that shows more working, and otherwise calls a tie. The true
order is cedar, alder, maple, rowan, birch, hazel (skills 92% down to 62% in
steps of 6).

## Running it by hand

```console
$ uv run python examples/decisions/server.py --latency-ms 100 &
$ export EVALKIT_PROVIDERS_FILE=examples/decisions/providers.toml
$ export EVALKIT_PRICES_FILE=examples/decisions/prices.toml
$ evalkit dataset import sums examples/decisions/pilot.jsonl
$ evalkit run examples/decisions/production.toml --label pilot-production
$ evalkit run examples/decisions/review.toml --label pilot-review
$ evalkit plan label:pilot-production label:pilot-review --effect 0.05
```
