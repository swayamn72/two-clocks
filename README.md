# Two Clocks

How much prompt work can one GPU do before a reader notices the next token is late?

Two Clocks serves Qwen2.5-1.5B in FP16 on a single Colab T4 for *Drafts on Two Clocks*.
It interleaves prompt chunks with decoding, shares exact prefixes within each replay,
and uses CUDA graphs between attention calls. The judge entry point is
[`make_engine`](submission.py).

[Open the T4 notebook](https://colab.research.google.com/github/swayamn72/two-clocks/blob/main/colab_t4.ipynb) ·
[Inspect the scheduler](twoclocks/scheduler.py) · [Run the live check](#live-check)

## Results

<!-- results:begin -->
Public practice traces on a Tesla T4, from [results/practice.json](results/practice.json).

> **Historical run.** These measurements predate the current engine or benchmark. Rerun on a Colab T4 before attributing them to this revision.

Times are medians of three trials. Memory is the highest peak, and exactness is the lowest request match rate. Speedup compares baseline with optimized.

| Metric | Baseline | Ablation | Optimized | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Burst p95 time to first token | 8,115 ms | 4,385 ms | 3,014 ms | 2.69x |
| Burst makespan | 11,320 ms | 6,593 ms | 6,400 ms | 1.77x |
| Pressure p95 worst token gap | 405 ms | 199 ms | 149 ms | 2.72x |
| Pressure p95 time to first token | 11,744 ms | 7,287 ms | 6,625 ms | 1.77x |
| Pressure makespan | 13,095 ms | 8,429 ms | 8,042 ms | 1.63x |
| Burst peak allocated memory | 3,071.0 MiB | 3,089.4 MiB | 3,089.7 MiB | |
| Burst exact requests | 100% | 100% | 100% | |
| Pressure peak allocated memory | 3,084.4 MiB | 3,174.2 MiB | 3,174.2 MiB | |
| Pressure exact requests | 100% | 100% | 100% | |

![Token arrival timeline, baseline against optimized](docs/timeline.svg)
<!-- results:end -->

## Reproduce the public experiment

Use one fresh hosted Colab T4. Open [colab_t4.ipynb](colab_t4.ipynb), set
`REVISION` to the commit under review, and run all cells. A blank revision checks out
the current main branch. The notebook verifies the environment and downloads only
the validated output from this run.

For a checkout of the judged commit, install the pinned environment once with
`python kit/benchmark/setup_t4.py`. From the repository root, reproduce
[`results/practice.json`](results/practice.json) with one command.

```bash
python -m practice.run
```

The runner regenerates the tokenized fixtures, checks the official model canary,
and compares every request to an independent single-request stock forward.
Each workload and variant gets a warmup followed by three fresh timed replays.
The runner checks the full result before replacing the previous file.
Use `--trials 1 --out results/local-test.json` for a diagnostic on another CUDA GPU.

- `python -m practice.validate` checks source hashes, model and environment, request budgets,
  baseline agreement, release times, commit times, peaks, and all reported medians.
  It works without a GPU. The offline check cannot independently verify hardware or regenerate model outputs.
- `python -m practice.validate path/to/practice.json --install` checks a Colab download
  against this checkout before replacing the local results. Use `--historical` only
  to inspect older data without matching source hashes.
- `python -m experiments.readme_results` rebuilds this table and timeline.

### Explore the raw timestamps

Run `python -m experiments.view_trace` and open `two-clocks.html` locally. The
offline viewer compares all three variants on one time scale. Choose a trial
and select a request to inspect both timestamps around its longest pause.
The initial selection identifies the request that sets the public p95 for that
trial. The viewer also accepts a path to a downloaded practice JSON file.

## Design

### One scheduling cycle

1. Admit up to eight requests. Keep FIFO when everyone fits. Under backlog a job can pass the oldest waiting request only if its estimated work is at most half as large. Once eight other admissions have passed since it arrived, a request at the front can no longer be skipped.
2. At a cycle boundary, check how recently the ready decoders ran. With one to three ready, the scheduler can start another prompt chunk while every decoder has waited fewer than `4 − ready_count` launches. Otherwise, start the round and give each of the four oldest decoding streams one token.
3. Spend the remaining budget on 128-token chunks. Prefer the oldest prompt, switching to the shortest remaining prompt when the queue is backed up. A decoder outside the protected group becomes eligible for the next spare slot after 32 launches. The longest-waiting eligible decoder goes first. This is an eligibility threshold, not a hard latency bound.
4. Commit each token when its device-to-host copy completes. The next decode can use the GPU token while the host catches up.

The scheduler sees only work that has arrived. It uses admission order, remaining work,
and launch counts. It never sees the steady-stream flag. Admission cost is 1.4 times
the number of prompt chunks, plus the output budget minus one. The last prompt
chunk already supplies the first token.

| Implementation | Responsibility |
| --- | --- |
| [Scheduler](twoclocks/scheduler.py) | Cycle budget, fairness and baseline scheduling order |
| [Engine](twoclocks/engine.py) | Per-replay queue, per-request KV buffers, prefix reuse and host commits |
| [Forward](twoclocks/forward.py) | Qwen2 tensor operations, causal masks, rotary embeddings and lowest-ID tie breaking |
| [CUDA graphs](twoclocks/graphs.py) | Graph replay for one-token and 128-token input shapes with eager attention on each request's KV |
| [Reference](practice/reference.py) | FIFO target-only baseline and an independent oracle for each request |
| [Replay](practice/replay.py) | Timed release, callback validation, pressure trigger and scoring |

**Exactness.** Requests run independently with the same chunk boundaries as the oracle.
At startup the engine compares sample logits and KV against Transformers, falls back
to the stock forward on disagreement, and checks graph replay against eager execution.
Short final chunks use their actual lengths. EOS consumes one token of the fixed output budget.

**Cache ownership.** Every engine starts with an empty prefix map. A hit requires all
ancestor chunks and token IDs to match. A prompt ending at a previously internal chunk
still needs its logits. That forward counts as an inner-chunk rerun, while
`reused_chunks` counts only work actually skipped.

**Controlled comparison.** The ablation uses the baseline scheduling order with the
same forward, cache, and commit path as the optimized engine. Compare those two columns
to isolate scheduling. On Burst the primary metric is p95 time to first token.
On Pressure it is p95 of the four steady streams' longest pauses. The timeline also
shows the delays experienced by later requests. Both traces are public practice cases.

## Live check

```bash
python -m experiments.live_check
```

The command runs four short requests, then four steady streams with two delayed prompts.
It checks all tokens, prints host commit timestamps and shows the launches surrounding
the largest observed pause. Compare that interval with `TwoClockPolicy._background`
and `TwoClocksEngine._commit`. A launch can precede its host commit.

## Additional checks

```bash
python -m pytest tests -q                    # tiny model on CPU and CUDA when available
python -m experiments.hidden_like --seed 769351 --traces 3  # synthetic GPU checks
python -m experiments.generalize --split holdout           # CPU scheduling study
python -m experiments.graph_check            # graph build time, bitwise check, speedup
python -m experiments.check_gpu              # official canary and forward costs
python -m experiments.batching_numerics      # sensitivity to batching
python -m experiments.final_chunk_logits     # sensitivity to logit projection shape
python -m experiments.simulate               # fixed-cost scheduling simulation
```

Install pytest separately to run the tests. The adapter itself needs only the supplied
T4 environment. Simulated timings and single-trial checks are diagnostics.

### Comparing scheduler revisions

[The fairness experiment](experiments/fairness.py) compares this policy with
the scheduler at [2f40445](https://github.com/swayamn72/two-clocks/tree/2f40445333f381d9ac712651467dca3252f40916).
The control retains the 48-launch threshold and starts rounds immediately.
Both variants use the same model, forward, cache, queue and commit path.

Run `python -m experiments.fairness` for the
[paired simulation](results/fairness-simulation.json). Six groups of 100 fresh
traces each use three cost models. Relative to the previous scheduler, the
mean ratio of the longest pause across **all** requests fell by 27% on crowded
Burst and 30% on crowded Pressure. Mean p95 first-token ratios rose by 1.2%
and 2.0% respectively. On light workloads they fell by 2.7% and 3.6%.
39 of the 1,800 comparisons had more than a 10% increase in first-token time.
These checks omit GPU execution, cache hits and token correctness.

For a T4 comparison, run
`python -m experiments.fairness --gpu --out results/local-fairness.json`.
The runner rotates variant order and measures each variant three times per
case. Check the saved timings, releases, regenerated input hashes and token
agreement with `python -m experiments.fairness --verify results/local-fairness.json`.

### Earlier experiments on admission order

The following studies used [revision 2f40445](https://github.com/swayamn72/two-clocks/tree/2f40445333f381d9ac712651467dca3252f40916).
Use that checkout for the commands below. They predate the revised scheduler.

The [synthetic generator](experiments/workloads.py) builds opaque IDs, token sequences
and release schedules without reading the public prompts. Development used random
and simultaneous queues. After selecting the admission rule, the
[held-out simulation](results/generalization.json) paired it with FIFO admission
under the same scheduler. Six different arrival and length profiles cover 1,200
traces, each replayed under three cost assumptions.

Mean per-case ratios of p95 first-token time fell by 6.0% on Burst and 5.0% on
Pressure relative to FIFO. The mean steady-stream gap ratio rose by 0.07%.
In 95 of 3,600 comparisons first-token latency got over 10% worse. Sparse queues
were unchanged. The simulation leaves out cache hits, numerical correctness and
driver overhead. Its assumptions and per-profile regressions are in the JSON.
Use fresh seeds and new workload profiles for further tuning. These cases are now
known, and the private suite is unavailable.

The same frozen policy was checked on two more seeds. All runs used 100 traces
per profile and family. Each case compares p95 first-token latency with the same
engine using FIFO admission. Negative numbers mean shorter waits.

| Simulation seed | Mean change, Burst | Mean change, Pressure | Cases more than 10% slower |
| --- | ---: | ---: | ---: |
| 871201 | −5.97% | −5.01% | 95 / 3,600 |
| 88723405 | −5.16% | −5.49% | 85 / 3,600 |
| 60267314 | −5.01% | −5.07% | 126 / 3,600 |

Reproduce any row with `python -m experiments.generalize --split holdout --seed SEED`.
The three cost models share each trace, so these are 3,600 distinct traces across
all three seeds. None of the simulated cases introduced a new latency guard failure.

**Independent T4 check.** On [six synthetic traces](results/synthetic-t4.json)
from seed 769351, all three variants matched the oracle on all 59 requests
(1,932 tokens per variant). The optimized engine beat the stock baseline on the
primary metric for each trace. Each variant ran once per trace, so these timings
are diagnostic. Only two traces changed admission order relative to the FIFO
control, which keeps the rest of the optimized engine identical.

| Trace | Metric | FIFO admission | Short-job preference | Change |
| --- | --- | ---: | ---: | ---: |
| Burst, trickle | p95 time to first token | 3,180 ms | 2,664 ms | −16.2% |
| Pressure, waves | p95 time to first token | 2,231 ms | 2,875 ms | +28.9% |
| Pressure, waves | p95 worst steady-stream gap | 164 ms | 159 ms | −3.0% |

Neither public workload triggered an admission bypass in any trial. The public
speedups measure the full engine and cannot establish a benefit from this rule.

**Where the policy breaks down.** The [sensitivity study](results/sensitivity.json)
varies both the number of steady streams and the number protected per cycle.
With four protected slots, the simulated steady-stream gap beat the reference in
all 100 four-stream cases. With five steady streams it was worse in 98 of 100
cases. Only the four-stream case matches the challenge's Pressure definition.
This is a limit for deployments that need smooth streaming for more clients.
To repeat the stress test, run `python -m experiments.sensitivity`.

## Submission check

Run `python -m experiments.preflight` in the Git checkout after committing the
measurements, regenerated README and timeline, and team-written `report.pdf`.
It checks required paths, the PDF header, raw evidence, source hashes and the
working tree. A successful check prints the full local SHA. Check report content,
page count and public visibility separately.
