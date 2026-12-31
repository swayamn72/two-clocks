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
| Burst p95 time to first token | 8,212 ms | 4,484 ms | 3,162 ms | 2.60x |
| Burst makespan | 11,569 ms | 6,719 ms | 6,654 ms | 1.74x |
| Pressure p95 worst token gap | 401 ms | 190 ms | 165 ms | 2.43x |
| Pressure p95 time to first token | 12,096 ms | 7,114 ms | 7,063 ms | 1.71x |
| Pressure makespan | 13,475 ms | 8,231 ms | 8,549 ms | 1.58x |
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
2. Give each of the four oldest decoding streams one token. With fewer streams, more of the cycle is available for prompt work.
3. Spend the remaining budget on 128-token chunks. Prefer the oldest prompt, switching to the shortest remaining prompt when the queue is backed up. A decoder outside the protected group becomes eligible for the next spare slot after 48 launches. The longest-waiting eligible decoder goes first.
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

### Testing beyond the public workloads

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

## Submission check

Run `python -m experiments.preflight` in the Git checkout after committing the
measurements, regenerated README and timeline, and team-written `report.pdf`.
It checks required paths, the PDF header, raw evidence, source hashes and the
working tree. A successful check prints the full local SHA. Check report content,
page count and public visibility separately.
