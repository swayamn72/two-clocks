# Two Clocks

A single-GPU inference engine for the *Drafts on Two Clocks* challenge
(Qwen2.5-1.5B, FP16, Colab T4).

## Run

On a Colab T4, open `colab_t4.ipynb` and run all cells. Or, from the repository root:

```bash
python kit/benchmark/setup_t4.py
python kit/benchmark/prepare_inputs.py --out public-inputs.json
python -m practice.run        # writes results/practice.json
```

## Design

| Part | File | What it does |
| --- | --- | --- |
| Scheduler | `twoclocks/scheduler.py` | The four oldest decoding streams get one token per cycle. The rest of the cycle, up to a cost budget, goes to prefill: oldest prompt first, or shortest remaining first while requests are queued. |
| Forward | `twoclocks/forward.py` | The stock Qwen2 operations on the stock shapes, with a preallocated KV buffer and less Python overhead. |
| CUDA graphs | `twoclocks/graphs.py` | Records the forward between attention calls once, before timing, and replays each piece with one call. Attention runs eagerly on the stream's own KV. |
| Prefix cache | `twoclocks/engine.py` | Copies KV for repeated 128-token chunks seen earlier in the same replay. |
| Launch and commit | `twoclocks/engine.py` | The next forward reads the last token on the GPU. The host commits each token when its copy arrives. |

**Exactness.** The oracle runs one request per forward with 128-token chunks. This
engine keeps those shapes and never batches requests. At first use it compares its
logits and KV bit for bit with the stock forward, and uses the stock forward if they differ.
Graph replay is checked against the eager forward the same way. Building the graphs happens
in the first `make_engine` call of a process, outside the timed replay.

**Ablation.** `make_engine(context, "ablation")` changes only the scheduling policy,
to the baseline order. The forward, prefix cache and commit path stay the same.

## Checks

```bash
python -m pytest tests -q                    # CPU, tiny random model
python -m experiments.graph_check            # graph build time, bitwise check, speedup
python -m experiments.check_gpu              # official canary, bitwise check, forward costs
python -m experiments.batching_numerics      # does batching change FP16 tokens?
python -m experiments.final_chunk_logits     # does the final-chunk projection matter?
python -m experiments.simulate               # ranks policies on random traces
```
