# Five-minute demo rehearsal

Have one teammate keep time. Rotate presenters until each person can do the walkthrough without notes.

## Before the timer

- [ ] Check out the commit you plan to demonstrate. Run `python -m practice.validate` and `python -m experiments.view_trace` locally. Open `two-clocks.html`.
- [ ] Set the notebook's `REVISION` to that SHA. Use the hosted T4, complete setup and ensure the model is already downloaded. Keep the **Live check** cell in view.
- [ ] Open [the scheduler](../twoclocks/scheduler.py) at `TwoClockPolicy._background` and [the engine](../twoclocks/engine.py) at `_commit`. Close unrelated tabs before sharing.

## Practice with a teammate

| Clock | Presenter | Reviewer |
| --- | --- | --- |
| 0:00–1:30 | Start the **Live check** cell. Show both output comparisons and the host commit records. | Did both workloads finish and match? Can you see timestamps? |
| 1:30–2:30 | Pick one printed token pair. Subtract its timestamps and locate the launches between them. | Which clock measures the gap? Why could host commits lag GPU launches? |
| 2:30–3:30 | Trace a scheduling decision in the code. Point to an observed timestamp or counter that helps explain its effect. | Which requests were actually available at that decision? |
| 3:30–4:30 | Switch to saved practice data. Compare one request under ablation and optimized. | What changed in the comparison? Did a later arrival have to wait longer? |
| 4:30–5:00 | Explain one observed limit and how you would test it on new input. | Which claim would require more evidence? |

When the judges supply a mini-trace, use their run for the fresh check. Label the viewer as saved practice data. Keep the run output visible if an exactness check fails.

### Solo practice

```bash
python -m experiments.rehearse --trial 2
```

Answer each prompt aloud before pressing Enter. The drill reads the selected trial and calculates its checkpoints from the raw timestamps. Try another trial next time. Add `--live` on a ready T4 to include the mini-traces in the timer. Use `--show` to print the checkpoints without starting a timer.

### Questions to rotate

- How does a request get a turn after the active set fills? Where can an older job stop being skipped?
- Can an identical internal prefix always supply the first output token? Show the code path.
- Which objects are new for each replay? What may persist between trials?
- Where are ties resolved? What happens if the model emits EOS early?
- Which call removes the steady label? What makes a pressure request eligible for release?
- Which metric excludes late requests? Where can slow first tokens still invalidate a run?
- Which of the three variants isolates scheduling? How does the previous-policy comparison differ?

## Before submitting

- [ ] The team has written and typed its own 3–5 page `report.pdf`, including its own hypothesis, design, measurements, analysis, limits, contributions, reuse and AI coding disclosure.
- [ ] Check all three variants on both workloads against [the saved results](../results/practice.json). Include the raw JSON link and peak allocated GPU memory in MiB.
- [ ] Check the final commit with `python -m experiments.preflight`. Confirm the required files are visible from a signed-out browser. Use the final public commit's full SHA for the event.
