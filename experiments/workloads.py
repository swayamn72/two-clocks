"""Synthetic request generators. No public IDs, prompt text or trace files."""
import random

# Profiles change both release structure and length distributions. Keep the
# second set for evaluation after choosing a policy on the development set.
DEVELOPMENT = ("uniform", "simultaneous")
HOLDOUT = ("waves", "boundaries", "trickle", "bimodal", "sparse", "reversed")


def shape(seed, profile, pressure):
    rng = random.Random(seed)
    low = 5 if pressure else 1
    n = rng.randint(low, 8 if profile == "sparse" else 24)
    times = [rng.randint(0, 5000) for _ in range(n)]
    lengths = [rng.randint(1, 768) for _ in range(n)]
    budgets = [rng.randint(1, 64) for _ in range(n)]
    if profile == "simultaneous":
        times = [0] * n
    elif profile == "waves":
        releases = [0] + [rng.randint(1, 5000) for _ in range(rng.randint(1, 6))]
        times = rng.choices(releases, k=n)
    elif profile == "boundaries":
        times = [rng.randrange(600) for _ in range(n)]
        lengths = [max(1, min(768, 128 * rng.randrange(7) + rng.choice([-1, 0, 1])))
                   for _ in range(n)]
        budgets = [rng.choice([1, 2, 63, 64]) for _ in range(n)]
    elif profile == "trickle":
        times = sorted(times)
        times[-1] = 5000
    elif profile == "bimodal":
        times = [rng.randrange(1500) for _ in range(n)]
        lengths = [rng.choice([rng.randint(1, 80), rng.randint(600, 768)]) for _ in range(n)]
        budgets = [rng.randint(1, 6) if p > 500 else rng.randint(40, 64) for p in lengths]
    elif profile == "reversed":
        times = [0] * n
        budgets.sort(reverse=True)
        lengths.sort()
    elif profile not in ("uniform", "sparse"):
        raise ValueError(profile)
    if pressure:
        times[:5] = [0] * 5
        budgets[:4] = [rng.randint(12, 64) for _ in range(4)]
    rows = [dict(p=lengths[i], out=budgets[i], at=times[i], steady=pressure and i < 4)
            for i in range(n)]
    # Keep long jobs first in the reversed case. Otherwise, even the four
    # steady records need not occur at the start of the input file.
    if profile != "reversed":
        rng.shuffle(rows)
    return rows


def requests(rows, seed, vocab=151_643, reuse=True):
    """Create opaque IDs, unrelated prompts, full repeats and near matches."""
    rng = random.Random(seed)
    shared = [rng.randrange(vocab) for _ in range(768)]
    result = []
    for i, r in enumerate(rows):
        n = r["p"]
        if reuse and i % 4 != 0:
            prompt = shared[:n]
            if i % 4 == 3:
                j = rng.randrange(n)
                prompt[j] = (prompt[j] + 1) % vocab
        else:
            prompt = [rng.randrange(vocab) for _ in range(n)]
        result.append(dict(request_id=f"{rng.getrandbits(64):016x}-{i:x}",
                           arrival_ms=r["at"], prompt_ids=prompt,
                           output_tokens=r["out"], steady=r["steady"]))
    return result
