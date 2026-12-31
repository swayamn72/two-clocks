"""Scheduling policies. Pure Python: no torch, so tests and the simulator
drive exactly the code that the engine runs.

A policy sees streams with these fields:
  prefill_left   prompt chunks still to run (0 once decoding)
  tokens_left    output tokens still to launch
  last_launch    number of the forward that launched the stream's latest token
  admitted       admission sequence number
and returns the stream that gets the next forward.
"""


class AdmissionQueue:
    """Bounded shortest-job preference, using only work already released.

    Keep FIFO when everyone fits. With a backlog, only bypass the oldest
    request for a job at most half its estimated size. After one capacity's
    worth of admissions since enqueue, an item at the head cannot be bypassed.
    """

    def __init__(self, capacity, prefer_short=True):
        self.capacity = capacity
        self.prefer_short = prefer_short
        self.pending = []
        self.admitted = self.bypasses = 0

    def __len__(self):
        return len(self.pending)

    def push(self, request, chunks, tokens):
        # The final prefill produces token one. No decode is needed for it.
        cost = chunks * TwoClockPolicy.CHUNK_COST + tokens - 1
        self.pending.append((cost, self.admitted, request))

    def pop(self, free_slots):
        head_cost, since, _ = self.pending[0]
        index = 0
        if (self.prefer_short and len(self.pending) > free_slots
                and self.admitted - since < self.capacity):
            best = min(range(len(self.pending)), key=lambda i: self.pending[i][0])
            if 2 * self.pending[best][0] <= head_cost:
                index = best
                self.bypasses += 1
        self.admitted += 1
        return self.pending.pop(index)[2]


class TwoClockPolicy:
    """Alternate between two clocks.

    Inter-token clock: the `protected` oldest decoding streams each get one
    token per cycle, so the pause between their tokens is bounded by one cycle.
    First-token clock: the rest of the cycle is background forwards. They go to
    prefill first: the oldest prompt, or the shortest remaining one while
    requests are queued. An overdue decoder can take a background slot.

    A cycle has a cost budget, in units of one decode. The fewer streams are
    decoding, the more prefill fits in it. The budget is larger when at least
    `crowd` streams are active: then more newcomers gain from each chunk.

    When requests are queued behind a full active set, a slot is worth more
    than a new token, so spare decode goes to the stream closest to finishing.

    At a cycle boundary a newly started decoder may have used only a fraction
    of its wait budget. Fill the slack with prompt chunks while every decoder
    is still fresh. Never extend a round already in progress.

    A decoding stream outside the protected set that got no token for `patience`
    forwards takes the next spare slot, ahead of prefill. It replaces a background
    forward, so the pause of the protected streams does not grow.
    """

    CHUNK_COST = 1.4            # one prefill chunk in decodes, measured on a T4

    def __init__(self, protected=4, quiet=5.5, busy=6.9, crowd=7, shortest_first=True,
                 patience=32, prefer_short=True, carry=True):
        self.carry = carry
        self.carried_chunks = self.overdue_decodes = 0
        self.prefer_short = prefer_short
        self.shortest_first = shortest_first
        self.protected, self.quiet, self.busy, self.crowd = protected, quiet, busy, crowd
        self.patience = patience
        self.now = 0            # forwards chosen so far, the clock of last_launch
        self.cycle = []
        self.spare = 0

    def choose(self, streams, queued):
        s = self._next(streams, queued)
        self.now += s is not None
        return s

    def _next(self, streams, queued):
        if self.carry and not self.cycle and not self.spare:
            # Bound extra prompt work by the age of the oldest waiting token.
            # One slot per decoder leaves room for at most three chunks.
            ready = [s for s in streams if not s.prefill_left and s.tokens_left > 0]
            if 0 < len(ready) < self.protected:
                room = self.protected - len(ready)
                if all(self.now - s.last_launch < room for s in ready):
                    prompt = min((s for s in streams if s.prefill_left),
                                 key=lambda s: s.admitted, default=None)
                    if prompt is not None:
                        self.carried_chunks += 1
                        return prompt
        while True:
            while self.cycle:
                s = self.cycle.pop(0)
                if s in streams and s.tokens_left > 0:
                    return s
            if self.spare > 0:
                self.spare -= 1
                s = self._background(streams, queued)
                if s is not None:
                    return s
                self.spare = 0
            decoding = [s for s in streams if s.prefill_left == 0 and s.tokens_left > 0]
            if not decoding and not any(s.prefill_left for s in streams):
                return None
            decoding.sort(key=lambda s: s.admitted)
            self.guarded = decoding[:self.protected]
            self.cycle = list(self.guarded)
            budget = self.busy if len(streams) >= self.crowd else self.quiet
            self.spare = max(1, int((budget - len(self.guarded)) / self.CHUNK_COST + 1e-6))

    def _background(self, streams, queued):
        overdue = [s for s in streams if s.prefill_left == 0 and s.tokens_left > 0
                   and s not in self.guarded and self.now - s.last_launch >= self.patience]
        if overdue:
            self.overdue_decodes += 1
            return min(overdue, key=lambda s: (s.last_launch, s.admitted))
        prefill = [s for s in streams if s.prefill_left]
        if prefill:
            if queued and self.shortest_first:      # a short prompt frees its slot sooner
                return min(prefill, key=lambda s: (s.prefill_left, s.admitted))
            return min(prefill, key=lambda s: s.admitted)
        rest = [s for s in streams if s.tokens_left > 0 and s not in self.guarded]
        if not rest:
            return None
        if queued:
            return min(rest, key=lambda s: (s.tokens_left, s.admitted))
        return min(rest, key=lambda s: (s.last_launch, s.admitted))


class ReferencePolicy:
    """The baseline order: every decoder once, then one chunk of the oldest prefill."""

    prefer_short = False

    def __init__(self):
        self.cycle = []

    def choose(self, streams, queued):
        while True:
            while self.cycle:
                s = self.cycle.pop(0)
                if s in streams and (s.prefill_left or s.tokens_left > 0):
                    return s
            decoding = [s for s in streams if s.prefill_left == 0 and s.tokens_left > 0]
            prefill = [s for s in streams if s.prefill_left]
            if not decoding and not prefill:
                return None
            by_age = lambda s: s.admitted
            self.cycle = sorted(decoding, key=by_age) + sorted(prefill, key=by_age)[:1]
