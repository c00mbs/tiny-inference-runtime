"""Continuous-batching style scheduler with latency accounting.

Requests wait in a FIFO queue; up to max_batch run concurrently, each
advancing one token per tick with its own KV cache. When a request
finishes, the next queued request is admitted on the following tick
(the continuous-batching admission pattern, at toy scale). Latency is
reported both in ticks (deterministic) and wall-clock seconds
(measured). Single-threaded pure Python: 'batching' here schedules
work and accounts for it; it does not parallelise arithmetic.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from .model import KVCache
from .sampling import greedy


@dataclass
class Request:
    request_id: str
    prompt_ids: list
    max_new_tokens: int
    arrival_tick: int = 0


@dataclass
class RequestResult:
    request_id: str
    generated_ids: list
    arrival_tick: int
    admitted_tick: int
    finished_tick: int
    wall_seconds: float

    @property
    def wait_ticks(self):
        return self.admitted_tick - self.arrival_tick

    @property
    def total_ticks(self):
        return self.finished_tick - self.arrival_tick


@dataclass
class _Active:
    request: Request
    cache: KVCache
    logits: list
    generated: list = field(default_factory=list)
    admitted_tick: int = 0
    started_at: float = 0.0


class BatchScheduler:
    def __init__(self, model, max_batch=4, sampler=None):
        if max_batch < 1:
            raise ValueError("max_batch must be >= 1")
        self.model = model
        self.max_batch = max_batch
        self.sampler = sampler or greedy
        self._queue = []

    def submit(self, request: Request):
        if not request.prompt_ids:
            raise ValueError("empty prompt")
        if request.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        self._queue.append(request)

    def run(self):
        """Drain the queue. Returns (results, summary dict)."""
        queue = sorted(self._queue, key=lambda r: r.arrival_tick)
        self._queue = []
        active, results = [], []
        tick = 0
        run_start = time.perf_counter()
        while queue or active:
            # admit while slots are free and requests have arrived
            while queue and len(active) < self.max_batch \
                    and queue[0].arrival_tick <= tick:
                req = queue.pop(0)
                cache = KVCache()
                logits = None
                for tid in req.prompt_ids:
                    logits = self.model.forward_step(tid, cache)
                active.append(_Active(req, cache, logits,
                                      admitted_tick=tick,
                                      started_at=time.perf_counter()))
            if not active:
                tick = queue[0].arrival_tick  # idle jump to next arrival
                continue
            tick += 1
            still_active = []
            for slot in active:
                nxt = self.sampler(slot.logits)
                slot.generated.append(nxt)
                if len(slot.generated) >= slot.request.max_new_tokens:
                    results.append(RequestResult(
                        request_id=slot.request.request_id,
                        generated_ids=list(slot.generated),
                        arrival_tick=slot.request.arrival_tick,
                        admitted_tick=slot.admitted_tick,
                        finished_tick=tick,
                        wall_seconds=time.perf_counter() - slot.started_at))
                else:
                    slot.logits = self.model.forward_step(nxt, slot.cache)
                    still_active.append(slot)
            active = still_active
        wall = time.perf_counter() - run_start
        total_tokens = sum(len(r.generated_ids) for r in results)
        summary = {
            "requests": len(results),
            "total_generated_tokens": total_tokens,
            "total_ticks": tick,
            "wall_seconds": wall,
            "tokens_per_second": total_tokens / wall if wall else 0.0,
            "mean_wait_ticks": (sum(r.wait_ticks for r in results) / len(results)
                                if results else 0.0),
            "mean_total_ticks": (sum(r.total_ticks for r in results) / len(results)
                                 if results else 0.0),
        }
        return results, summary
