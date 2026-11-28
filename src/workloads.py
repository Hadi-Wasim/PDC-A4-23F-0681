"""Option 3 - Monte-Carlo estimation of pi: serial and parallel kernels.

Throw n random points into the unit square [0, 1) x [0, 1). The fraction
that lands inside the quarter circle x^2 + y^2 <= 1 tends to pi/4, so

    pi ~= 4 * hits / n

Serial kernel (T_S)
    The fastest single-threaded version found (see README): NumPy's SFC64
    bit generator, float32 samples, and in-place vector operations on
    cache-sized blocks of CHUNK points, so no large temporary arrays are
    created and the working set stays in the L2 cache.

Parallel kernel (T_P)
    The n samples are split into p near-equal shares. Each worker process of
    a multiprocessing.Pool runs the *same* serial kernel on its share with an
    independent random stream (SeedSequence.spawn), and the p hit counts are
    summed by the parent (a reduction).
"""
from __future__ import annotations

from multiprocessing.pool import Pool

import numpy as np

CHUNK = 1 << 15          # points per vectorised block (128 KiB per float32 array)
DTYPE = np.float32       # float32 halves memory traffic; bias << statistical error


def count_hits(n: int, seed: int | np.random.SeedSequence) -> int:
    """Return how many of n uniform random points satisfy x^2 + y^2 <= 1."""
    if n <= 0:
        return 0
    rng = np.random.Generator(np.random.SFC64(seed))
    m = min(CHUNK, n)
    x = np.empty(m, dtype=DTYPE)
    y = np.empty(m, dtype=DTYPE)
    inside = np.empty(m, dtype=bool)
    hits = 0
    remaining = n
    while remaining > 0:
        k = min(m, remaining)
        xs, ys, ins = x[:k], y[:k], inside[:k]
        rng.random(out=xs, dtype=DTYPE)
        rng.random(out=ys, dtype=DTYPE)
        np.multiply(xs, xs, out=xs)          # x^2
        np.multiply(ys, ys, out=ys)          # y^2
        np.add(xs, ys, out=xs)               # x^2 + y^2
        np.less_equal(xs, 1.0, out=ins)      # inside the quarter circle?
        hits += int(np.count_nonzero(ins))
        remaining -= k
    return hits


def pi_serial(n: int, seed: int = 0) -> float:
    """Serial Monte-Carlo estimate of pi from n samples (single process)."""
    return 4.0 * count_hits(n, np.random.SeedSequence(seed)) / n


def split_work(n: int, p: int) -> list[int]:
    """Split n samples into p shares whose sizes differ by at most one."""
    base, extra = divmod(n, p)
    return [base + (1 if i < extra else 0) for i in range(p)]


def _worker(task: tuple[int, np.random.SeedSequence]) -> int:
    """Pool task: run the serial kernel on one share of the samples."""
    n_local, seed_seq = task
    return count_hits(n_local, seed_seq)


def pi_parallel(n: int, p: int, pool: Pool, seed: int = 0) -> float:
    """Parallel Monte-Carlo estimate of pi using p worker processes.

    Partition -> scatter one task per worker -> local counting -> sum (reduce).
    """
    streams = np.random.SeedSequence(seed).spawn(p)   # independent RNG streams
    tasks = list(zip(split_work(n, p), streams))
    hits = sum(pool.map(_worker, tasks, chunksize=1))
    return 4.0 * hits / n


def _ping(delay: float) -> int:
    """Warm-up task: keeps a worker busy briefly and reports its PID."""
    import os
    import time

    time.sleep(delay)
    count_hits(10_000, 0)
    return os.getpid()


def warm_up(pool: Pool, p: int, max_rounds: int = 20) -> None:
    """Block until all p workers of the pool are started and have run the kernel once.

    Mirrors MPI_Init: process start-up is a one-time cost paid before timing.
    """
    seen: set[int] = set()
    for _ in range(max_rounds):
        seen.update(pool.map(_ping, [0.05] * p, chunksize=1))
        if len(seen) >= p:
            return
