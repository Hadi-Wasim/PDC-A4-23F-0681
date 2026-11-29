"""Parallel Performance Analyzer - runs the whole pipeline end-to-end.

    python src/main.py

1. Benchmark   serial (T_S) and parallel (T_P) Monte-Carlo pi for every
               n in {10^6, 10^7, 10^8} and p in {1, 2, 4, 8}, 5 runs each
               -> results/raw_timings.csv  (workload, n, p, run, time_sec)
2. Metrics     speedup, efficiency, cost, overhead, serial fraction
               -> results/metrics.csv + table in the terminal   (metrics.py)
3. Plots       execution time, speedup, efficiency, overhead, dashboard
               -> figures/*.png                                  (plot.py)

Useful options:  --skip-bench (reuse raw_timings.csv), --runs, --sizes, --procs
"""
from __future__ import annotations

import argparse
import csv
import math
import platform
import random
import statistics
import sys
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

from workloads import pi_parallel, pi_serial, warm_up

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SIZES = [10**6, 10**7, 10**8]
DEFAULT_PROCS = [1, 2, 4, 8]
DEFAULT_RUNS = 5
CSV_FIELDS = ["workload", "n", "p", "run", "time_sec"]


def timed(fn, *args) -> tuple[float, float]:
    """Return (elapsed wall-clock seconds, result) of fn(*args)."""
    start = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - start, result


def run_benchmarks(sizes: list[int], procs: list[int], runs: int, seed: int) -> list[dict]:
    """Time the serial and parallel kernels for every (n, p); return raw rows.

    Experimental design
    * One persistent Pool per p is started and warmed up BEFORE any timing.
      Process start-up is a one-time cost (like MPI_Init) and is not timed;
      the timed region is partition + dispatch + compute + reduction.
    * Repetitions are interleaved in rounds (every configuration once per
      round), and the order inside each round is shuffled with a seeded RNG.
      Slow drifts (turbo budget, thermal throttling, background tasks) and
      order effects (e.g. a serial run always following an 8-worker run that
      lowered the clock) then spread evenly over all configurations instead
      of biasing one of them.
    * The median of the `runs` repetitions is used downstream.
    """
    rows: list[dict] = []
    estimates: dict[tuple[str, int, int], float] = {}
    configs = [("pi_serial", n, 1) for n in sizes] + \
              [("pi_parallel", n, p) for n in sizes for p in procs]
    order_rng = random.Random(seed)

    print(f"[1/3] Benchmarking Monte-Carlo pi  (sizes={sizes}, p={procs}, runs={runs})")
    print(f"  starting and warming up worker pools for p = {procs} ...")
    pools = {p: Pool(processes=p) for p in procs}
    try:
        pi_serial(100_000, seed)                       # warm-up: first-call costs
        for p, pool in pools.items():
            warm_up(pool, p)                           # all p workers alive and warm
            pi_parallel(100_000, p, pool, seed)        # warm-up the dispatch path

        for run in range(1, runs + 1):
            t_round = time.perf_counter()
            order = configs[:]
            order_rng.shuffle(order)                   # randomised run order per round
            for workload, n, p in order:
                if workload == "pi_serial":
                    elapsed, est = timed(pi_serial, n, seed + run)
                else:
                    elapsed, est = timed(pi_parallel, n, p, pools[p], seed + run)
                rows.append({"workload": workload, "n": n, "p": p, "run": run,
                             "time_sec": elapsed})
                estimates[(workload, n, p)] = est
            print(f"  round {run}/{runs} done ({time.perf_counter() - t_round:.1f} s)")
    finally:
        for pool in pools.values():
            pool.terminate()
            pool.join()

    print(f"  {'workload':<12} {'n':>12} {'p':>3} {'median (s)':>11} {'pi estimate':>12} {'|error|':>9}")
    for (workload, n, p), est in sorted(estimates.items(), key=lambda kv: (kv[0][1], kv[0][0] != "pi_serial", kv[0][2])):
        med = statistics.median(r["time_sec"] for r in rows
                                if (r["workload"], r["n"], r["p"]) == (workload, n, p))
        print(f"  {workload:<12} {n:>12,} {p:>3} {med:>11.4f} {est:>12.6f} {abs(est - math.pi):>9.1e}")
    return rows


def display_path(path: Path) -> str:
    """Path relative to the repository root when possible (for tidy output)."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def write_raw_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in sorted(rows, key=lambda r: (r["workload"] != "pi_serial", r["n"], r["p"], r["run"])):
            writer.writerow({**r, "time_sec": f"{r['time_sec']:.6f}"})
    print(f"  -> wrote {len(rows)} measurements to {display_path(path)}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Serial vs. parallel Monte-Carlo pi analyzer")
    ap.add_argument("--sizes", type=float, nargs="+", default=DEFAULT_SIZES,
                    help="problem sizes n (default: 1e6 1e7 1e8)")
    ap.add_argument("--procs", type=int, nargs="+", default=DEFAULT_PROCS,
                    help="worker counts p (default: 1 2 4 8)")
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="repetitions per config (default: 5)")
    ap.add_argument("--seed", type=int, default=2026, help="base RNG seed")
    ap.add_argument("--skip-bench", action="store_true",
                    help="reuse the existing results/raw_timings.csv")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    raw_csv = args.results_dir / "raw_timings.csv"
    metrics_csv = args.results_dir / "metrics.csv"

    print("=" * 78)
    print(" Parallel Performance Analyzer - Option 3: Monte-Carlo estimation of pi")
    print(f" {platform.processor() or platform.machine()} | {cpu_count()} logical CPUs | "
          f"{platform.system()} {platform.release()} | Python {platform.python_version()}")
    print("=" * 78)

    if args.skip_bench:
        if not raw_csv.exists():
            sys.exit(f"--skip-bench given but {raw_csv} does not exist")
        print(f"[1/3] Skipping benchmark, reusing {display_path(raw_csv)}")
    else:
        sizes = sorted({int(s) for s in args.sizes})
        procs = sorted(set(args.procs))
        t0 = time.perf_counter()
        rows = run_benchmarks(sizes, procs, args.runs, args.seed)
        write_raw_csv(rows, raw_csv)
        print(f"  benchmark finished in {time.perf_counter() - t0:.1f} s")

    # Imported here (not at module top) so spawned pool workers, which
    # re-import this file, do not pay for loading pandas/matplotlib.
    import metrics
    import plot

    print("\n[2/3] Computing metrics")
    metrics.main(raw_csv, metrics_csv)

    print("\n[3/3] Generating plots")
    plot.main(metrics_csv, args.figures_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
