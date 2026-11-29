# PDC-A4-23F-0681 — Parallel & Distributed Computing, Assignment 4

**Roll No:** 23F-0681 · **Repository:** <https://github.com/Hadi-Wasim/PDC-A4-23F-0681>

| Part | What | Where |
|---|---|---|
| Question 1 | Point-to-point MPI: message chain, deadlock-free ring, all-to-all exchange | [`mpi/q1/`](mpi/q1) |
| Question 2 | MPI collectives: Scatter/Reduce sum, Bcast/Gather prime counter, Scatter/Gather mat-vec | [`mpi/q2/`](mpi/q2) |
| Question 3 | **Parallel Performance Analyzer** — serial vs. parallel Monte-Carlo π, metrics engine, automated plots | [`src/`](src), [`results/`](results), [`figures/`](figures) |

## Repository layout

```
PDC-A4-23F-0681/
├── src/
│   ├── main.py          ← runs everything end-to-end (benchmark → metrics → plots)
│   ├── workloads.py     ← serial + multiprocessing Monte-Carlo π kernels
│   ├── metrics.py       ← speedup, efficiency, cost, overhead, serial fraction, isoefficiency
│   └── plot.py          ← all figures + dashboard
├── results/
│   ├── raw_timings.csv  ← workload, n, p, run, time_sec
│   ├── metrics.csv
│   └── terminal_main_skip_bench.png  ← screenshot of the analyzer's terminal output
├── figures/             ← all generated plots
├── mpi/                 ← Q1 & Q2 MPI C programs, Makefile, run scripts, output logs, screenshots
├── README.md
├── requirements.txt
└── .gitignore
```

---

# Question 3 — Parallel Performance Analyzer

## Project description

The analyzer implements **Option 3 – Monte-Carlo estimation of π with n samples** in a serial and a
parallel version, times both for every combination of problem size n ∈ {10⁶, 10⁷, 10⁸} and worker count
p ∈ {1, 2, 4, 8} (5 repetitions each, median used), computes the standard parallel-performance metrics,
and plots them automatically.

n random points are thrown into the unit square; the fraction inside the quarter circle x² + y² ≤ 1 tends to
π/4, so π ≈ 4·hits/n.

| Version | Implementation |
|---|---|
| **Serial (T_S)** | Fastest single-threaded kernel found after benchmarking variants: NumPy **SFC64** bit generator, **float32** samples, all arithmetic **in-place** on reusable blocks of 32 768 points (no temporaries, working set stays in L2 cache). ≈ 4.5 ns/sample — about 3× faster than the straightforward `default_rng().random(n)` version. |
| **Parallel (T_P)** | `multiprocessing.Pool` with p worker processes. n is split into p near-equal shares; each worker runs the *same* kernel on its share with an independent random stream (`SeedSequence.spawn`); the parent sums the p hit counts (reduction). |

**Timing methodology** (`src/main.py`)

* One persistent pool per p is started and warmed up **before** timing — process start-up is a one-time cost
  (like `MPI_Init`). The timed region is partition → dispatch → compute → reduction.
* Repetitions run in **rounds** (every configuration once per round) and the order inside each round is
  **shuffled** with a seeded RNG, so drifts (turbo budget, temperature, background tasks) and order effects
  spread evenly over all configurations instead of biasing one of them.
* `time.perf_counter()` wall-clock time; the **median of 5 runs** is used for every metric.

## Machine specifications

| | |
|---|---|
| CPU | Intel® Core™ i7-10750H @ 2.60 GHz (Comet Lake-H, Turbo Boost up to 5.0 GHz) |
| Cores / threads | 6 physical cores / 12 hardware threads (Hyper-Threading) |
| Cache | 256 KiB L2 per core, 12 MiB shared L3 |
| RAM | 32 GB (31.8 GB usable) |
| OS | Windows 11 Pro (build 26300) |
| Software | Python 3.14.7 · NumPy 2.5.2 · pandas 3.0.5 · Matplotlib 3.11.1 |
| Power state during the run | Laptop on **battery**, Windows *Balanced* power plan |
| MPI (Q1/Q2) | WSL2 Ubuntu 26.04 LTS · Open MPI 5.0.10 · gcc 15.2.0 |

## Install and run

```bash
pip install -r requirements.txt
python src/main.py
```

That single command benchmarks every (n, p) combination, writes `results/raw_timings.csv` and
`results/metrics.csv`, prints the tables below, and regenerates every figure in `figures/`.
Optional flags: `--skip-bench` (reuse the existing raw timings), `--runs`, `--sizes`, `--procs`.
`python src/metrics.py` and `python src/plot.py` can also be run on their own.

## Results

Screenshot of `python src/main.py --skip-bench` in Windows PowerShell. It recomputes the metrics, the
isoefficiency estimate and every plot from the committed `results/raw_timings.csv`:

![Terminal output of the analyzer](results/terminal_main_skip_bench.png)

The same tables as text (from the terminal output of `python src/main.py`, median of 5 runs per point):

```text
Parallel performance metrics - Monte-Carlo pi (median of 5 runs per point)
-----------------------------------------------------------------------------------------
            n   p    T_S (s)    T_P (s)  Speedup  Effic.   Cost (s)    T_o (s) f (serial)
-----------------------------------------------------------------------------------------
    1,000,000   1     0.0040     0.0045    0.887   0.887     0.0045     0.0005          -
    1,000,000   2     0.0040     0.0032    1.236   0.618     0.0064     0.0025     0.6186
    1,000,000   4     0.0040     0.0027    1.485   0.371     0.0107     0.0067     0.5644
    1,000,000   8     0.0040     0.0030    1.314   0.164     0.0242     0.0202     0.7268

   10,000,000   1     0.0458     0.0435    1.054   1.054     0.0435    -0.0024          -
   10,000,000   2     0.0458     0.0248    1.847   0.924     0.0496     0.0038     0.0826
   10,000,000   4     0.0458     0.0172    2.673   0.668     0.0686     0.0228     0.1656
   10,000,000   8     0.0458     0.0141    3.243   0.405     0.1131     0.0672     0.2095

  100,000,000   1     0.4457     0.4496    0.991   0.991     0.4496     0.0039          -
  100,000,000   2     0.4457     0.2350    1.897   0.948     0.4700     0.0243     0.0545
  100,000,000   4     0.4457     0.1491    2.989   0.747     0.5964     0.1507     0.1127
  100,000,000   8     0.4457     0.1271    3.506   0.438     1.0170     0.5713     0.1831
-----------------------------------------------------------------------------------------

Bonus - isoefficiency: problem size n needed to keep E >= 0.60 as p doubles
  Fitted model: T_S = c*n (c = 4.458e-09 s/sample),  T_o(n,p) = alpha_p + beta_p*n
  E = T_S/(T_S + T_o) >= 0.60  <=>  T_S >= 1.50*T_o
    A) this machine (full model):     n >= 1.50*alpha_p / (c - 1.50*beta_p)
    B) fixed overhead only (beta = 0): n >= 1.50*alpha_p / c   (classic W = K*T_o)
  E_max = c/(c + beta_p) is the efficiency limit as n -> infinity at that p.
     p  alpha_p (s)  beta_p (s/smpl)  E_max       A: n_min       B: n_min  B growth
     2       0.0019        2.236e-10   0.95        694,046        641,838         -
     4       0.0067        1.441e-09   0.76      4,405,344      2,269,043     x3.54
     8       0.0131        5.581e-09   0.44    unreachable      4,405,800     x1.94
    16       0.0279        1.276e-08   0.26    unreachable      9,397,804     x2.13  (extrapolated)
```

Metric definitions: S = T_S/T_P · E = S/p · C = p·T_P · T_o = p·T_P − T_S ·
f = (1/S − 1/p)/(1 − 1/p) (Karp–Flatt experimentally determined serial fraction; undefined at p = 1).
The π estimates printed by the run (last repetition of each configuration) were all within 3 standard
errors (σ = 1.64/√n) of π — within 4.3·10⁻³ for n = 10⁶ and within 2.5·10⁻⁴ for n = 10⁸.

## Figures

**Dashboard (all four plots)**

![Dashboard](figures/dashboard.png)

| Execution time vs. p | Speedup vs. p (ideal dashed) |
|---|---|
| ![Execution time](figures/exec_time_vs_p.png) | ![Speedup](figures/speedup_vs_p.png) |
| **Efficiency vs. p** | **Total overhead vs. p** |
| ![Efficiency](figures/efficiency_vs_p.png) | ![Overhead](figures/overhead_vs_p.png) |

## Analysis

**Overhead sources.** Monte-Carlo π is embarrassingly parallel: the only truly serial work is splitting n
into p shares and summing p integers, which costs microseconds. Everything that separates the measured
curves from the ideal line is therefore *parallel overhead*, and the fitted model T_o = α_p + β_p·n splits it
into two kinds. The **fixed overhead α_p** (≈ 2 ms, 7 ms and 13 ms of processor-time for p = 2, 4, 8) is the
cost of the parallel machinery itself: spawning p random-stream seeds, pickling p tasks and sending them over
pipes, waking p blocked worker processes (OS scheduling latency), returning the results, and idle time while
the slowest worker finishes before the reduction. It grows roughly linearly with p. The **size-dependent
overhead β_p·n** grows much faster with p (0.22 → 1.44 → 5.58 ns per sample). It cannot be communication,
which does not depend on n. The most likely cause is the per-sample slowdown of each core when more cores
are busy. With
Turbo Boost, one busy core runs at up to 5.0 GHz, but the all-core clock is lower, and on battery the package
power limit pushes it down further as more cores are active. At p = 8 we also exceed the 6 physical cores, so
pairs of workers share one core through Hyper-Threading; the SIMD-bound NumPy kernel gains little from the
sibling thread. Contention for shared L3 and memory bandwidth should play only a minor role, because each
worker's working set stays in its own L2 cache.

**Efficiency trends.** For a fixed n, efficiency falls as p grows (n = 10⁸: 0.99 → 0.95 → 0.75 → 0.44),
because total overhead p·T_P − T_S rises with p while the useful work stays constant. For a fixed p,
efficiency rises with n (p = 4: 0.37 → 0.67 → 0.75 for n = 10⁶ → 10⁸): the fixed overhead is amortised over
more work, which is Gustafson's scaled-speedup argument. At n = 10⁶ the whole serial job takes only 4 ms,
comparable to α_p, so the problem is overhead-dominated. Speedup never exceeds 1.5, and going from 4 to 8
workers actually makes it *slower* (2.7 ms → 3.0 ms). At p = 1, T_P ≈ T_S within ±5 %, which confirms that
dispatching one task costs well under a millisecond. The slightly super-unit values (S = 1.05) are timing
noise, not real super-linearity.

**Scalability limits.** The speedup curve bends away from the ideal line after p = 4: doubling from 4 to 8
workers adds only 17 % (2.99× → 3.51× at n = 10⁸). The isoefficiency analysis (bonus) makes the limit
explicit. To hold E ≥ 0.6, n must grow from ≈ 0.7 M samples at p = 2 to ≈ 4.4 M at p = 4. At p = 8 the
asymptotic efficiency E_max = c/(c + β_8) is only 0.44, so **no** problem size reaches 0.6 on this laptop.
The bottleneck is the hardware (6 cores, a power-limited clock), not the algorithm. If cores did not slow
down (β = 0, model B), the required n would roughly double each time p doubles (×3.5, ×1.9, ×2.1), i.e. the
isoefficiency function is about Θ(p). The program is therefore scalable in principle, and is limited here
by the platform.

**What the speedup curve says about the parallel fraction.** If performance were limited by a genuinely
serial part of the program (Amdahl's law), the Karp–Flatt serial fraction f would be the same for every p.
Instead, at n = 10⁸ it **rises with p** (0.055 → 0.113 → 0.183). That is the signature of overhead that grows
with p, not of a fixed serial fraction. The p = 2 value gives the best estimate of the effective serial
fraction, about 5 %, i.e. the program behaves as ≈ 95 % parallel. With that fraction, Amdahl's law would
predict S(8) = 1/(0.055 + 0.945/8) ≈ 5.8. The measured 3.5 falls short because of the rising hardware
overhead described above. The algorithm's own parallel fraction is > 99.99 %. Larger n, more physical cores,
or running on AC power (higher all-core clock) would move the curves toward the ideal line. Smaller n, or
p beyond the physical core count, moves them away.

---

# Question 1 — Ring Communication & Deadlock-Safe MPI

| Program | File | What it does |
|---|---|---|
| 1A | [`prog1a_chain.c`](mpi/q1/prog1a_chain.c) | 4-process chain with tagged `MPI_Send`/`MPI_Recv` (tags 100/200/300): 42 → 84 → 94 |
| 1B | [`prog1b_ring.c`](mpi/q1/prog1b_ring.c) | Ring exchange — **V1** blocking `MPI_Send`/`MPI_Recv` ordered by rank parity (even send first, odd receive first); **V2** `MPI_Irecv`/`MPI_Isend` + `MPI_Waitall` |
| 1C | [`prog1c_alltoall.c`](mpi/q1/prog1c_alltoall.c) | All-to-all exchange with only `MPI_Send`/`MPI_Recv`; ordered pairwise schedule (lower rank sends first, pairs visited in one global order) |

Every program uses `MPI_ERRORS_RETURN` + an `MPI_CHECK` macro (error string + `MPI_Abort`), validates the
process count, and comments every MPI call. The deadlock-freedom of 1B (V1) and 1C does not rely on MPI
buffering. Both were also re-built with every `MPI_Send` replaced by the fully synchronous `MPI_Ssend`
and still completed correctly: 1B for p = 2, 4, 5, 6, 7 and 1C for p = 2, 3, 5, 8.

```bash
sudo apt install openmpi-bin libopenmpi-dev   # once (Linux / WSL)
cd mpi && bash run_q1.sh                      # builds with make, runs every required config
```

Screenshots of the actual runs in a WSL Ubuntu terminal (the console text of each run is also saved in
[`mpi/outputs/`](mpi/outputs)).

**Build — all Q1 and Q2 programs compile with `-Wall -Wextra` and no warnings**

![build](mpi/screenshots/mpi_build.png)

| 1A, p = 4 | 1C, p = 3 |
|---|---|
| ![1A](mpi/screenshots/q1a_chain_np4.png) | ![1C](mpi/screenshots/q1c_alltoall_np3.png) |
| **1B blocking, p = 4** | **1B non-blocking, p = 4** |
| ![1B-b-4](mpi/screenshots/q1b_ring_blocking_np4.png) | ![1B-nb-4](mpi/screenshots/q1b_ring_nonblocking_np4.png) |
| **1B blocking, p = 6** | **1B non-blocking, p = 6** |
| ![1B-b-6](mpi/screenshots/q1b_ring_blocking_np6.png) | ![1B-nb-6](mpi/screenshots/q1b_ring_nonblocking_np6.png) |

# Question 2 — MPI Collective Operations

| Program | File | Collectives | Result |
|---|---|---|---|
| 2A | [`prog2a_scatter_reduce.c`](mpi/q2/prog2a_scatter_reduce.c) | `MPI_Scatter`, `MPI_Reduce(MPI_SUM)`, `MPI_Wtime` | Σ(1..10⁶) = 500 000 500 000 — PASS for p = 1, 2, 4 |
| 2B | [`prog2b_prime_counter.c`](mpi/q2/prog2b_prime_counter.c) | one `MPI_Bcast` of packed `{a, b}`, `MPI_Gather` of counts | 9 592 primes in [2, 100 000] — matches a serial sieve and π(10⁵) |
| 2C | [`prog2c_matvec.c`](mpi/q2/prog2c_matvec.c) | `MPI_Bcast` of x, `MPI_Scatter` of row blocks, `MPI_Gather` of y | y = [168, 204, 240, 276, 312, 348, 384, 420] — equals serial y for p = 2, 4 |

```bash
cd mpi && bash run_q2.sh
```

Screenshots of the actual runs in a WSL Ubuntu terminal:

| 2A, p = 1 | 2A, p = 2 | 2A, p = 4 |
|---|---|---|
| ![2A-1](mpi/screenshots/q2a_scatter_reduce_np1.png) | ![2A-2](mpi/screenshots/q2a_scatter_reduce_np2.png) | ![2A-4](mpi/screenshots/q2a_scatter_reduce_np4.png) |

| 2B, p = 4, [2, 100000] | 2C, p = 2 | 2C, p = 4 |
|---|---|---|
| ![2B](mpi/screenshots/q2b_prime_counter_np4.png) | ![2C-2](mpi/screenshots/q2c_matvec_np2.png) | ![2C-4](mpi/screenshots/q2c_matvec_np4.png) |
