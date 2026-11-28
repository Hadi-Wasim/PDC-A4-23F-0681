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
│   └── metrics.csv
├── figures/             ← all generated plots
├── mpi/                 ← Q1 & Q2 MPI C programs, Makefile, run scripts, captured outputs
├── README.md
├── requirements.txt
└── .gitignore
```

---

# Question 3 — Parallel Performance Analyzer

_In progress: serial vs. parallel Monte-Carlo π, metrics engine and automated plots._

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

Captured outputs (rendered from the console logs in [`mpi/outputs/`](mpi/outputs)):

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

| 2A, p = 1 | 2A, p = 2 | 2A, p = 4 |
|---|---|---|
| ![2A-1](mpi/screenshots/q2a_scatter_reduce_np1.png) | ![2A-2](mpi/screenshots/q2a_scatter_reduce_np2.png) | ![2A-4](mpi/screenshots/q2a_scatter_reduce_np4.png) |

| 2B, p = 4, [2, 100000] | 2C, p = 2 | 2C, p = 4 |
|---|---|---|
| ![2B](mpi/screenshots/q2b_prime_counter_np4.png) | ![2C-2](mpi/screenshots/q2c_matvec_np2.png) | ![2C-4](mpi/screenshots/q2c_matvec_np4.png) |
