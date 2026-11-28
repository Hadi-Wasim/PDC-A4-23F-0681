# PDC-A4-23F-0681 — Parallel & Distributed Computing, Assignment 4

Roll No: **23F-0681**

This repository contains:

- **Question 1** – point-to-point MPI programs (message chain, deadlock-free ring, all-to-all exchange) in `mpi/q1/`
- **Question 2** – MPI collective-operation programs in `mpi/q2/`
- **Question 3** – a Parallel Performance Analyzer (serial vs. parallel workload, metrics engine, automated plots) in `src/`

> Work in progress — sections are added as each part is completed.

## Repository layout

```
PDC-A4-23F-0681/
├── mpi/            ← MPI C programs for Q1 and Q2 (+ captured outputs)
├── src/            ← Q3: main.py, metrics.py, plot.py
├── results/        ← raw_timings.csv, metrics.csv
├── figures/        ← generated plots
├── README.md
├── requirements.txt
└── .gitignore
```

## Question 1 — Ring Communication & Deadlock-Safe MPI

| Program | File | What it does |
|---|---|---|
| 1A | `mpi/q1/prog1a_chain.c` | 4-process chain with tagged `MPI_Send`/`MPI_Recv`: 42 → 84 → 94 |
| 1B | `mpi/q1/prog1b_ring.c` | Ring exchange — blocking (even-send-first / odd-recv-first) and non-blocking (`MPI_Isend`/`MPI_Irecv`/`MPI_Waitall`) |
| 1C | `mpi/q1/prog1c_alltoall.c` | All-to-all exchange with only `MPI_Send`/`MPI_Recv`, deadlock-free ordered pairwise schedule |

Build and run (Linux / WSL with OpenMPI):

```bash
sudo apt install openmpi-bin libopenmpi-dev   # once
cd mpi
bash run_q1.sh        # builds with make, runs every required config, saves outputs/q1*.txt
```
