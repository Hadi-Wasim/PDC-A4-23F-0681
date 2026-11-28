#!/usr/bin/env bash
# Build and run every Question 2 configuration required by the assignment.
# Each run's console output is also saved to outputs/<name>.txt
set -euo pipefail
cd "$(dirname "$0")"

make --no-print-directory
mkdir -p outputs

run() {               # run <output-name> <np> <program> [args...]
    local name=$1 np=$2; shift 2
    {
        echo "\$ mpirun -np $np ./bin/$*"
        mpirun -np "$np" "./bin/$@"
    } 2>&1 | tee "outputs/$name.txt"
    echo
}

run q2a_scatter_reduce_np1 1 prog2a_scatter_reduce
run q2a_scatter_reduce_np2 2 prog2a_scatter_reduce
run q2a_scatter_reduce_np4 4 prog2a_scatter_reduce
run q2b_prime_counter_np4  4 prog2b_prime_counter 2 100000
run q2c_matvec_np2         2 prog2c_matvec
run q2c_matvec_np4         4 prog2c_matvec
