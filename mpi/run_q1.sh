#!/usr/bin/env bash
# Build and run every Question 1 configuration required by the assignment.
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

run q1a_chain_np4            4 prog1a_chain
run q1b_ring_blocking_np4    4 prog1b_ring blocking
run q1b_ring_nonblocking_np4 4 prog1b_ring nonblocking
run q1b_ring_blocking_np6    6 prog1b_ring blocking
run q1b_ring_nonblocking_np6 6 prog1b_ring nonblocking
run q1c_alltoall_np3         3 prog1c_alltoall
