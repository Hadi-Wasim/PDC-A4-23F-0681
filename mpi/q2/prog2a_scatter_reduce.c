/*
 * Program 2A - Parallel Array Sum with MPI_Scatter & MPI_Reduce
 * PDC Assignment 4, Question 2                         Roll No: 23F-0681
 *
 *  1. Root (rank 0) builds arr[i] = i + 1 for i = 0 .. N-1  (N = 1,000,000).
 *  2. MPI_Scatter hands every process an equal chunk of N/p elements.
 *  3. Every process sums its chunk (local sum).
 *  4. MPI_Reduce(MPI_SUM) combines the local sums into the global sum at root.
 *  5. Root checks the result against N*(N+1)/2 and prints PASS / FAIL.
 *  6. The whole parallel section (scatter + compute + reduce) is timed with
 *     MPI_Wtime(); root prints the elapsed time.
 *
 * If p does not divide N, the N % p leftover elements at the end of the
 * array are added by the root (they are never sent).
 *
 * Build : mpicc -Wall -O2 -o prog2a_scatter_reduce prog2a_scatter_reduce.c
 * Run   : mpirun -np 1|2|4 ./prog2a_scatter_reduce
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1000000

/* Error handling: every MPI call is checked (MPI_ERRORS_RETURN is set right
 * after MPI_Init); a failure prints the call + MPI error string and aborts. */
#define MPI_CHECK(call)                                                      \
    do {                                                                     \
        int mpi_rc_ = (call);                                                \
        if (mpi_rc_ != MPI_SUCCESS) {                                        \
            char err_str_[MPI_MAX_ERROR_STRING];                             \
            int err_len_ = 0;                                                \
            MPI_Error_string(mpi_rc_, err_str_, &err_len_);                  \
            fprintf(stderr, "[%s:%d] MPI call failed: %s -> %s\n",           \
                    __FILE__, __LINE__, #call, err_str_);                    \
            MPI_Abort(MPI_COMM_WORLD, mpi_rc_);                              \
        }                                                                    \
    } while (0)

int main(int argc, char *argv[])
{
    int rank = 0, size = 0, i;
    int *arr = NULL, *local = NULL;
    long long *all_local_sums = NULL;
    long long local_sum = 0, global_sum = 0;
    double t_start, t_end;

    /* MPI_Init: start the MPI runtime. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    /* MPI_Comm_set_errhandler: return error codes so MPI_CHECK can report them. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* MPI_Comm_rank / MPI_Comm_size: who am I, and how many processes are there. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    const int chunk = N / size;          /* elements per process            */
    const int leftover = N % size;       /* handled by root if p doesn't divide N */

    if (rank == 0) {
        arr = malloc((size_t)N * sizeof(int));
        all_local_sums = malloc((size_t)size * sizeof(long long));
        if (!arr || !all_local_sums) {
            fprintf(stderr, "Root: out of memory\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        for (i = 0; i < N; i++)
            arr[i] = i + 1;
    }
    local = malloc((size_t)(chunk > 0 ? chunk : 1) * sizeof(int));
    if (!local) {
        fprintf(stderr, "Process %d: out of memory\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* MPI_Barrier: line everyone up so the timer starts at the same moment. */
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    t_start = MPI_Wtime();               /* MPI_Wtime: wall-clock time in seconds */

    /* ---------------- timed parallel section ---------------- */
    /* MPI_Scatter: root splits arr into p contiguous chunks of `chunk` ints;
     * process r receives elements [r*chunk, (r+1)*chunk) into `local`.     */
    MPI_CHECK(MPI_Scatter(arr, chunk, MPI_INT, local, chunk, MPI_INT, 0, MPI_COMM_WORLD));

    for (i = 0; i < chunk; i++)
        local_sum += local[i];
    if (rank == 0)                       /* leftover tail when p does not divide N */
        for (i = chunk * size; i < N; i++)
            local_sum += arr[i];

    /* MPI_Reduce: add every process's local_sum (MPI_SUM) into global_sum on root. */
    MPI_CHECK(MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD));
    t_end = MPI_Wtime();
    /* -------------------------------------------------------- */

    /* MPI_Gather (reporting only, outside the timer): collect each local sum
     * at root to show how the work was distributed.                         */
    MPI_CHECK(MPI_Gather(&local_sum, 1, MPI_LONG_LONG, all_local_sums, 1, MPI_LONG_LONG,
                         0, MPI_COMM_WORLD));

    if (rank == 0) {
        const long long expected = (long long)N * (N + 1) / 2;
        printf("=== Program 2A: parallel array sum, N = %d, p = %d ===\n", N, size);
        printf("Each process received %d elements via MPI_Scatter%s\n", chunk,
               leftover ? " (root also summed the leftover tail)" : "");
        for (i = 0; i < size; i++) {
            /* process i owns values (i*chunk + 1) .. ((i+1)*chunk) */
            long long first = (long long)i * chunk + 1, last = (long long)(i + 1) * chunk;
            long long chunk_expected = (first + last) * (last - first + 1) / 2;
            if (i == 0 && leftover)
                chunk_expected += ((long long)chunk * size + 1 + N) * leftover / 2;
            printf("  Process %d: elements %lld..%lld  local sum = %lld  %s\n", i, first, last,
                   all_local_sums[i], all_local_sums[i] == chunk_expected ? "(ok)" : "(WRONG)");
        }
        printf("Global sum (MPI_Reduce) = %lld\n", global_sum);
        printf("Expected  N*(N+1)/2     = %lld\n", expected);
        printf("Verification: %s\n", global_sum == expected ? "PASS" : "FAIL");
        printf("Elapsed time of parallel section (scatter + local sum + reduce): %.6f s\n",
               t_end - t_start);
        fflush(stdout);
    }

    free(arr);
    free(local);
    free(all_local_sums);

    /* MPI_Finalize: release MPI resources. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Process %d: MPI_Finalize failed\n", rank);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
