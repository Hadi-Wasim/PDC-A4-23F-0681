/*
 * Program 1C - Bidirectional (All-to-All) Exchange with MPI_Send / MPI_Recv
 * PDC Assignment 4, Question 1                         Roll No: 23F-0681
 *
 * Each process r owns local_data[i] = r * 10 + i   (i = 0 .. p-1).
 * Process r sends local_data[j] to every process j != r, and stores the
 * integer it receives from process j in recv_buf[j].
 *
 * Expected result: on process j, recv_buf[i] == i * 10 + j for every i.
 * (recv_buf[j] on process j is its own element, copied locally.)
 *
 * Only MPI_Send / MPI_Recv are used - for the exchange and for ordering the
 * printed output.
 *
 * Build : mpicc -Wall -O2 -o prog1c_alltoall prog1c_alltoall.c
 * Run   : mpirun -np 3 ./prog1c_alltoall
 */
#define _POSIX_C_SOURCE 199309L   /* for nanosleep() under -std=c99 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define TAG_DATA  10   /* tag of the exchanged data elements          */
#define TAG_PRINT 99   /* tag of the token that orders the output      */

/*
 * Error handling: MPI_ERRORS_RETURN is installed on MPI_COMM_WORLD right
 * after MPI_Init; MPI_CHECK wraps every MPI call, prints the failing call
 * with MPI's error string and aborts all ranks.
 */
#define MPI_CHECK(call)                                                      \
    do {                                                                     \
        int mpi_rc_ = (call);                                                \
        if (mpi_rc_ != MPI_SUCCESS) {                                        \
            char err_str_[MPI_MAX_ERROR_STRING];                             \
            int err_len_ = 0;                                                \
            /* MPI_Error_string: turn the error code into readable text. */  \
            MPI_Error_string(mpi_rc_, err_str_, &err_len_);                  \
            fprintf(stderr, "[%s:%d] MPI call failed: %s -> %s\n",           \
                    __FILE__, __LINE__, #call, err_str_);                    \
            /* MPI_Abort: terminate every process in the communicator. */    \
            MPI_Abort(MPI_COMM_WORLD, mpi_rc_);                              \
        }                                                                    \
    } while (0)

/*
 * DEADLOCK-FREE STRATEGY: ordered pairwise exchange
 * --------------------------------------------------
 * 1. Every process visits its partners in the SAME increasing order
 *    j = 0, 1, ..., p-1 (skipping itself).
 * 2. Inside each pair {r, j}, the LOWER rank sends first and then receives;
 *    the HIGHER rank receives first and then sends. So inside a pair a send
 *    always faces a posted receive - never two blocking sends facing each
 *    other (the classic head-to-head deadlock).
 * 3. Sort all pairs by (larger rank, smaller rank). Walking partners in
 *    increasing order means every process handles its pairs in this one
 *    global order. The smallest unfinished pair therefore always has BOTH
 *    of its processes waiting on it, so it can complete; by induction every
 *    pair completes. No circular wait can form - and this holds even if
 *    MPI_Send never buffers (fully synchronous behaviour), so correctness
 *    does not depend on MPI's eager buffering of small messages.
 */
static void exchange_all(int rank, int size, const int *local_data, int *recv_buf)
{
    MPI_Status status;
    int j;

    recv_buf[rank] = local_data[rank];   /* own element: no message needed */

    for (j = 0; j < size; j++) {
        if (j == rank)
            continue;
        if (rank < j) {
            /* MPI_Send: lower rank of the pair sends local_data[j] to j first. */
            MPI_CHECK(MPI_Send(&local_data[j], 1, MPI_INT, j, TAG_DATA, MPI_COMM_WORLD));
            /* MPI_Recv: ...then receives j's element for us into recv_buf[j]. */
            MPI_CHECK(MPI_Recv(&recv_buf[j], 1, MPI_INT, j, TAG_DATA, MPI_COMM_WORLD, &status));
        } else {
            /* MPI_Recv: higher rank of the pair receives from j first... */
            MPI_CHECK(MPI_Recv(&recv_buf[j], 1, MPI_INT, j, TAG_DATA, MPI_COMM_WORLD, &status));
            /* MPI_Send: ...then sends local_data[j] back to j. */
            MPI_CHECK(MPI_Send(&local_data[j], 1, MPI_INT, j, TAG_DATA, MPI_COMM_WORLD));
        }
    }
}

/*
 * mpirun forwards each rank's stdout through its own pipe, so lines from
 * different ranks can reach the terminal out of order even when they were
 * printed in order. After printing, a rank flushes and pauses briefly so the
 * launcher forwards its line before the token lets the next rank print
 * (display only - no effect on the data exchange).
 */
static void flush_and_settle(void)
{
    struct timespec pause = {0, 20L * 1000 * 1000};   /* 20 ms */
    fflush(stdout);
    nanosleep(&pause, NULL);
}

/* Write "[a, b, c]" into `out` (which has room for `cap` chars). */
static void format_array(char *out, size_t cap, const int *a, int n)
{
    size_t used = 0;
    int i;
    used += (size_t)snprintf(out + used, cap - used, "[");
    for (i = 0; i < n && used < cap; i++)
        used += (size_t)snprintf(out + used, cap - used, i ? ", %d" : "%d", a[i]);
    if (used < cap)
        snprintf(out + used, cap - used, "]");
}

int main(int argc, char *argv[])
{
    int rank = 0, size = 0, i;
    int *local_data = NULL, *recv_buf = NULL;
    char *local_str = NULL, *recv_str = NULL;
    size_t str_cap;
    int my_errors = 0, total_errors = 0;
    MPI_Status status;

    /* MPI_Init: start the MPI runtime; must come before any other MPI call. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: MPI_Init failed\n");
        return EXIT_FAILURE;
    }

    /* MPI_Comm_set_errhandler: make failing calls return codes for MPI_CHECK. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));

    /* MPI_Comm_rank: this process's id within MPI_COMM_WORLD. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));

    /* MPI_Comm_size: number of processes taking part in the exchange. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    local_data = malloc((size_t)size * sizeof(int));
    recv_buf   = malloc((size_t)size * sizeof(int));
    str_cap    = (size_t)size * 16 + 16;
    local_str  = malloc(str_cap);
    recv_str   = malloc(str_cap);
    if (!local_data || !recv_buf || !local_str || !recv_str) {
        fprintf(stderr, "Process %d: out of memory\n", rank);
        /* MPI_Abort: cannot continue without buffers - stop all ranks. */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    for (i = 0; i < size; i++) {
        local_data[i] = rank * 10 + i;
        recv_buf[i] = -1;
    }

    exchange_all(rank, size, local_data, recv_buf);

    /* Verify: on process j, recv_buf[i] must equal i * 10 + j. */
    for (i = 0; i < size; i++)
        if (recv_buf[i] != i * 10 + rank)
            my_errors++;

    format_array(local_str, str_cap, local_data, size);
    format_array(recv_str, str_cap, recv_buf, size);

    /* Print in rank order: a token (running error count) is passed
     * P0 -> P1 -> ... -> P(p-1) -> P0 using MPI_Send / MPI_Recv only.      */
    if (rank != 0)
        /* MPI_Recv: wait for the print token from the previous rank. */
        MPI_CHECK(MPI_Recv(&total_errors, 1, MPI_INT, rank - 1, TAG_PRINT, MPI_COMM_WORLD, &status));
    else
        printf("=== Program 1C: all-to-all exchange with MPI_Send/MPI_Recv, p = %d ===\n", size);

    printf("Process %d: local_data = %s   recv_buf = %s   check recv_buf[i] == i*10 + %d : %s\n",
           rank, local_str, recv_str, rank, my_errors == 0 ? "PASS" : "FAIL");
    flush_and_settle();
    total_errors += my_errors;

    if (size > 1)
        /* MPI_Send: hand the token to the next rank (the last rank returns it to P0). */
        MPI_CHECK(MPI_Send(&total_errors, 1, MPI_INT, (rank + 1) % size, TAG_PRINT, MPI_COMM_WORLD));

    if (rank == 0 && size > 1) {
        /* MPI_Recv: P0 receives the token back after every rank has printed. */
        MPI_CHECK(MPI_Recv(&total_errors, 1, MPI_INT, size - 1, TAG_PRINT, MPI_COMM_WORLD, &status));
    }
    if (rank == 0) {
        printf("Verification over all %d processes: %d mismatches -> %s\n",
               size, total_errors, total_errors == 0 ? "PASS" : "FAIL");
        fflush(stdout);
    }

    free(local_data);
    free(recv_buf);
    free(local_str);
    free(recv_str);

    /* MPI_Finalize: release MPI resources; no MPI calls are allowed after it. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Process %d: MPI_Finalize failed\n", rank);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
