/*
 * Program 1B - Ring Communication (Deadlock Fixed)
 * PDC Assignment 4, Question 1                         Roll No: 23F-0681
 *
 * p processes form a ring. Every process sends its rank to
 *     next = (rank + 1) % p
 * and receives a value from
 *     prev = (rank - 1 + p) % p.
 *
 * Version 1 - Blocking     : MPI_Send / MPI_Recv, ordered by rank parity
 *                            (even ranks send first, odd ranks receive first).
 * Version 2 - Non-blocking : MPI_Irecv / MPI_Isend completed by MPI_Waitall.
 *
 * Both versions print exactly the same line per process:
 *     Process <rank>: sent <sent> to P<next>, received <val> from P<prev>
 *
 * Build : mpicc -Wall -O2 -o prog1b_ring prog1b_ring.c
 * Run   : mpirun -np 4 ./prog1b_ring blocking
 *         mpirun -np 4 ./prog1b_ring nonblocking
 *         mpirun -np 6 ./prog1b_ring            (no argument = run both)
 */
#define _POSIX_C_SOURCE 199309L   /* for nanosleep() under -std=c99 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TAG_RING  1    /* tag of the actual ring messages                */
#define TAG_PRINT 99   /* tag of the token used only to order the output */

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

/* ------------------------------------------------------------------------ */
/* Version 1: blocking MPI_Send / MPI_Recv, made deadlock-free by ordering   */
/* ------------------------------------------------------------------------ */
static void ring_blocking(int rank, int size, int *sent, int *received)
{
    const int next = (rank + 1) % size;
    const int prev = (rank - 1 + size) % size;
    MPI_Status status;

    *sent = rank;

    /*
     * Why the naive version is unsafe: if EVERY rank calls MPI_Send first,
     * and the MPI library decides not to buffer the message (it is allowed
     * to block until the matching receive is posted - e.g. large messages,
     * or MPI_Ssend semantics), then all p ranks sit in MPI_Send waiting for
     * a receive nobody has posted: a circular wait = deadlock.
     *
     * Fix - break the cycle with parity ordering:
     *   even ranks : MPI_Send to next,     then MPI_Recv from prev
     *   odd  ranks : MPI_Recv from prev,   then MPI_Send to next
     * Phase 1: every even rank's send meets an odd neighbour that is already
     * receiving. Phase 2: the roles swap. For odd p, ranks p-1 and 0 are both
     * even, but P0's send is taken by P1 (odd) first, after which P0 posts
     * the receive that matches P(p-1)'s send - so the chain still completes.
     * This ordering is safe even if MPI_Send never buffers.
     */
    if (rank % 2 == 0) {
        /* MPI_Send: blocking send of my rank (1 int) to the next process. */
        MPI_CHECK(MPI_Send(sent, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
        /* MPI_Recv: blocking receive of 1 int from the previous process. */
        MPI_CHECK(MPI_Recv(received, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD, &status));
    } else {
        /* MPI_Recv: odd ranks receive first, absorbing an even rank's send. */
        MPI_CHECK(MPI_Recv(received, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD, &status));
        /* MPI_Send: then send my rank (1 int) to the next process. */
        MPI_CHECK(MPI_Send(sent, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
    }
}

/* ------------------------------------------------------------------------ */
/* Version 2: non-blocking MPI_Irecv / MPI_Isend + MPI_Waitall              */
/* ------------------------------------------------------------------------ */
static void ring_nonblocking(int rank, int size, int *sent, int *received)
{
    const int next = (rank + 1) % size;
    const int prev = (rank - 1 + size) % size;
    MPI_Request requests[2];
    MPI_Status statuses[2];

    *sent = rank;

    /* MPI_Irecv: post the receive from prev; returns immediately with a
     * request handle. Posting the receive first lets MPI deliver straight
     * into `received` without extra buffering.                             */
    MPI_CHECK(MPI_Irecv(received, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD, &requests[0]));

    /* MPI_Isend: start sending my rank to next; returns immediately.
     * `*sent` must not be modified until the request completes.           */
    MPI_CHECK(MPI_Isend(sent, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD, &requests[1]));

    /* MPI_Waitall: block until BOTH requests are complete. No process
     * blocks before it has posted both operations, so a circular wait is
     * impossible - safe for any p and any message size.                    */
    MPI_CHECK(MPI_Waitall(2, requests, statuses));
}

/*
 * mpirun forwards each rank's stdout through its own pipe, so lines from
 * different ranks can reach the terminal out of order even when they were
 * printed in order. After printing, a rank flushes and pauses briefly so the
 * launcher forwards its line before the token lets the next rank print
 * (display only - no effect on the ring communication).
 */
static void flush_and_settle(void)
{
    struct timespec pause = {0, 20L * 1000 * 1000};   /* 20 ms */
    fflush(stdout);
    nanosleep(&pause, NULL);
}

/*
 * Print one line per process in rank order. A token is passed P0 -> P1 ->
 * ... -> P(p-1) -> P0 with MPI_Send / MPI_Recv; it also counts processes
 * whose received value was wrong, so P0 can print a final verdict.
 */
static void print_ring_result(int rank, int size, int sent, int received)
{
    const int next = (rank + 1) % size;
    const int prev = (rank - 1 + size) % size;
    int errors = 0;
    MPI_Status status;

    if (rank != 0)
        /* MPI_Recv: wait for the print token (error count) from rank-1. */
        MPI_CHECK(MPI_Recv(&errors, 1, MPI_INT, rank - 1, TAG_PRINT, MPI_COMM_WORLD, &status));

    printf("Process %d: sent %d to P%d, received %d from P%d\n",
           rank, sent, next, received, prev);
    flush_and_settle();
    if (received != prev)
        errors++;

    /* MPI_Send: pass the token on (P(p-1) returns it to P0 to close the ring). */
    MPI_CHECK(MPI_Send(&errors, 1, MPI_INT, (rank + 1) % size, TAG_PRINT, MPI_COMM_WORLD));

    if (rank == 0) {
        /* MPI_Recv: P0 gets the token back once every process has printed. */
        MPI_CHECK(MPI_Recv(&errors, 1, MPI_INT, size - 1, TAG_PRINT, MPI_COMM_WORLD, &status));
        printf("Check: every process received the rank of its predecessor -> %s\n",
               errors == 0 ? "PASS" : "FAIL");
        fflush(stdout);
    }
}

int main(int argc, char *argv[])
{
    int rank = 0, size = 0;
    int sent = -1, received = -1;
    int run_blocking = 1, run_nonblocking = 1;

    /* MPI_Init: start the MPI runtime; must come before any other MPI call. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: MPI_Init failed\n");
        return EXIT_FAILURE;
    }

    /* MPI_Comm_set_errhandler: make failing calls return codes for MPI_CHECK. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));

    /* MPI_Comm_rank: this process's id within MPI_COMM_WORLD. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));

    /* MPI_Comm_size: number of processes in the ring. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    /* Every rank receives the same argv from mpirun, so all ranks agree. */
    if (argc > 1) {
        if (strcmp(argv[1], "blocking") == 0) {
            run_nonblocking = 0;
        } else if (strcmp(argv[1], "nonblocking") == 0) {
            run_blocking = 0;
        } else if (strcmp(argv[1], "both") != 0) {
            if (rank == 0)
                fprintf(stderr, "Usage: mpirun -np <p> %s [blocking|nonblocking|both]\n", argv[0]);
            /* MPI_Finalize: clean shutdown on every rank after a usage error. */
            MPI_Finalize();
            return EXIT_FAILURE;
        }
    }

    if (size < 2) {
        if (rank == 0)
            fprintf(stderr, "Error: a ring needs at least 2 processes (got %d)\n", size);
        /* MPI_Finalize: clean shutdown before exiting with an error. */
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (run_blocking) {
        if (rank == 0) {
            printf("=== Version 1: Blocking MPI_Send/MPI_Recv "
                   "(even ranks send first, odd ranks receive first), p = %d ===\n", size);
            fflush(stdout);
        }
        ring_blocking(rank, size, &sent, &received);
        print_ring_result(rank, size, sent, received);
    }

    if (run_nonblocking) {
        if (rank == 0) {
            printf("%s=== Version 2: Non-blocking MPI_Isend/MPI_Irecv + MPI_Waitall, p = %d ===\n",
                   run_blocking ? "\n" : "", size);
            fflush(stdout);
        }
        sent = received = -1;
        ring_nonblocking(rank, size, &sent, &received);
        print_ring_result(rank, size, sent, received);
    }

    /* MPI_Finalize: release MPI resources; no MPI calls are allowed after it. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Process %d: MPI_Finalize failed\n", rank);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
