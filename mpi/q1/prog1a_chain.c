/*
 * Program 1A - Point-to-Point Message Chain
 * PDC Assignment 4, Question 1                         Roll No: 23F-0681
 *
 * Runs with EXACTLY 4 processes and passes one integer down a chain:
 *
 *     P0: x = 42          --(tag 100)-->  P1
 *     P1: x = x * 2 = 84  --(tag 200)-->  P2
 *     P2: x = x + 10 = 94 --(tag 300)-->  P3
 *     P3: prints the final value (94)
 *
 * Deadlock freedom: the communication graph is a simple path (no cycle).
 * Every MPI_Send has exactly one matching MPI_Recv that is (or will be)
 * posted by the next process, so no process can wait forever.
 *
 * Build : mpicc -Wall -O2 -o prog1a_chain prog1a_chain.c
 * Run   : mpirun -np 4 ./prog1a_chain
 */
#define _POSIX_C_SOURCE 199309L   /* for nanosleep() under -std=c99 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define REQUIRED_PROCS 4
#define INITIAL_VALUE  42
#define EXPECTED_FINAL 94

/* One distinct tag per hop, so a message can only match the receive meant for it. */
#define TAG_P0_TO_P1 100
#define TAG_P1_TO_P2 200
#define TAG_P2_TO_P3 300

/*
 * Error handling: right after MPI_Init we switch MPI_COMM_WORLD to
 * MPI_ERRORS_RETURN, so a failing call returns an error code instead of
 * killing the job silently. MPI_CHECK wraps every MPI call, prints the file,
 * line, failing call and MPI's own error string, then aborts all ranks.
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
 * mpirun forwards each rank's stdout through its own pipe, so lines from
 * different ranks can reach the terminal out of order even when they were
 * printed in order. A receiver pauses briefly before printing, giving the
 * launcher time to forward the sender's line first (display only - this
 * has no effect on the communication itself).
 */
static void settle_output(void)
{
    struct timespec pause = {0, 20L * 1000 * 1000};   /* 20 ms */
    nanosleep(&pause, NULL);
}

/* Receive exactly one int from `source` with `tag`, and check the envelope. */
static int recv_one_int(int source, int tag)
{
    int value = 0;
    int count = 0;
    MPI_Status status;

    /* MPI_Recv: blocking receive of one MPI_INT from `source` carrying `tag`.
     * It returns only after the message has been copied into `value`.      */
    MPI_CHECK(MPI_Recv(&value, 1, MPI_INT, source, tag, MPI_COMM_WORLD, &status));

    /* MPI_Get_count: confirm that exactly one integer arrived. */
    MPI_CHECK(MPI_Get_count(&status, MPI_INT, &count));
    if (count != 1 || status.MPI_SOURCE != source || status.MPI_TAG != tag) {
        fprintf(stderr, "Unexpected message: count=%d source=%d tag=%d\n",
                count, status.MPI_SOURCE, status.MPI_TAG);
        /* MPI_Abort: a malformed message is unrecoverable - stop all ranks. */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    settle_output();
    return value;
}

int main(int argc, char *argv[])
{
    int rank = 0, size = 0;
    int x = 0, received = 0;

    /* MPI_Init: start the MPI runtime; must come before any other MPI call. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: MPI_Init failed\n");
        return EXIT_FAILURE;
    }

    /* MPI_Comm_set_errhandler: make failing calls return codes for MPI_CHECK. */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));

    /* MPI_Comm_rank: this process's id (0 .. size-1) in MPI_COMM_WORLD. */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));

    /* MPI_Comm_size: total number of processes started by mpirun. */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (size != REQUIRED_PROCS) {
        if (rank == 0)
            fprintf(stderr, "Error: Program 1A needs exactly %d processes "
                            "(got %d). Run: mpirun -np %d %s\n",
                    REQUIRED_PROCS, size, REQUIRED_PROCS, argv[0]);
        /* MPI_Finalize: shut MPI down cleanly on every rank before exiting. */
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    switch (rank) {
    case 0:
        x = INITIAL_VALUE;
        /* MPI_Send: blocking standard-mode send of x (1 int) to P1, tag 100. */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 1, TAG_P0_TO_P1, MPI_COMM_WORLD));
        printf("Process 0: initialized x = %d, sent %d to P1 (tag %d)\n",
               x, x, TAG_P0_TO_P1);
        break;

    case 1:
        received = recv_one_int(0, TAG_P0_TO_P1);   /* MPI_Recv from P0, tag 100 */
        x = received * 2;
        /* MPI_Send: forward the doubled value (1 int) to P2 with tag 200. */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 2, TAG_P1_TO_P2, MPI_COMM_WORLD));
        printf("Process 1: received %d from P0 (tag %d), computed %d * 2 = %d, "
               "sent %d to P2 (tag %d)\n",
               received, TAG_P0_TO_P1, received, x, x, TAG_P1_TO_P2);
        break;

    case 2:
        received = recv_one_int(1, TAG_P1_TO_P2);   /* MPI_Recv from P1, tag 200 */
        x = received + 10;
        /* MPI_Send: forward the value + 10 (1 int) to P3 with tag 300. */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 3, TAG_P2_TO_P3, MPI_COMM_WORLD));
        printf("Process 2: received %d from P1 (tag %d), computed %d + 10 = %d, "
               "sent %d to P3 (tag %d)\n",
               received, TAG_P1_TO_P2, received, x, x, TAG_P2_TO_P3);
        break;

    case 3:
        received = recv_one_int(2, TAG_P2_TO_P3);   /* MPI_Recv from P2, tag 300 */
        printf("Process 3: received %d from P2 (tag %d) -> FINAL VALUE = %d\n",
               received, TAG_P2_TO_P3, received);
        printf("Process 3: chain %d -> %d -> %d %s\n",
               INITIAL_VALUE, INITIAL_VALUE * 2, received,
               received == EXPECTED_FINAL ? "verified (PASS)" : "does NOT match 94 (FAIL)");
        break;
    }
    fflush(stdout);

    /* MPI_Finalize: release MPI resources; no MPI calls are allowed after it
     * (so a failure here is reported directly instead of via MPI_Abort).    */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Process %d: MPI_Finalize failed\n", rank);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
