/*
 * Program 2C - Matrix-Vector Multiplication y = A.x with Scatter & Gather
 * PDC Assignment 4, Question 2                         Roll No: 23F-0681
 *
 *  1. Root builds the M x M matrix A[i][j] = i + j (M = 8) and x[i] = i + 1.
 *  2. MPI_Bcast sends the whole vector x to every process.
 *  3. MPI_Scatter gives every process M/p consecutive rows of A
 *     (A is stored row-major, so a block of rows is contiguous memory).
 *  4. Each process multiplies its rows by x -> local_y (M/p values).
 *  5. MPI_Gather collects the local_y blocks, in rank order, into y at root.
 *  6. Root prints y and compares it with a serial y = A.x.
 *
 * Requires M % p == 0 (p = 1, 2, 4, 8).
 *
 * Build : mpicc -Wall -O2 -o prog2c_matvec prog2c_matvec.c -lm
 * Run   : mpirun -np 2 ./prog2c_matvec      and      mpirun -np 4 ./prog2c_matvec
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define M 8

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

static void print_vector(const char *name, const double *v, int n)
{
    int i;
    printf("%s = [", name);
    for (i = 0; i < n; i++)
        printf(i ? ", %g" : "%g", v[i]);
    printf("]\n");
}

int main(int argc, char *argv[])
{
    int rank = 0, size = 0, i, j;
    double A[M * M];             /* full matrix - only filled on root          */
    double x[M];                 /* full vector - broadcast to everyone        */
    double y[M], y_serial[M];    /* results - only used on root                */
    double *local_A = NULL, *local_y = NULL;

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

    if (M % size != 0) {
        if (rank == 0)
            fprintf(stderr, "Error: M = %d must be divisible by p = %d (use p = 1, 2, 4 or 8)\n",
                    M, size);
        /* MPI_Finalize: clean shutdown on every rank. */
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    const int rows = M / size;   /* rows of A per process */

    if (rank == 0) {
        for (i = 0; i < M; i++) {
            for (j = 0; j < M; j++)
                A[i * M + j] = i + j;
            x[i] = i + 1;
        }
    }

    local_A   = malloc((size_t)rows * M * sizeof(double));
    local_y   = malloc((size_t)rows * sizeof(double));
    if (!local_A || !local_y) {
        fprintf(stderr, "Process %d: out of memory\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* MPI_Bcast: copy the whole vector x (M doubles) from root to all processes. */
    MPI_CHECK(MPI_Bcast(x, M, MPI_DOUBLE, 0, MPI_COMM_WORLD));

    /* MPI_Scatter: split A into p blocks of rows*M doubles (= `rows` full rows);
     * process r receives rows r*rows .. (r+1)*rows - 1 into local_A.          */
    MPI_CHECK(MPI_Scatter(A, rows * M, MPI_DOUBLE, local_A, rows * M, MPI_DOUBLE,
                          0, MPI_COMM_WORLD));

    /* Local matrix-vector product on the assigned rows. */
    for (i = 0; i < rows; i++) {
        double sum = 0.0;
        for (j = 0; j < M; j++)
            sum += local_A[i * M + j] * x[j];
        local_y[i] = sum;
    }

    /* MPI_Gather: concatenate every process's local_y (rows doubles each), in
     * rank order, into the final y on root.                                  */
    MPI_CHECK(MPI_Gather(local_y, rows, MPI_DOUBLE, y, rows, MPI_DOUBLE, 0, MPI_COMM_WORLD));

    if (rank == 0) {
        double max_err = 0.0;
        printf("=== Program 2C: y = A.x, M = %d, p = %d (%d rows per process) ===\n",
               M, size, rows);
        printf("A[i][j] = i + j:\n");
        for (i = 0; i < M; i++) {
            printf("  [");
            for (j = 0; j < M; j++)
                printf(j ? " %2g" : "%2g", A[i * M + j]);
            printf(" ]\n");
        }
        print_vector("x", x, M);
        for (i = 0; i < size; i++) {
            printf("  Process %d: rows %d..%d -> local y = [", i, i * rows, (i + 1) * rows - 1);
            for (j = 0; j < rows; j++)
                printf(j ? ", %g" : "%g", y[i * rows + j]);
            printf("]\n");
        }
        print_vector("Parallel y (MPI_Gather)", y, M);

        /* Serial reference y = A.x computed by root alone. */
        for (i = 0; i < M; i++) {
            y_serial[i] = 0.0;
            for (j = 0; j < M; j++)
                y_serial[i] += A[i * M + j] * x[j];
            if (fabs(y_serial[i] - y[i]) > max_err)
                max_err = fabs(y_serial[i] - y[i]);
        }
        print_vector("Serial   y (reference)", y_serial, M);
        printf("Max |parallel - serial| = %g -> %s\n", max_err, max_err < 1e-9 ? "PASS" : "FAIL");
        fflush(stdout);
    }

    free(local_A);
    free(local_y);

    /* MPI_Finalize: release MPI resources. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Process %d: MPI_Finalize failed\n", rank);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
