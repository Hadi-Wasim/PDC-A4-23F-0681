/*
 * Program 2B - Broadcast + Gather: Distributed Prime Counter
 * PDC Assignment 4, Question 2                         Roll No: 23F-0681
 *
 *  1. Root reads a and b from the command line.
 *  2. Root packs them into range[2] = {a, b} and sends both to every process
 *     with ONE MPI_Bcast call.
 *  3. With chunk = ceil((b - a + 1) / p), process r checks the integers in
 *         [a + r*chunk, a + (r+1)*chunk - 1]   (the last range is clipped to b)
 *  4. Each process counts the primes in its sub-range.
 *  5. MPI_Gather collects every local count into counts[p] at root.
 *  6. Root prints each process's local count and the total, and verifies the
 *     total against an independent serial Sieve of Eratosthenes.
 *
 * Build : mpicc -Wall -O2 -o prog2b_prime_counter prog2b_prime_counter.c
 * Run   : mpirun -np 4 ./prog2b_prime_counter 2 100000
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>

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

#define MAX_SIEVE 200000000   /* serial verification sieve limit (bytes) */

/* Trial division by 2, 3 and numbers of the form 6k +/- 1 up to sqrt(n). */
static int is_prime(long long n)
{
    long long i;
    if (n < 2) return 0;
    if (n < 4) return 1;
    if (n % 2 == 0 || n % 3 == 0) return 0;
    for (i = 5; i * i <= n; i += 6)
        if (n % i == 0 || n % (i + 2) == 0)
            return 0;
    return 1;
}

/* Independent serial check: Sieve of Eratosthenes over [0, b], count in [a, b]. */
static long long sieve_count(long long a, long long b)
{
    long long i, j, count = 0;
    char *composite;
    if (b < 2) return 0;
    if (a < 2) a = 2;
    composite = calloc((size_t)b + 1, 1);
    if (!composite) return -1;
    for (i = 2; i * i <= b; i++)
        if (!composite[i])
            for (j = i * i; j <= b; j += i)
                composite[j] = 1;
    for (i = a; i <= b; i++)
        count += !composite[i];
    free(composite);
    return count;
}

/* Parse a decimal int; returns 1 on success. */
static int parse_int(const char *s, int *out)
{
    char *end = NULL;
    long v;
    errno = 0;
    v = strtol(s, &end, 10);
    if (errno || end == s || *end != '\0' || v < INT_MIN || v > INT_MAX)
        return 0;
    *out = (int)v;
    return 1;
}

int main(int argc, char *argv[])
{
    int rank = 0, size = 0, r;
    int range[2] = {1, 0};          /* {a, b}; a > b means "invalid input" */
    int *counts = NULL;
    int local_count = 0;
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

    if (rank == 0) {
        /* Only root reads the command line. Invalid input leaves range = {1, 0},
         * which every process recognises after the broadcast and exits cleanly. */
        if (argc != 3 || !parse_int(argv[1], &range[0]) || !parse_int(argv[2], &range[1])
            || range[0] > range[1]) {
            fprintf(stderr, "Usage: mpirun -np <p> %s <a> <b>   (integers, a <= b)\n", argv[0]);
            range[0] = 1;
            range[1] = 0;
        }
    }

    /* MPI_Barrier: synchronise before starting the timer. */
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    t_start = MPI_Wtime();

    /* MPI_Bcast: ONE call sends the packed 2-int array {a, b} from root to all. */
    MPI_CHECK(MPI_Bcast(range, 2, MPI_INT, 0, MPI_COMM_WORLD));

    const long long a = range[0], b = range[1];
    if (a > b) {
        /* MPI_Finalize: every rank leaves cleanly after invalid input. */
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* Sub-range of this process: [a + r*chunk, a + (r+1)*chunk - 1], clipped to b. */
    const long long total_numbers = b - a + 1;
    const long long chunk = (total_numbers + size - 1) / size;     /* ceil */
    long long lo = a + (long long)rank * chunk;
    long long hi = a + (long long)(rank + 1) * chunk - 1;
    long long n;
    if (hi > b) hi = b;
    for (n = lo; n <= hi; n++)
        local_count += is_prime(n);

    if (rank == 0) {
        counts = malloc((size_t)size * sizeof(int));
        if (!counts) {
            fprintf(stderr, "Root: out of memory\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    /* MPI_Gather: every process sends its local_count; root stores them in
     * counts[0..p-1], ordered by rank.                                       */
    MPI_CHECK(MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD));
    t_end = MPI_Wtime();

    if (rank == 0) {
        long long total = 0, expected;
        printf("=== Program 2B: distributed prime counter, range [%lld, %lld], p = %d ===\n",
               a, b, size);
        printf("MPI_Bcast sent {a, b} = {%lld, %lld} in one call; chunk = %lld numbers/process\n",
               a, b, chunk);
        for (r = 0; r < size; r++) {
            long long rlo = a + (long long)r * chunk;
            long long rhi = a + (long long)(r + 1) * chunk - 1;
            if (rhi > b) rhi = b;
            printf("  Process %d: range [%lld, %lld]  local prime count = %d\n",
                   r, rlo, rhi, counts[r]);
            total += counts[r];
        }
        printf("Total primes between %lld and %lld: %lld\n", a, b, total);

        if (b <= MAX_SIEVE) {
            expected = sieve_count(a, b);
            printf("Serial Sieve of Eratosthenes check  : %lld -> %s\n", expected,
                   expected == total ? "PASS" : "FAIL");
        }
        if (a <= 2 && b == 100000)
            printf("Known value pi(100000) = 9592       : %s\n", total == 9592 ? "PASS" : "FAIL");
        printf("Elapsed time (Bcast + local counting + Gather): %.6f s\n", t_end - t_start);
        fflush(stdout);
        free(counts);
    }

    /* MPI_Finalize: release MPI resources. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Process %d: MPI_Finalize failed\n", rank);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
