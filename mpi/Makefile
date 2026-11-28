# Build all MPI programs into mpi/bin/
#   make          -> build everything
#   make clean    -> remove binaries
CC     = mpicc
CFLAGS = -Wall -Wextra -O2 -std=c99
LDLIBS = -lm
BIN    = bin

Q1 = $(BIN)/prog1a_chain $(BIN)/prog1b_ring $(BIN)/prog1c_alltoall
Q2 = $(BIN)/prog2a_scatter_reduce $(BIN)/prog2b_prime_counter $(BIN)/prog2c_matvec

all: $(Q1) $(Q2)

$(BIN)/%: q1/%.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

$(BIN)/%: q2/%.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)

.PHONY: all clean
