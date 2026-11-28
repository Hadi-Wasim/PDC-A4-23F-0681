# Build all MPI programs into mpi/bin/
#   make          -> build everything
#   make clean    -> remove binaries
CC     = mpicc
CFLAGS = -Wall -Wextra -O2 -std=c99
BIN    = bin

Q1 = $(BIN)/prog1a_chain $(BIN)/prog1b_ring $(BIN)/prog1c_alltoall

all: $(Q1)

$(BIN)/%: q1/%.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ $<

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)

.PHONY: all clean
