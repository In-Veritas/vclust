# Kmer-db-compatible prefilter written in Bend (https://github.com/bendlang/bend).
# prefilter.c is generated from src/*.bend by the Bend compiler (see README.md);
# building it needs only a C11 compiler, pthreads and libm.
CC ?= cc
CFLAGS ?= -std=c11 -O3

all: bin/kmer-db-bend

bin/kmer-db-bend: prefilter.c
	mkdir -p bin
	$(CC) $(CFLAGS) prefilter.c -lpthread -lm -o $@

clean:
	rm -f bin/kmer-db-bend
