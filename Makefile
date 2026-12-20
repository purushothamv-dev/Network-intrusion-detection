CC = gcc
CFLAGS = -std=c99 -Wall -Wextra -Wpedantic -O2
LDLIBS = -lm

all:
	$(CC) $(CFLAGS) src/main.c src/nb.c -o intrusion_detector $(LDLIBS)

test:
	$(CC) $(CFLAGS) tests/test_nb.c src/nb.c -o test_nb $(LDLIBS)
	./test_nb

run: all
	./intrusion_detector train data/network_flows.csv

clean:
	rm -f intrusion_detector test_nb *.o

.PHONY: all test run clean
