CC ?= cc
CFLAGS ?= -Wall -Wextra -O2 -std=c11 -pthread
CXX ?= c++
CXXFLAGS ?= -Wall -Wextra -O2 -std=c++17 -pthread
LDLIBS ?= -lm -pthread

TARGETS = prod-cons knn_pthreads

.PHONY: all clean run

all: $(TARGETS)

prod-cons: prod-cons.c
	$(CC) $(CFLAGS) -o $@ prod-cons.c $(LDLIBS)

knn_pthreads: knn_pthreads.cpp
	$(CXX) $(CXXFLAGS) -o $@ knn_pthreads.cpp $(LDLIBS)

run: prod-cons
	./prod-cons

run-knn: knn_pthreads
	./knn_pthreads

clean:
	rm -f $(TARGETS)
