CXX ?= g++
CXXFLAGS ?= -O2 -g -Wall -Wextra -Wpedantic
CUDA_HOME ?= /usr/local/cuda
CUDA_LIBDIR ?= $(CUDA_HOME)/lib64

.PHONY: all cuda test test-cuda clean
all: paged-kv

paged-kv: paged_kv.cpp main.cpp paged_kv.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 paged_kv.cpp main.cpp $(LDFLAGS) -o $@

cuda: paged-kv-cuda

paged-kv-cuda: paged_kv.cpp cuda_backend.cpp main.cpp paged_kv.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -DKV_WITH_CUDA -I$(CUDA_HOME)/include \
		paged_kv.cpp cuda_backend.cpp main.cpp $(LDFLAGS) -L$(CUDA_LIBDIR) \
		-Wl,-rpath,$(CUDA_LIBDIR) -lcudart -o $@

test: paged-kv
	./paged-kv --test
	./paged-kv

test-cuda: paged-kv-cuda
	./paged-kv-cuda --test
	./paged-kv-cuda --test --per-page
	./paged-kv-cuda
	./paged-kv-cuda --per-page

clean:
	rm -f paged-kv paged-kv-cuda
