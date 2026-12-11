CXX ?= g++
CXXFLAGS ?= -O2 -g -Wall -Wextra -Wpedantic
CUDA_HOME ?= /usr/local/cuda
CUDA_LIBDIR ?= $(CUDA_HOME)/lib64
NVCC ?= $(CUDA_HOME)/bin/nvcc
NVCCFLAGS ?= -O3
CUDA_ARCH ?= sm_75

.PHONY: all cuda stage3 cache-consumer test test-cuda test-stage3 test-cache-consumer clean
all: paged-kv

paged-kv: paged_kv.cpp main.cpp paged_kv.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 paged_kv.cpp main.cpp $(LDFLAGS) -o $@

cuda: paged-kv-cuda

cuda_page_copy.o: cuda_page_copy.cu cuda_page_copy.hpp
	$(NVCC) $(NVCCFLAGS) -std=c++17 -arch=$(CUDA_ARCH) -c cuda_page_copy.cu -o $@

cuda_contention.o: cuda_contention.cu cuda_contention.hpp paged_kv.hpp
	$(NVCC) $(NVCCFLAGS) -std=c++17 -arch=$(CUDA_ARCH) -c cuda_contention.cu -o $@

paged-kv-cuda: paged_kv.cpp cuda_backend.cpp main.cpp paged_kv.hpp cuda_page_copy.hpp cuda_contention.hpp cuda_batch_api.hpp cuda_page_copy.o cuda_contention.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -DKV_WITH_CUDA -I$(CUDA_HOME)/include \
		paged_kv.cpp cuda_backend.cpp main.cpp cuda_page_copy.o cuda_contention.o $(LDFLAGS) -L$(CUDA_LIBDIR) \
		-Wl,-rpath,$(CUDA_LIBDIR) -lcudart -o $@

stage3: paged-kv-stage3

cuda_stage3_compute.o: cuda_stage3_compute.cu cuda_stage3_compute.hpp
	$(NVCC) $(NVCCFLAGS) -std=c++17 -arch=$(CUDA_ARCH) -c cuda_stage3_compute.cu -o $@

paged-kv-stage3: stage3.cpp cuda_batch_api.hpp cuda_page_copy.hpp cuda_stage3_compute.hpp cuda_page_copy.o cuda_stage3_compute.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -I$(CUDA_HOME)/include \
		stage3.cpp cuda_page_copy.o cuda_stage3_compute.o $(LDFLAGS) -L$(CUDA_LIBDIR) \
		-Wl,-rpath,$(CUDA_LIBDIR) -lcudart -o $@

test-stage3: paged-kv-stage3
	./paged-kv-stage3 mechanics
	./paged-kv-stage3 layers packed-dma 32 2 1 512 4
	./paged-kv-stage3 layers packed-dma 32 2 1 512 4 --compare-priority

cache-consumer: paged-kv-cache-consumer

paged-kv-cache-consumer: cache_consumer.cpp paged_kv.cpp cuda_backend.cpp paged_kv.hpp cuda_batch_api.hpp cuda_page_copy.hpp cuda_stage3_compute.hpp cuda_page_copy.o cuda_stage3_compute.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -pthread -DKV_WITH_CUDA -I$(CUDA_HOME)/include \
		cache_consumer.cpp paged_kv.cpp cuda_backend.cpp cuda_page_copy.o cuda_stage3_compute.o \
		$(LDFLAGS) -L$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA_LIBDIR) -lcudart -o $@

test-cache-consumer: paged-kv-cache-consumer
	./paged-kv-cache-consumer 128 288 0 1

test: paged-kv
	./paged-kv --test
	./paged-kv

test-cuda: paged-kv-cuda
	./paged-kv-cuda --test
	./paged-kv-cuda --test --per-page
	./paged-kv-cuda
	./paged-kv-cuda --per-page
	./paged-kv-cuda --test --gpu-copy
	./paged-kv-cuda --layout scattered --layout-pages 36 --gpu-copy
	./paged-kv-cuda --layers 36 --layout packed --layout-pages 72 --compute-tokens 512
	./paged-kv-cuda --layers 36 --layout packed --layout-pages 72 --compute-tokens 512 --gpu-copy
	./paged-kv-cuda --packed-cache --async-resume --layers 36 --pages 6 --transfer-groups 8

clean:
	rm -f paged-kv paged-kv-cuda paged-kv-stage3 paged-kv-cache-consumer cuda_page_copy.o cuda_contention.o cuda_stage3_compute.o
