# Works with GCC on MSYS2 (use: mingw32-make) and on Linux/Colab (use: make)
#   make                 synthetic frames only (no OpenCV needed)
#   make USE_OPENCV=1    adds real video + YOLOv8 ONNX detector (needs OpenCV >= 4.7 + pkg-config)
CC      ?= gcc
CXX     ?= g++
CFLAGS  ?= -O2 -std=gnu11 -Wall -Wextra
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
# OpenMP for V2. Build without it with:  make OMPFLAGS=
OMPFLAGS ?= -fopenmp
PKGCONF ?= pkg-config
USE_OPENCV ?= 0

SRC     := src/main.c src/queue.c src/stages.c src/real.c
OBJ     := $(SRC:src/%.c=build/%.o)
HDR     := src/queue.h src/stages.h src/timing.h src/real.h src/video.h

ifeq ($(OS),Windows_NT)
  EXE := .exe
endif
TARGET := pdc$(EXE)

ifeq ($(USE_OPENCV),1)
  # OpenCV 5 registers as "opencv5", OpenCV 4 as "opencv4": use whichever exists
  CV_PKG    ?= $(shell $(PKGCONF) --exists opencv5 && echo opencv5 || echo opencv4)
  CV_CFLAGS := $(shell $(PKGCONF) --cflags $(CV_PKG))
  CV_LIBS   := $(shell $(PKGCONF) --libs $(CV_PKG))
  DEFS      := -DUSE_OPENCV
  OBJ       += build/video.o
  LINK      := $(CXX)          # C++ driver links the C++ runtime OpenCV needs
else
  LINK      := $(CC)
endif

all: $(TARGET)

# build/ remembers which flavour was built last, so switching USE_OPENCV rebuilds
build/flavour-$(USE_OPENCV):
	@mkdir -p build
	@rm -f build/flavour-* build/*.o
	@touch $@

build/%.o: src/%.c $(HDR) build/flavour-$(USE_OPENCV)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(DEFS) -c -o $@ $<

build/video.o: src/video.cpp src/video.h src/stages.h build/flavour-$(USE_OPENCV)
	$(CXX) $(CXXFLAGS) $(CV_CFLAGS) -c -o $@ $<

$(TARGET): $(OBJ)
	$(LINK) $(OMPFLAGS) -pthread -o $@ $(OBJ) $(CV_LIBS) -lm

run-serial: $(TARGET)
	./$(TARGET) --mode serial --frames 200 --work 20

run-pthreads: $(TARGET)
	./$(TARGET) --mode pthreads --frames 200 --work 20 --workers 4 --qcap 8

# Python: "python" in MSYS2 UCRT64 / Windows, override with  make plots PY=python3  on Linux
PY ?= python

bench: $(TARGET)
	./bench.sh 200 20 4

bench-qcap: $(TARGET)
	./bench_qcap.sh 5 1000 20 4

bench-omp: $(TARGET)
	./bench_omp.sh 4 1000 20

bench-video: $(TARGET)
	./bench_video.sh 4 300 vtest.avi yolov8n.onnx

# V4 MPI (Linux / Colab / Kaggle / WSL2 with OpenMPI; not MSYS2)
mpi: src/mpi_main.c src/stages.c src/stages.h
	mpicc $(CFLAGS) $(OMPFLAGS) -o pdc_mpi src/mpi_main.c src/stages.c -lm

bench-mpi: mpi
	./bench_mpi.sh 4 1000 20 4

plots:
	$(PY) analyze.py --hw "Intel i5-8265U, 4C/8T, Windows"

# removes build outputs only; benchmark CSVs and plots are kept
clean:
	rm -rf $(TARGET) build pdc_mpi

# removes benchmark results too
clean-results:
	rm -f results.csv results_qcap.csv results_omp.csv results_video.csv results_mpi.csv summary_*.csv results_table.md
	rm -rf plots
.PHONY: all run-serial run-pthreads bench bench-qcap bench-omp bench-video mpi bench-mpi plots clean clean-results
