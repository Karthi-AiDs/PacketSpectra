NVCC ?= nvcc
CXXFLAGS ?= -std=c++17 -O2
INCLUDES = -Iinclude
SOURCES = src/main.cu src/gpu_analysis.cu src/data_loader.cpp
TARGET = build/packetspectra

.PHONY: all run clean test-cpu
all: $(TARGET)

$(TARGET): $(SOURCES) include/packetspectra.h
	mkdir -p build
	$(NVCC) $(CXXFLAGS) $(INCLUDES) -x cu $(SOURCES) -lcufft -o $(TARGET)

run: $(TARGET)
	./$(TARGET) --windows 128 --samples 256 --seed 42 --output-dir results

clean:
	rm -rf build

test-cpu:
	mkdir -p build
	g++ -std=c++17 -Wall -Wextra -Iinclude src/data_loader.cpp tests/test_cpu.cpp -o build/test_cpu
	./build/test_cpu
