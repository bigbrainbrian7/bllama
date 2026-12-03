CXX ?= c++
CXXFLAGS ?= -O2 -g
# override keeps required flags when CXXFLAGS/CPPFLAGS are set on the command line.
override CXXFLAGS += -std=c++20 -Wall -Wextra -fopenmp -march=native
# Emit .d files so edits to headers rebuild the objects that include them.
override CPPFLAGS += -MMD -MP

BUILD_DIR = build
TARGET = $(BUILD_DIR)/main
SOURCES = $(wildcard src/*.cpp)
OBJECTS = $(SOURCES:src/%.cpp=$(BUILD_DIR)/%.o)
LIB_OBJECTS = $(filter-out $(BUILD_DIR)/main.o,$(OBJECTS))
TEST_SOURCES = $(wildcard tests/*_test.cpp)
TEST_TARGETS = $(TEST_SOURCES:tests/%.cpp=$(BUILD_DIR)/%)
TEST_OBJECTS = $(TEST_SOURCES:tests/%.cpp=$(BUILD_DIR)/tests/%.o)
BENCH_TARGET = $(BUILD_DIR)/bench
BENCH_OBJECT = $(BUILD_DIR)/tools/bench.o

# make CUDA=1 builds src/*.cu and enables the CUDA device. Run make clean when switching, flags are not tracked.
# Must stay above the rules: make expands prerequisites when it reads a rule.
ifdef CUDA
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
NVCCFLAGS ?= -O2 -g -arch=native
# per-thread default stream: kernels do not implicitly wait for the token copy stream
override NVCCFLAGS += -std=c++20 --default-stream per-thread -Xcompiler -Wall,-Wextra,-march=native
override CPPFLAGS  += -DBLLAMA_CUDA -I$(CUDA_HOME)/include
OBJECTS += $(patsubst src/%.cu,$(BUILD_DIR)/%.o,$(wildcard src/*.cu))
LDLIBS  += -L$(CUDA_HOME)/lib64 -lcudart
endif

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) $(LDLIBS) -o $@

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.cu | $(BUILD_DIR)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/%_test: $(BUILD_DIR)/tests/%_test.o $(LIB_OBJECTS)
	$(CXX) $(CXXFLAGS) $^ $(LDLIBS) -o $@

# Test objects are built only through the pattern chain above, so make would delete them as intermediates.
.SECONDARY: $(TEST_OBJECTS)

$(BUILD_DIR)/tests/%.o: tests/%.cpp | $(BUILD_DIR)/tests
	$(CXX) $(CPPFLAGS) -Isrc $(CXXFLAGS) -c $< -o $@

$(BENCH_TARGET): $(BENCH_OBJECT) $(LIB_OBJECTS)
	$(CXX) $(CXXFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/tools/%.o: tools/%.cpp | $(BUILD_DIR)/tools
	$(CXX) $(CPPFLAGS) -Isrc $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR) $(BUILD_DIR)/tests $(BUILD_DIR)/tools:
	mkdir -p $@

.PHONY: run test test-full sanitize bench clean

run: $(TARGET)
	./$(TARGET)

# test runs the unit tier of cuda_test (a few seconds, on every change), test-full adds the integration tier (before a commit);
# the other test binaries are fast and always run in full. Exit code 77 means skipped, it is reported but does not fail the run
test:      TEST_TIER = unit
test-full: TEST_TIER = all
test test-full: $(TEST_TARGETS)
	@for t in $(TEST_TARGETS); do echo "== $$t"; ./$$t ./models/stories15M.bin $(TEST_TIER); rc=$$?; if [ $$rc -eq 77 ]; then echo "(skipped)"; elif [ $$rc -ne 0 ]; then exit 1; fi; done

# runs the CUDA tests under each compute-sanitizer tool, memcheck also reports device memory leaks
sanitize: $(BUILD_DIR)/cuda_test
ifdef CUDA
	@for tool in memcheck racecheck synccheck initcheck; do echo "== $$tool"; extra=""; if [ $$tool = memcheck ]; then extra="--leak-check full"; fi; $(CUDA_HOME)/bin/compute-sanitizer --tool $$tool $$extra --error-exitcode 1 ./$(BUILD_DIR)/cuda_test ./models/stories15M.bin || exit 1; done
else
	@echo "sanitize needs a CUDA build: make CUDA=1 sanitize"; exit 1
endif

bench: $(BENCH_TARGET)
	./$(BENCH_TARGET)

clean:
	$(RM) -r $(BUILD_DIR)

-include $(OBJECTS:.o=.d) $(TEST_OBJECTS:.o=.d) $(BENCH_OBJECT:.o=.d)
