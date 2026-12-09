# default to release mode
BUILD ?= release

# machine-specific paths (simplemc, Eigen, nlohmann/json, fmt) and the compiler: config.mk, overridable in
# config.local.mk or on the command line
include config.mk

# project headers are included relative to include/ (e.g. "diagram/vertex.hpp") from every directory
# -MMD -MP: each object gets a .d file listing the headers it includes, so a header change rebuilds its users
CXXFLAGS = --std=c++23 -Wall -Wextra -Werror -Wpedantic -MMD -MP -I$(INCLUDE_DIR) $(EXTERNAL_INCLUDES) -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX
LDFLAGS = $(EXTERNAL_LIBS)

# directories
SRC_DIR = src
INCLUDE_DIR = include
BUILD_DIR = build/$(BUILD)
BIN_DIR = bin

# target name
PROGRAM_NAME = diagramc

# sources files and corresponding object files - recursive, since sources now live under
# per-module subdirectories (src/diagram, src/updates, ...) rather than directly in src/
SOURCES = $(shell find $(SRC_DIR) -name '*.cpp')

# map src/file.cpp -> build/release/foo.o (preserving directory structure)
OBJECTS = $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(SOURCES))

# build-specific flags
DEBUG_FLAGS = -g -O0 -fsanitize=address -fno-omit-frame-pointer -fsanitize=undefined -DDEBUG
RELEASE_FLAGS = -O3 -DNDEBUG

# select flags based on BUILD variable
ifeq ($(BUILD), debug)
	CXXFLAGS += $(DEBUG_FLAGS)
else
	CXXFLAGS += $(RELEASE_FLAGS)
endif

# final target with build directory
TARGET = $(BIN_DIR)/$(PROGRAM_NAME)

# default target
all: $(TARGET)

# link to the program
$(TARGET): $(OBJECTS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# compile source files (preserving subdirectory structure in build)
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# header dependencies written by -MMD (absent before the first build)
-include $(OBJECTS:.o=.d)

# order-only prerequisites above need actual rules to create these directories - mkdir -p in
# the compile recipe above also handles per-file subdirectories (e.g. build/release/diagram/),
# but $(BUILD_DIR)/$(BIN_DIR) themselves still need to exist first for that mkdir invocation.
$(BUILD_DIR) $(BIN_DIR):
	mkdir -p $@

# diagnostic tool (tests/tools/mixing_trace.cpp): the release objects without diagramc's main
TRACE = $(BIN_DIR)/mixing_trace
trace: $(TRACE)

$(TRACE): tests/tools/mixing_trace.cpp $(filter-out $(BUILD_DIR)/main.o,$(OBJECTS)) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(filter %.cpp %.o,$^) -o $@ $(LDFLAGS)

-include $(TRACE).d

# convenience targets
debug:
	$(MAKE) BUILD=debug

release:
	$(MAKE) BUILD=release

clean:
	rm -f $(OBJECTS) $(OBJECTS:.o=.d)

cleanall:
	rm -rf build/ $(BIN_DIR)

.PHONY: all trace debug release clean cleanall
