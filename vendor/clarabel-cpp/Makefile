# Clarabel C++ port — self-contained build (no third-party dependencies)
CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter
CPPFLAGS += -Iinclude

SRC := $(shell find src -name '*.cpp')
OBJ := $(patsubst src/%.cpp,build/%.o,$(SRC))

LIB := build/libclarabel.a

TEST_SRC := $(wildcard tests/test_*.cpp)
TEST_BIN := $(patsubst tests/%.cpp,build/tests/%,$(TEST_SRC))

EXAMPLE_SRC := $(wildcard examples/*.cpp)
EXAMPLE_BIN := $(patsubst examples/%.cpp,build/examples/%,$(EXAMPLE_SRC))

.PHONY: all lib tests examples run-tests clean

all: lib tests examples

lib: $(LIB)

$(LIB): $(OBJ)
	@mkdir -p $(@D)
	ar rcs $@ $^

build/%.o: src/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(OBJ:.o=.d) $(TEST_BIN:=.d) $(EXAMPLE_BIN:=.d)

build/tests/%: tests/%.cpp $(LIB)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP $< $(LIB) -o $@

build/examples/%: examples/%.cpp $(LIB)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP $< $(LIB) -o $@

tests: $(TEST_BIN)

examples: $(EXAMPLE_BIN)

run-tests: tests
	@fail=0; for t in $(TEST_BIN); do \
		echo "=== $$t ==="; $$t || fail=1; \
	done; \
	if [ $$fail -eq 0 ]; then echo "ALL TESTS PASSED"; else echo "TESTS FAILED"; exit 1; fi

clean:
	rm -rf build
