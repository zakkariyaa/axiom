UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
PYTHON  ?= python3

CFLAGS := -O3 -std=c11 -ffp-contract=off -fno-strict-aliasing -pthread -Wall -Wextra -Wno-unused-function -fPIC

ifeq ($(UNAME_S),Darwin)
  CC       ?= clang
  LIB_EXT  := dylib
  ZSTD_INC := $(shell if [ -d /opt/homebrew/include ]; then echo -I/opt/homebrew/include; elif [ -d /usr/local/include ]; then echo -I/usr/local/include; fi)
  ZSTD_LIB := $(shell if [ -d /opt/homebrew/lib ]; then echo -L/opt/homebrew/lib -Wl,-rpath,/opt/homebrew/lib; elif [ -d /usr/local/lib ]; then echo -L/usr/local/lib -Wl,-rpath,/usr/local/lib; fi)
  ifeq ($(UNAME_M),arm64)
    ARCH_FLAGS := -mcpu=native
  else
    ARCH_FLAGS := -march=native
  endif
else
  CC         ?= gcc
  LIB_EXT    := so
  ZSTD_INC   :=
  ZSTD_LIB   :=
  ARCH_FLAGS := -march=native
endif

LIB_OUT := axiom/libaxiom.$(LIB_EXT)

.PHONY: all test cross-isa fuzz clean

all: $(LIB_OUT)

$(LIB_OUT): src/axiom_core.c src/*.h
	$(CC) $(CFLAGS) $(ARCH_FLAGS) $(ZSTD_INC) $(ZSTD_LIB) -shared src/axiom_core.c -lzstd -lm -lpthread -o $@
	@echo "Built $@"

test: $(LIB_OUT)
	"$(PYTHON)" tests/test_axiom.py
	"$(PYTHON)" tests/test_ecosystem.py
	"$(PYTHON)" tests/test_cross_isa.py

fuzz: tests/fuzz_decode.c src/axiom_core.c src/*.h
	$(CC) -O1 -g -std=c11 -ffp-contract=off -fno-strict-aliasing -pthread -fsanitize=address,undefined \
	  -Isrc $(ZSTD_INC) $(ZSTD_LIB) tests/fuzz_decode.c src/axiom_core.c -lzstd -lm -lpthread -o tests/fuzz_decode
	./tests/fuzz_decode 20000

clean:
	rm -f axiom/libaxiom.dylib axiom/libaxiom.so tests/fuzz_decode
	rm -rf build dist *.egg-info tests/fuzz_decode.dSYM
