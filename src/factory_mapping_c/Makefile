# AI-assisted (Assignment 2): standalone macOS/Linux mapping library build.
CC = cc
CFLAGS += -std=c11 -Wall -Wextra -Wpedantic -O2 -ffp-contract=off -fPIC -I include
DARWIN := $(filter Darwin,$(shell uname -s))
LIB = build/libfactory_mapping_c.$(if $(DARWIN),dylib,so)
SRC = src/occupancy.c src/slam.c src/icp.c
.PHONY: all clean
all: $(LIB)
$(LIB): $(SRC) include/factory_mapping.h
	mkdir -p build
	$(CC) $(CFLAGS) $(LDFLAGS) $(if $(DARWIN),-dynamiclib,-shared) -o $@ $(SRC) -lm
clean:
	rm -rf build
