KYOGRE_DIR ?= $(HOME)/Projects/kyogre
KYOGRE     ?= $(KYOGRE_DIR)/kyogre
HYDRO      ?= $(KYOGRE_DIR)/hydro
STD_DIR    ?= $(KYOGRE_DIR)/std
BUILD_DIR  := build

CC         ?= gcc
CFLAGS     ?= -O3 -march=native -Wall -Wextra -pthread

.PHONY: all clean check test dirs

all: dirs

dirs:
	@mkdir -p $(BUILD_DIR)

# Helper pattern: contract-verify and assemble standalone x86-64 ELF64 binary
define ky_build_x86
	@mkdir -p $(dir $(2))
	$(KYOGRE) check --target sysv_x64 --contracts -S $(STD_DIR) $(1)
	$(KYOGRE) build --target x86 -S $(STD_DIR) $(1) -o $(2)
	@chmod +x $(2)
endef

check: dirs
	@echo "Kyogre toolchain: $(KYOGRE)"
	@test -x $(KYOGRE)

test: check

clean:
	rm -rf $(BUILD_DIR)
