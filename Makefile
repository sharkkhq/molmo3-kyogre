SAPPHIRE_DIR ?= $(HOME)/Sharkk/sapphire
SAPPHIRE     ?= $(SAPPHIRE_DIR)/sapphire
HYDRO        ?= $(SAPPHIRE_DIR)/hydro
STD_DIR      ?= $(SAPPHIRE_DIR)/std
BUILD_DIR    := build
SAPPHIRE_OPT ?= max

CC         ?= gcc
CFLAGS     ?= -O3 -march=native -Wall -Wextra -pthread

.PHONY: all clean check fmt test test-gpu-gate test-matmul test-ops-attn test-tiny-gen test-tokenizer test-image-prep test-tiny-e2e test-server test-mcp test-compare server tools dirs

all: dirs tools server

server: $(BUILD_DIR)/molmo3_server

src/compare_bridge.asm: src/compare_bridge.hydro $(STD_DIR)/image/metrics.asm $(STD_DIR)/image/geometry.asm $(STD_DIR)/image/scale.asm
	$(HYDRO) compile --reproducible -S $(STD_DIR) $< -o $@

$(BUILD_DIR)/molmo3_server: src/molmo3_server.asm src/mcp.asm src/compare_bridge.asm src/engine.asm src/gpu_dispatch.asm src/tokenizer.asm src/image_prep.asm src/image_decode.asm src/m3k_format.asm src/shaders/matmul.asm src/shaders/ops.asm src/shaders/attn.asm sapphire.toml | dirs
	$(call sp_build_x86,$<,$@,-g $(BUILD_DIR)/molmo3_server.defogger)

tools: $(BUILD_DIR)/convert_molmo3 $(BUILD_DIR)/gen_tiny_oracle

$(BUILD_DIR)/convert_molmo3: tools/convert_molmo3.c tools/m3k_format.h | dirs
	$(CC) $(CFLAGS) $< -o $@ -lm

$(BUILD_DIR)/gen_tiny_oracle: tools/gen_tiny_oracle.c tools/m3k_format.h | dirs
	$(CC) $(CFLAGS) $< -o $@ -lm

test-tiny-gen: $(BUILD_DIR)/gen_tiny_oracle
	./$(BUILD_DIR)/gen_tiny_oracle $(BUILD_DIR)/test_tiny.m3k $(BUILD_DIR)/golden_tiny.bin
	$(SAPPHIRE) check --target sysv_x64 -S $(STD_DIR) src/m3k_format.asm

dirs:
	@mkdir -p $(BUILD_DIR)

# Helper pattern: contract-verify and assemble standalone x86-64 ELF64 binary with Sapphire optimizer + dead-code pruning
define sp_build_x86
	@mkdir -p $(dir $(2))
	$(SAPPHIRE) check --target sysv_x64 --contracts -S $(STD_DIR) $(1)
	$(SAPPHIRE) build --target sysv_x64 --opt $(SAPPHIRE_OPT) --prune -S $(STD_DIR) $(3) $(1) -o $(2).tmp
	@chmod +x $(2).tmp && mv -f $(2).tmp $(2)
endef

$(BUILD_DIR)/test_gpu_gate: tests/test_gpu_gate.asm src/gpu_dispatch.asm | dirs
	$(call sp_build_x86,$<,$@,)

test-gpu-gate: $(BUILD_DIR)/test_gpu_gate
	./$(BUILD_DIR)/test_gpu_gate

$(BUILD_DIR)/gpu_test_rt.o: tests/gpu_test_rt.asm src/gpu_dispatch.asm src/shaders/matmul.asm src/shaders/ops.asm src/shaders/attn.asm | dirs
	$(SAPPHIRE) check --target sysv_x64 --emit obj --contracts -S $(STD_DIR) $<
	$(SAPPHIRE) build --target sysv_x64 --emit obj --opt $(SAPPHIRE_OPT) -S $(STD_DIR) $< -o $@

$(BUILD_DIR)/test_matmul_gpu: tests/test_matmul_gpu.c $(BUILD_DIR)/gpu_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_matmul_gpu.c $(BUILD_DIR)/gpu_test_rt.o -o $@ -lm

test-matmul: $(BUILD_DIR)/test_matmul_gpu
	./$(BUILD_DIR)/test_matmul_gpu

$(BUILD_DIR)/test_ops_attn_gpu: tests/test_ops_attn_gpu.c $(BUILD_DIR)/gpu_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_ops_attn_gpu.c $(BUILD_DIR)/gpu_test_rt.o -o $@ -lm

test-ops-attn: $(BUILD_DIR)/test_ops_attn_gpu
	./$(BUILD_DIR)/test_ops_attn_gpu

check: dirs
	@echo "Sapphire toolchain: $(SAPPHIRE)"
	@test -x $(SAPPHIRE)
	@$(SAPPHIRE) version

fmt:
	$(SAPPHIRE) advise --target sysv_x64 --fmt --fix --all-files -S $(STD_DIR) src/molmo3_server.asm src/mcp.asm

$(BUILD_DIR)/tok_test_rt.o: tests/tok_test_rt.asm src/tokenizer.asm src/m3k_format.asm | dirs
	$(SAPPHIRE) check --target sysv_x64 --emit obj --contracts -S $(STD_DIR) $<
	$(SAPPHIRE) build --target sysv_x64 --emit obj --opt $(SAPPHIRE_OPT) -S $(STD_DIR) $< -o $@

$(BUILD_DIR)/test_tokenizer: tests/test_tokenizer.c $(BUILD_DIR)/tok_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_tokenizer.c $(BUILD_DIR)/tok_test_rt.o -o $@

test-tokenizer: $(BUILD_DIR)/test_tokenizer
	@if [ -f models/molmo3-8b.m3t ]; then ./$(BUILD_DIR)/test_tokenizer models/molmo3-8b.m3t; else echo "SKIP test-tokenizer (no models/molmo3-8b.m3t)"; fi

$(BUILD_DIR)/img_test_rt.o: tests/img_test_rt.asm src/image_prep.asm src/image_decode.asm sapphire.toml | dirs
	$(SAPPHIRE) check --target sysv_x64 --emit obj --contracts -S $(STD_DIR) $<
	$(SAPPHIRE) build --target sysv_x64 --emit obj --opt $(SAPPHIRE_OPT) --prune -S $(STD_DIR) $< -o $@

$(BUILD_DIR)/test_image_prep: tests/test_image_prep.c $(BUILD_DIR)/img_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_image_prep.c $(BUILD_DIR)/img_test_rt.o -o $@ -lm

test-image-prep: $(BUILD_DIR)/test_image_prep
	./$(BUILD_DIR)/test_image_prep

$(BUILD_DIR)/engine_test_rt.o: tests/engine_test_rt.asm src/engine.asm src/gpu_dispatch.asm src/m3k_format.asm src/shaders/matmul.asm src/shaders/ops.asm src/shaders/attn.asm | dirs
	$(SAPPHIRE) check --target sysv_x64 --emit obj --contracts -S $(STD_DIR) $<
	$(SAPPHIRE) build --target sysv_x64 --emit obj --opt $(SAPPHIRE_OPT) -S $(STD_DIR) $< -o $@

$(BUILD_DIR)/test_tiny_e2e: tests/test_tiny_e2e.c $(BUILD_DIR)/engine_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_tiny_e2e.c $(BUILD_DIR)/engine_test_rt.o -o $@ -lm

test-tiny-e2e: test-tiny-gen $(BUILD_DIR)/test_tiny_e2e
	./$(BUILD_DIR)/test_tiny_e2e

test-server: $(BUILD_DIR)/molmo3_server test-tiny-gen
	python3 tests/test_server.py

test-mcp: $(BUILD_DIR)/molmo3_server test-tiny-gen
	python3 tests/test_mcp.py

test-compare: $(BUILD_DIR)/molmo3_server test-tiny-gen
	python3 tests/test_compare.py

test: check test-gpu-gate test-matmul test-ops-attn test-tiny-gen test-tokenizer test-image-prep test-tiny-e2e test-server test-mcp test-compare

clean:
	rm -rf $(BUILD_DIR)
