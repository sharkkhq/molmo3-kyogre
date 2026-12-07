KYOGRE_DIR ?= $(HOME)/Projects/kyogre
KYOGRE     ?= $(KYOGRE_DIR)/kyogre
HYDRO      ?= $(KYOGRE_DIR)/hydro
STD_DIR    ?= $(KYOGRE_DIR)/std
BUILD_DIR  := build

CC         ?= gcc
CFLAGS     ?= -O3 -march=native -Wall -Wextra -pthread

.PHONY: all clean check test test-gpu-gate test-matmul test-ops-attn test-tiny-gen test-tokenizer test-image-prep test-tiny-e2e test-server server tools dirs

all: dirs tools server

server: $(BUILD_DIR)/molmo3_server

$(BUILD_DIR)/molmo3_server: src/molmo3_server.asm src/engine.asm src/gpu_dispatch.asm src/tokenizer.asm src/image_prep.asm src/jpeg.asm src/m3k_format.asm src/shaders/matmul.asm src/shaders/ops.asm src/shaders/attn.asm | dirs
	$(call ky_build_x86,$<,$@)

tools: $(BUILD_DIR)/convert_molmo3 $(BUILD_DIR)/gen_tiny_oracle

$(BUILD_DIR)/convert_molmo3: tools/convert_molmo3.c tools/m3k_format.h | dirs
	$(CC) $(CFLAGS) $< -o $@ -lm

$(BUILD_DIR)/gen_tiny_oracle: tools/gen_tiny_oracle.c tools/m3k_format.h | dirs
	$(CC) $(CFLAGS) $< -o $@ -lm

test-tiny-gen: $(BUILD_DIR)/gen_tiny_oracle
	./$(BUILD_DIR)/gen_tiny_oracle $(BUILD_DIR)/test_tiny.m3k $(BUILD_DIR)/golden_tiny.bin
	$(KYOGRE) check --target sysv_x64 -S $(STD_DIR) src/m3k_format.asm

dirs:
	@mkdir -p $(BUILD_DIR)

# Helper pattern: contract-verify and assemble standalone x86-64 ELF64 binary
define ky_build_x86
	@mkdir -p $(dir $(2))
	$(KYOGRE) check --target sysv_x64 --contracts -S $(STD_DIR) $(1)
	$(KYOGRE) build --target sysv_x64 -S $(STD_DIR) $(1) -o $(2)
	@chmod +x $(2)
endef

$(BUILD_DIR)/test_gpu_gate: tests/test_gpu_gate.asm src/gpu_dispatch.asm | dirs
	$(call ky_build_x86,$<,$@)

test-gpu-gate: $(BUILD_DIR)/test_gpu_gate
	./$(BUILD_DIR)/test_gpu_gate

$(BUILD_DIR)/gpu_test_rt.o: tests/gpu_test_rt.asm src/gpu_dispatch.asm src/shaders/matmul.asm src/shaders/ops.asm src/shaders/attn.asm | dirs
	$(KYOGRE) check --target sysv_x64 --emit obj --contracts -S $(STD_DIR) $<
	$(KYOGRE) build --target sysv_x64 --emit obj -S $(STD_DIR) $< -o $@

$(BUILD_DIR)/test_matmul_gpu: tests/test_matmul_gpu.c $(BUILD_DIR)/gpu_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_matmul_gpu.c $(BUILD_DIR)/gpu_test_rt.o -o $@ -lm

test-matmul: $(BUILD_DIR)/test_matmul_gpu
	./$(BUILD_DIR)/test_matmul_gpu

$(BUILD_DIR)/test_ops_attn_gpu: tests/test_ops_attn_gpu.c $(BUILD_DIR)/gpu_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_ops_attn_gpu.c $(BUILD_DIR)/gpu_test_rt.o -o $@ -lm

test-ops-attn: $(BUILD_DIR)/test_ops_attn_gpu
	./$(BUILD_DIR)/test_ops_attn_gpu

check: dirs
	@echo "Kyogre toolchain: $(KYOGRE)"
	@test -x $(KYOGRE)

$(BUILD_DIR)/tok_test_rt.o: tests/tok_test_rt.asm src/tokenizer.asm src/m3k_format.asm | dirs
	$(KYOGRE) check --target sysv_x64 --emit obj --contracts -S $(STD_DIR) $<
	$(KYOGRE) build --target sysv_x64 --emit obj -S $(STD_DIR) $< -o $@

$(BUILD_DIR)/test_tokenizer: tests/test_tokenizer.c $(BUILD_DIR)/tok_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_tokenizer.c $(BUILD_DIR)/tok_test_rt.o -o $@

test-tokenizer: $(BUILD_DIR)/test_tokenizer
	@if [ -f models/molmo3-8b.m3t ]; then ./$(BUILD_DIR)/test_tokenizer models/molmo3-8b.m3t; else echo "SKIP test-tokenizer (no models/molmo3-8b.m3t)"; fi

$(BUILD_DIR)/img_test_rt.o: tests/img_test_rt.asm src/image_prep.asm src/jpeg.asm | dirs
	$(KYOGRE) check --target sysv_x64 --emit obj --contracts -S $(STD_DIR) $<
	$(KYOGRE) build --target sysv_x64 --emit obj -S $(STD_DIR) $< -o $@

$(BUILD_DIR)/test_image_prep: tests/test_image_prep.c $(BUILD_DIR)/img_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_image_prep.c $(BUILD_DIR)/img_test_rt.o -o $@ -lm

test-image-prep: $(BUILD_DIR)/test_image_prep
	./$(BUILD_DIR)/test_image_prep

$(BUILD_DIR)/engine_test_rt.o: tests/engine_test_rt.asm src/engine.asm src/gpu_dispatch.asm src/m3k_format.asm src/shaders/matmul.asm src/shaders/ops.asm src/shaders/attn.asm | dirs
	$(KYOGRE) check --target sysv_x64 --emit obj --contracts -S $(STD_DIR) $<
	$(KYOGRE) build --target sysv_x64 --emit obj -S $(STD_DIR) $< -o $@

$(BUILD_DIR)/test_tiny_e2e: tests/test_tiny_e2e.c $(BUILD_DIR)/engine_test_rt.o | dirs
	$(CC) $(CFLAGS) tests/test_tiny_e2e.c $(BUILD_DIR)/engine_test_rt.o -o $@ -lm

test-tiny-e2e: test-tiny-gen $(BUILD_DIR)/test_tiny_e2e
	./$(BUILD_DIR)/test_tiny_e2e

test-server: $(BUILD_DIR)/molmo3_server test-tiny-gen
	python3 tests/test_server.py

test: check test-gpu-gate test-matmul test-ops-attn test-tiny-gen test-tokenizer test-image-prep test-tiny-e2e test-server

clean:
	rm -rf $(BUILD_DIR)
