// tests/engine_test_rt.asm — ELF64 Object Bridge to Test Bare-Metal src/engine.asm Live on RX 6700 XT
bits 64

import "std/mem.asm" as mem
import "std/os/linux.asm" as linux
import "std/gpu/amd/pm4.asm" as apm4
import "std/gpu/amd/compute.asm" as acs
import "std/gpu/drm/amdgpu_rt.asm" as amdgpu
import "molmo3/gpu_dispatch.asm" as gdisp
import "molmo3/engine.asm" as eng

export k_eng_init, function
export k_eng_destroy, function
export k_eng_encode_image, function
export k_eng_prefill, function
export k_eng_decode_step, function
export k_eng_read_vram, function

region text, alloc, exec, align=16
k_eng_init:         jmp eng.m3_engine_init
k_eng_destroy:      jmp eng.m3_engine_destroy
k_eng_encode_image: jmp eng.m3_engine_encode_image
k_eng_prefill:      jmp eng.m3_engine_prefill
k_eng_decode_step:  jmp eng.m3_engine_decode_step
k_eng_read_vram:    jmp eng.m3_engine_read_vram

emit mem.text
emit linux.text
emit apm4.text
emit acs.text
emit amdgpu.text
emit gdisp.text
emit eng.text
end

region rodata, alloc, align=256
emit eng.rodata
end
