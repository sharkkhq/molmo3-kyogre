// tests/img_test_rt.asm — ELF64 Object Bridge to Test Bare-Metal src/image_prep.asm + src/image_decode.asm (std/image/)
bits 64

import "std/mem.asm" as mem
import "std/enc/codec.asm" as codec
import "molmo3/image_prep.asm" as imgp
import "molmo3/image_decode.asm" as imgdec

export k_b64_decode, function
export k_img_decode_rgba, function
export k_m3_select_tiling, function
export k_m3_preprocess_rgba, function
export k_m3_emit_image_tokens, function
export k_m3_point_to_pixels, function

region text, alloc, exec, align=16
k_b64_decode:           jmp codec.base64_decode
k_img_decode_rgba:      jmp imgdec.m3_decode_image_rgba
k_m3_select_tiling:     jmp imgp.m3_select_tiling
k_m3_preprocess_rgba:   jmp imgp.m3_preprocess_rgba
k_m3_emit_image_tokens: jmp imgp.m3_emit_image_tokens
k_m3_point_to_pixels:   jmp imgp.m3_point_to_pixels

emit mem.text
emit codec.text
emit imgp.text
emit imgdec.text
end

region rodata, alloc, align=16
emit codec.rodata
emit imgp.rodata
emit imgdec.rodata
end
