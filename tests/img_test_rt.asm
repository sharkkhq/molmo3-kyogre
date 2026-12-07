// tests/img_test_rt.asm — ELF64 Object Bridge to Test Bare-Metal src/image_prep.asm + std/gfx/png.asm
bits 64

import "std/mem.asm" as mem
import "std/enc/codec.asm" as codec
import "std/compress/deflate.asm" as deflate
import "std/gfx/png.asm" as png
import "molmo3/image_prep.asm" as imgp
import "molmo3/jpeg.asm" as jpg

export k_b64_decode, function
export k_png_decode, function
export k_jpg_decode, function
export k_m3_select_tiling, function
export k_m3_preprocess_rgba, function
export k_m3_emit_image_tokens, function
export k_m3_point_to_pixels, function

region text, alloc, exec, align=16
k_b64_decode:           jmp codec.base64_decode
k_png_decode:           jmp png.png_decode
k_jpg_decode:           jmp jpg.jpg_decode
k_m3_select_tiling:     jmp imgp.m3_select_tiling
k_m3_preprocess_rgba:   jmp imgp.m3_preprocess_rgba
k_m3_emit_image_tokens: jmp imgp.m3_emit_image_tokens
k_m3_point_to_pixels:   jmp imgp.m3_point_to_pixels

emit mem.text
emit codec.text
emit deflate.text
emit png.text
emit imgp.text
emit jpg.text
end

region rodata, alloc, align=16
emit codec.rodata
emit deflate.rodata
emit png.rodata
emit imgp.rodata
emit jpg.rodata
end
