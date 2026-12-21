// src/image_decode.asm — Unified Bare-Metal Multi-Format Image Decoder (Sapphire std/image/)
// Supports PNG (1/2/4/8/16-bit, indexed, gray, interlaced), JPEG (baseline SOF0 + progressive SOF2 + EXIF),
// WebP (VP8 lossy + VP8L lossless + alpha), BMP, GIF, QOI, TIFF, PNM/PPM/PGM/PAM, and TGA.
// Zero libc, zero ImageMagick, zero hidden allocations.
// Dependencies: std/image/* (emitted once via emit_once; dead encoders stripped by `sapphire build --prune`).

import "std/mem.asm" as mem
import "std/compress/deflate.asm" as deflate
import "std/compress/lzw.asm" as lzw
import "std/compress/packbits.asm" as packbits
import "std/parse/riff.asm" as riff
import "std/parse/tiff_ifd.asm" as tif
import "std/image/jpeg_core.asm" as gjpeg
import "std/image/types.asm" as it
import "std/image/pixel.asm" as px
import "std/image/vp8.asm" as vp8
import "std/image/png.asm" as ipng
import "std/image/jpeg.asm" as ijpg
import "std/image/webp.asm" as iwebp
import "std/image/bmp.asm" as ibmp
import "std/image/gif.asm" as igif
import "std/image/qoi.asm" as iqoi
import "std/image/tiff.asm" as itiff
import "std/image/pnm.asm" as ipnm
import "std/image/tga.asm" as itga

// Maximum safe image dimension (decompression-bomb ceiling; 8192x8192x4 = 256 MiB, bounded by dst_cap too)
M3_IMG_MAX_DIM = 8192

if_arch x86_64

// ============================================================================
// Machine-Checkable Contracts
// ============================================================================

// m3_decode_image_rgba(rdi=src, rsi=src_len, rdx=dst_rgba, rcx=dst_cap, r8=scratch, r9=scratch_cap)
//   -> (rax=width_or_0, rdx=height)
// Probes PNG, JPEG (baseline & progressive), WebP, GIF, BMP, QOI, TIFF, PNM, and TGA,
// enforces header bounds (w, h <= 8192, w*h*4 <= dst_cap, scratch_needed <= scratch_cap),
// and decodes to tightly packed RGBA8 with EXIF orientation applied.
contract m3_decode_image_rgba
	inputs    rdi, rsi, rdx, rcx, r8, r9
	outputs   rax, rdx
	clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
	stack_net 0
end

// ============================================================================
// Implementation & Emitted Codec Regions
// ============================================================================

region rodata, align=16
	emit_once deflate.rodata
end

region text, align=16

m3_decode_image_rgba:
	frame save rbx, r12, r13, r14, r15, locals(info: it.ImageInfo, desc: it.DecodeDesc, dst_cap: u64, scr_cap: u64, codec_idx: u32), align 16
		test rdi, rdi
		jz .fail
		test rsi, rsi
		jz .fail
		test rdx, rdx
		jz .fail
		test rcx, rcx
		jz .fail
		test r8, r8
		jz .fail
		test r9, r9
		jz .fail

		mov r12, rdi                // src
		mov r13, rsi                // src_len
		mov r14, rdx                // dst_rgba
		mov [rsp + frame.dst_cap], rcx
		mov r15, r8                 // scratch
		mov [rsp + frame.scr_cap], r9

		// Zero ImageInfo & DecodeDesc
		lea rdi, [rsp + frame.info]
		mov esi, it.ImageInfo.SIZE
		call mem.zero
		lea rdi, [rsp + frame.desc]
		mov esi, it.DecodeDesc.SIZE
		call mem.zero

		// Probe codecs in strict magic-signature order (TGA last because TGA has no fixed header magic)
		// 1: PNG
		mov rdi, r12
		mov rsi, r13
		call ipng.probe
		test eax, eax
		jnz .is_png

		// 2: JPEG (baseline SOF0 & progressive SOF2)
		mov rdi, r12
		mov rsi, r13
		call ijpg.probe
		test eax, eax
		jnz .is_jpeg

		// 3: WebP (VP8 & VP8L)
		mov rdi, r12
		mov rsi, r13
		call iwebp.probe
		test eax, eax
		jnz .is_webp

		// 4: GIF
		mov rdi, r12
		mov rsi, r13
		call igif.probe
		test eax, eax
		jnz .is_gif

		// 5: BMP
		mov rdi, r12
		mov rsi, r13
		call ibmp.probe
		test eax, eax
		jnz .is_bmp

		// 6: QOI
		mov rdi, r12
		mov rsi, r13
		call iqoi.probe
		test eax, eax
		jnz .is_qoi

		// 7: TIFF
		mov rdi, r12
		mov rsi, r13
		call itiff.probe
		test eax, eax
		jnz .is_tiff

		// 8: PNM / PPM / PGM / PAM
		mov rdi, r12
		mov rsi, r13
		call ipnm.probe
		test eax, eax
		jnz .is_pnm

		// 9: TGA (fallback heuristic probe last)
		mov rdi, r12
		mov rsi, r13
		call itga.probe
		test eax, eax
		jz .fail
		mov dword [rsp + frame.codec_idx], 9
		mov rdi, r12
		mov rsi, r13
		lea rdx, [rsp + frame.info]
		call itga.decode_header
		jmp .check_hdr

	.is_png:
		mov dword [rsp + frame.codec_idx], 1
		mov rdi, r12
		mov rsi, r13
		lea rdx, [rsp + frame.info]
		call ipng.decode_header
		jmp .check_hdr

	.is_jpeg:
		mov dword [rsp + frame.codec_idx], 2
		mov rdi, r12
		mov rsi, r13
		lea rdx, [rsp + frame.info]
		call ijpg.decode_header
		jmp .check_hdr

	.is_webp:
		mov dword [rsp + frame.codec_idx], 3
		mov rdi, r12
		mov rsi, r13
		lea rdx, [rsp + frame.info]
		call iwebp.decode_header
		jmp .check_hdr

	.is_gif:
		mov dword [rsp + frame.codec_idx], 4
		mov rdi, r12
		mov rsi, r13
		lea rdx, [rsp + frame.info]
		call igif.decode_header
		jmp .check_hdr

	.is_bmp:
		mov dword [rsp + frame.codec_idx], 5
		mov rdi, r12
		mov rsi, r13
		lea rdx, [rsp + frame.info]
		call ibmp.decode_header
		jmp .check_hdr

	.is_qoi:
		mov dword [rsp + frame.codec_idx], 6
		mov rdi, r12
		mov rsi, r13
		lea rdx, [rsp + frame.info]
		call iqoi.decode_header
		jmp .check_hdr

	.is_tiff:
		mov dword [rsp + frame.codec_idx], 7
		mov rdi, r12
		mov rsi, r13
		lea rdx, [rsp + frame.info]
		call itiff.decode_header
		jmp .check_hdr

	.is_pnm:
		mov dword [rsp + frame.codec_idx], 8
		mov rdi, r12
		mov rsi, r13
		lea rdx, [rsp + frame.info]
		call ipnm.decode_header

	.check_hdr:
		test eax, eax
		jnz .fail

		// Validate dimensions & decompression-bomb bounds before full decode
		mov eax, [rsp + frame.info + it.ImageInfo.width]
		mov edx, [rsp + frame.info + it.ImageInfo.height]
		test eax, eax
		jz .fail
		test edx, edx
		jz .fail
		cmp eax, M3_IMG_MAX_DIM
		ja .fail
		cmp edx, M3_IMG_MAX_DIM
		ja .fail
		// Check w * h * 4 <= dst_cap (w, h <= 8192 so w*h*4 fits safely in u64 without overflow)
		mov rcx, rax
		imul rcx, rdx
		shl rcx, 2
		cmp rcx, [rsp + frame.dst_cap]
		ja .fail
		// Check scratch_needed <= scr_cap
		mov rcx, [rsp + frame.info + it.ImageInfo.scratch_needed]
		cmp rcx, [rsp + frame.scr_cap]
		ja .fail

		// Populate DecodeDesc (RGBA8 + automatic EXIF orientation)
		mov [rsp + frame.desc + it.DecodeDesc.src], r12
		mov [rsp + frame.desc + it.DecodeDesc.src_len], r13
		mov [rsp + frame.desc + it.DecodeDesc.dst], r14
		mov rax, [rsp + frame.dst_cap]
		mov [rsp + frame.desc + it.DecodeDesc.dst_capacity], rax
		mov [rsp + frame.desc + it.DecodeDesc.scratch_ptr], r15
		mov rax, [rsp + frame.scr_cap]
		mov [rsp + frame.desc + it.DecodeDesc.scratch_len], rax
		lea rax, [rsp + frame.info]
		mov [rsp + frame.desc + it.DecodeDesc.info_out], rax
		mov dword [rsp + frame.desc + it.DecodeDesc.desired_format], it.FMT_RGBA8
		mov dword [rsp + frame.desc + it.DecodeDesc.flags], it.DEC_FLAG_APPLY_ORIENT

		// Dispatch to matched codec decoder
		lea rdi, [rsp + frame.desc]
		mov ebx, [rsp + frame.codec_idx]
		cmp ebx, 1
		je .dec_png
		cmp ebx, 2
		je .dec_jpeg
		cmp ebx, 3
		je .dec_webp
		cmp ebx, 4
		je .dec_gif
		cmp ebx, 5
		je .dec_bmp
		cmp ebx, 6
		je .dec_qoi
		cmp ebx, 7
		je .dec_tiff
		cmp ebx, 8
		je .dec_pnm
		call itga.decode
		jmp .check_dec

	.dec_png:
		call ipng.decode
		jmp .check_dec
	.dec_jpeg:
		call ijpg.decode
		jmp .check_dec
	.dec_webp:
		call iwebp.decode
		jmp .check_dec
	.dec_gif:
		call igif.decode
		jmp .check_dec
	.dec_bmp:
		call ibmp.decode
		jmp .check_dec
	.dec_qoi:
		call iqoi.decode
		jmp .check_dec
	.dec_tiff:
		call itiff.decode
		jmp .check_dec
	.dec_pnm:
		call ipnm.decode

	.check_dec:
		test eax, eax
		jnz .fail
		// Return final post-orientation dimensions from info_out
		mov eax, [rsp + frame.info + it.ImageInfo.width]
		mov edx, [rsp + frame.info + it.ImageInfo.height]
		test eax, eax
		jz .fail
		test edx, edx
		jz .fail
		jmp .done

	.fail:
		xor eax, eax
		xor edx, edx
	.done:
	end
	ret

	emit_once deflate.text
	emit_once lzw.text
	emit_once packbits.text
	emit_once riff.text
	emit_once tif.text
	emit_once gjpeg.text
	emit_once px.text
	emit_once vp8.text
	emit_once ipng.text
	emit_once ijpg.text
	emit_once iwebp.text
	emit_once ibmp.text
	emit_once igif.text
	emit_once iqoi.text
	emit_once itiff.text
	emit_once ipnm.text
	emit_once itga.text
end
end
