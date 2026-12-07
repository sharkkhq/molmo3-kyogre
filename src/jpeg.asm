// src/jpeg.asm — Bare-Metal Zero-Libc Baseline JPEG (SOF0) Decoder (x86-64)
// Supports 8-bit Baseline DCT JPEGs: Grayscale (1-comp), YCbCr 4:4:4, 4:2:2, and 4:2:0,
// with DQT, DHT, DRI/RSTm restart markers, 0xFF00 byte stuffing, and exact separable IDCT.
// Outputs tightly-packed RGBA8 into caller-owned buffer. Zero libc, zero heap allocation.
// All routines contract-verified by `kyogre check --target sysv_x64 --contracts`.

import "std/mem.asm" as mem

if_arch x86
    bits 64
end

JPG_MAX_DIM = 4096

struct JpgInfo, layout=c
    width:    u32                   // +0
    height:   u32                   // +4
    ncomp:    u32                   // +8  1 or 3
    _pad:     u32                   // +12
end
assert JpgInfo.SIZE == 16

// Internal decoder state (~32 KiB, caller-owned scratch)
// Huffman table layout (1088 bytes each):
//   counts[16]:  u32[16]  @ +0   (code count for length 1..16)
//   maxcode[16]: i32[16]  @ +64  (max canonical code for length 1..16, -1 if none)
//   valptr[16]:  u32[16]  @ +128 (starting index in syms for length 1..16)
//   mincode[16]: i32[16]  @ +192 (min canonical code for length 1..16)
//   syms[256]:   u8[256]  @ +256 (symbol values)
//   Total = 512 bytes per table!
JPG_HTBL_SIZE = 512

struct JpgComp, layout=c
    id:      u8                     // +0
    hsamp:   u8                     // +1  1 or 2
    vsamp:   u8                     // +2  1 or 2
    qt_id:   u8                     // +3  0..3
    dc_tbl:  u8                     // +4  0..3
    ac_tbl:  u8                     // +5  0..3
    _pad:    u16                    // +6
    dc_pred: i32                    // +8
    _pad2:   u32                    // +12
end
assert JpgComp.SIZE == 16

struct JpgCtx, layout=c
    src:       u64                  // +0
    src_len:   u64                  // +8
    pos:       u64                  // +16  current byte offset in entropy stream
    bit_buf:   u32                  // +24  MSB-aligned bit reservoir
    bit_cnt:   u32                  // +28  valid bits in bit_buf
    width:     u32                  // +32
    height:    u32                  // +36
    ncomp:     u32                  // +40
    max_h:     u32                  // +44
    max_v:     u32                  // +48
    dri:       u32                  // +52  restart interval (0 = none)
    err:       u32                  // +56
    _pad0:     u32                  // +60
    comps:     JpgComp[4]           // +64  (64 B)
    qtabs:     u8[256]              // +128 (4 x 64 bytes)
    dc_htbl:   u8[2048]             // +384 (4 x 512 B)
    ac_htbl:   u8[2048]             // +2432 (4 x 512 B)
    // Workspace for one MCU (max 4 Y + 1 Cb + 1 Cr = 6 blocks of 64 u8s = 384 B)
    mcu_y:     u8[256]              // +4480 (16x16 luma block)
    mcu_cb:    u8[256]              // +4736 (upsampled 16x16 Cb)
    mcu_cr:    u8[256]              // +4992 (upsampled 16x16 Cr)
    blk_coef:  i32[64]              // +5248 (256 B)
    blk_tmp:   u32[64]              // +5504 (256 B f32)
    blk_px:    u8[64]               // +5760 (64 B output 8x8 block)
end
assert JpgCtx.SIZE == 5824

if_arch x86_64

// ============================================================================
// Contracts
// ============================================================================

// jpg_decode(rdi=src, rsi=src_len, rdx=dst_rgba, rcx=dst_cap, r8=JpgInfo* out, r9=JpgCtx* scratch) -> rax=1 ok / 0 fail
contract jpg_decode
    inputs    rdi, rsi, rdx, rcx, r8, r9
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 384
    stack_net 0
end

contract _jpg_fill_bits
    inputs    rdi, esi
    outputs   none
    clobbers  rax, rcx, rdx, r8..r10, flags
    stack_max 0
    stack_net 0
end

contract _jpg_get_bits
    inputs    rdi, esi
    outputs   rax
    clobbers  rax, rcx, rdx, r8..r10, flags
    stack_max 16
    stack_net 0
end

contract _jpg_huff_decode
    inputs    rdi, rsi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, r8..r11, flags
    stack_max 32
    stack_net 0
end

contract _jpg_decode_block
    inputs    rdi, esi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 128
    stack_net 0
end

contract _jpg_idct8x8
    inputs    rdi, rsi, rdx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm5, flags
    stack_max 64
    stack_net 0
end

// ============================================================================
// Tables (Zigzag order + 8x8 Orthonormal IDCT Cosine Matrix)
// ============================================================================
region rodata, align=16

jpg_zigzag:
    byte  0,  1,  8, 16,  9,  2,  3, 10
    byte 17, 24, 32, 25, 18, 11,  4,  5
    byte 12, 19, 26, 33, 40, 48, 41, 34
    byte 27, 20, 13,  6,  7, 14, 21, 28
    byte 35, 42, 49, 56, 57, 50, 43, 36
    byte 29, 22, 15, 23, 30, 37, 44, 51
    byte 58, 59, 52, 45, 38, 31, 39, 46
    byte 53, 60, 61, 54, 47, 55, 62, 63
assert $ - jpg_zigzag == 64

// C[u][x] = alpha(u) * cos((2x + 1) * u * pi / 16) where alpha(0)=1/sqrt(8)=0.35355339, alpha(u>0)=0.5
// Stored row-major u=0..7, x=0..7 (64 f32s = 256 bytes)
jpg_idct_cos:
    // u=0: 0.35355339 (all 8)
    dword 0x3eb504f3, 0x3eb504f3, 0x3eb504f3, 0x3eb504f3, 0x3eb504f3, 0x3eb504f3, 0x3eb504f3, 0x3eb504f3
    // u=1: 0.5 * cos((2x+1)*pi/16) = [0.49039264, 0.41573481, 0.27778512, 0.09754516, -0.09754516, -0.27778512, -0.41573481, -0.49039264]
    dword 0x3efb14be, 0x3ed4db31, 0x3e8e39da, 0x3dc7c5c2, 0xbdc7c5c2, 0xbe8e39da, 0xbed4db31, 0xbefb14be
    // u=2: 0.5 * cos((2x+1)*2pi/16) = [0.46193977, 0.19134172, -0.19134172, -0.46193977, -0.46193977, -0.19134172, 0.19134172, 0.46193977]
    dword 0x3eec835e, 0x3e43ef15, 0xbe43ef15, 0xbeec835e, 0xbeec835e, 0xbe43ef15, 0x3e43ef15, 0x3eec835e
    // u=3: 0.5 * cos((2x+1)*3pi/16) = [0.41573481, -0.09754516, -0.49039264, -0.27778512, 0.27778512, 0.49039264, 0.09754516, -0.41573481]
    dword 0x3ed4db31, 0xbdc7c5c2, 0xbefb14be, 0xbe8e39da, 0x3e8e39da, 0x3efb14be, 0x3dc7c5c2, 0xbed4db31
    // u=4: 0.5 * cos((2x+1)*4pi/16) = [0.35355339, -0.35355339, -0.35355339, 0.35355339, 0.35355339, -0.35355339, -0.35355339, 0.35355339]
    dword 0x3eb504f3, 0xbeb504f3, 0xbeb504f3, 0x3eb504f3, 0x3eb504f3, 0xbeb504f3, 0xbeb504f3, 0x3eb504f3
    // u=5: 0.5 * cos((2x+1)*5pi/16) = [0.27778512, -0.49039264, 0.09754516, 0.41573481, -0.41573481, -0.09754516, 0.49039264, -0.27778512]
    dword 0x3e8e39da, 0xbefb14be, 0x3dc7c5c2, 0x3ed4db31, 0xbed4db31, 0xbdc7c5c2, 0x3efb14be, 0xbe8e39da
    // u=6: 0.5 * cos((2x+1)*6pi/16) = [0.19134172, -0.46193977, 0.46193977, -0.19134172, -0.19134172, 0.46193977, -0.46193977, 0.19134172]
    dword 0x3e43ef15, 0xbeec835e, 0x3eec835e, 0xbe43ef15, 0xbe43ef15, 0x3eec835e, 0xbeec835e, 0x3e43ef15
    // u=7: 0.5 * cos((2x+1)*7pi/16) = [0.09754516, -0.27778512, 0.41573481, -0.49039264, 0.49039264, -0.41573481, 0.27778512, -0.09754516]
    dword 0x3dc7c5c2, 0xbe8e39da, 0x3ed4db31, 0xbefb14be, 0x3efb14be, 0xbed4db31, 0x3e8e39da, 0xbdc7c5c2

jpg_c_128_5:    dword 0x43008000    // 128.5f (level shift + rounding)
jpg_c_0:        dword 0x00000000    // 0.0f
jpg_c_255:      dword 0x437f0000    // 255.0f
jpg_c_128:      dword 0x43000000    // 128.0f
jpg_c_0_5:      dword 0x3f000000    // 0.5f
jpg_c_1402:     dword 0x3fb374bc    //  1.402f
jpg_c_m0344:    dword 0xbeb020c5    // -0.344136f
jpg_c_m0714:    dword 0xbf36d1e1    // -0.714136f
jpg_c_1772:     dword 0x3fe2d0e5    //  1.772f
end

// ============================================================================
// Implementation
// ============================================================================
region text, align=16

// _jpg_fill_bits(rdi=JpgCtx*, esi=min_bits) — refills MSB-aligned bit_buf to >= esi bits (handles 0xFF00 stuffing)
_jpg_fill_bits:
    mov r8d, [rdi + JpgCtx.bit_cnt]
    mov r9d, [rdi + JpgCtx.bit_buf]
    mov r10, [rdi + JpgCtx.pos]
    mov rdx, [rdi + JpgCtx.src]
.lp:
    cmp r8d, esi
    jae .done
    cmp r10, [rdi + JpgCtx.src_len]
    jae .pad_zero
    movzx eax, byte [rdx + r10]
    inc r10
    cmp al, 0xFF
    jne .shift_in
    // Stuffed 0xFF: peek next byte
    cmp r10, [rdi + JpgCtx.src_len]
    jae .pad_zero
    movzx ecx, byte [rdx + r10]
    test ecx, ecx
    jz .ff00
    // Marker encountered inside entropy stream (e.g., EOI/RST): rewind before 0xFF and pad zeros
    dec r10
    jmp .pad_zero
.ff00:
    inc r10                         // consume stuffed 0x00, keep 0xFF in al
.shift_in:
    mov ecx, 24
    sub ecx, r8d
    shl eax, cl
    or r9d, eax
    add r8d, 8
    jmp .lp
.pad_zero:
    add r8d, 8
    cmp r8d, 24
    jbe .lp
.done:
    mov [rdi + JpgCtx.bit_cnt], r8d
    mov [rdi + JpgCtx.bit_buf], r9d
    mov [rdi + JpgCtx.pos], r10
    ret

// _jpg_get_bits(rdi=JpgCtx*, esi=nbits (0..16)) -> rax=unsigned bits
_jpg_get_bits:
    frame save align 16
        test esi, esi
        jz .ret0
        cmp [rdi + JpgCtx.bit_cnt], esi
        jae .have
        call _jpg_fill_bits
    .have:
        mov eax, [rdi + JpgCtx.bit_buf]
        mov ecx, 32
        sub ecx, esi
        shr eax, cl
        mov ecx, esi
        shl dword [rdi + JpgCtx.bit_buf], cl
        sub [rdi + JpgCtx.bit_cnt], esi
        jmp .done
    .ret0:
        xor eax, eax
    .done:
    end
    ret

// _jpg_huff_decode(rdi=JpgCtx*, rsi=const u8* htbl) -> rax=symbol (0..255) or -1
_jpg_huff_decode:
    frame save rbx, align 16
        mov rbx, rsi
        cmp dword [rdi + JpgCtx.bit_cnt], 16
        jae .have
        mov esi, 16
        call _jpg_fill_bits
    .have:
        mov r8d, [rdi + JpgCtx.bit_buf]
        xor r9d, r9d                // code = 0
        xor ecx, ecx                // len_idx = 0..15 (length = len_idx + 1)
    .lp:
        cmp ecx, 16
        jae .fail
        // Shift 1 bit from r8d MSB into r9d LSB
        shl r9d, 1
        mov eax, r8d
        shr eax, 31
        or r9d, eax
        shl r8d, 1
        mov r10d, [rbx + 64 + rcx * 4]  // maxcode[len_idx]
        cmp r9d, r10d
        jle .found
        inc ecx
        jmp .lp
    .found:
        // Consume (ecx + 1) bits
        inc ecx
        mov [rdi + JpgCtx.bit_buf], r8d
        sub [rdi + JpgCtx.bit_cnt], ecx
        dec ecx
        mov eax, [rbx + 128 + rcx * 4]  // valptr[len_idx]
        add eax, r9d
        sub eax, [rbx + 192 + rcx * 4]  // - mincode[len_idx]
        and eax, 255
        movzx eax, byte [rbx + 256 + rax]
        jmp .done
    .fail:
        mov rax, -1
    .done:
    end
    ret

// _jpg_idct8x8(rdi=const i32 coef[64], rsi=f32 tmp[64], rdx=u8 out[64])
// Exact separable 2D orthonormal IDCT: tmp[r][x] = sum_u coef[r][u]*C[u][x], out[y][x] = clamp(sum_v tmp[v][x]*C[v][y] + 128.5)
_jpg_idct8x8:
    frame save rbx, r12, r13, r14, r15, align 16
        mov r12, rdi                // coef i32[64]
        mov r13, rsi                // tmp  f32[64]
        mov r14, rdx                // out  u8[64]
        lea r15, [rel jpg_idct_cos]

        // Pass 1: 1D IDCT across rows (r=0..7, x=0..7)
        xor r8d, r8d                // r
    .p1_r:
        cmp r8d, 8
        jae .pass2
        xor r9d, r9d                // x
    .p1_x:
        cmp r9d, 8
        jae .p1_rn
        xorps xmm0, xmm0            // sum
        xor r10d, r10d              // u
    .p1_u:
        cmp r10d, 8
        jae .p1_st
        mov eax, r8d
        shl eax, 3
        add eax, r10d
        cvtsi2ss xmm1, dword [r12 + rax * 4]
        mov eax, r10d
        shl eax, 3
        add eax, r9d
        mulss xmm1, [r15 + rax * 4]
        addss xmm0, xmm1
        inc r10d
        jmp .p1_u
    .p1_st:
        mov eax, r8d
        shl eax, 3
        add eax, r9d
        movss [r13 + rax * 4], xmm0
        inc r9d
        jmp .p1_x
    .p1_rn:
        inc r8d
        jmp .p1_r

        // Pass 2: 1D IDCT down columns (y=0..7, x=0..7) + level-shift + clamp [0..255]
    .pass2:
        movss xmm3, [rel jpg_c_128_5]
        movss xmm4, [rel jpg_c_0]
        movss xmm5, [rel jpg_c_255]
        xor r8d, r8d                // y
    .p2_y:
        cmp r8d, 8
        jae .done
        xor r9d, r9d                // x
    .p2_x:
        cmp r9d, 8
        jae .p2_yn
        xorps xmm0, xmm0
        xor r10d, r10d              // v
    .p2_v:
        cmp r10d, 8
        jae .p2_st
        mov eax, r10d
        shl eax, 3
        add eax, r9d
        movss xmm1, [r13 + rax * 4]
        mov eax, r10d
        shl eax, 3
        add eax, r8d
        mulss xmm1, [r15 + rax * 4]
        addss xmm0, xmm1
        inc r10d
        jmp .p2_v
    .p2_st:
        addss xmm0, xmm3
        maxss xmm0, xmm4
        minss xmm0, xmm5
        cvttss2si eax, xmm0
        mov ecx, r8d
        shl ecx, 3
        add ecx, r9d
        mov [r14 + rcx], al
        inc r9d
        jmp .p2_x
    .p2_yn:
        inc r8d
        jmp .p2_y
    .done:
    end
    ret

// _jpg_decode_block(rdi=JpgCtx*, esi=comp_idx) -> rax=1 ok / 0 fail
// Decodes 1 8x8 DCT block for component comp_idx into ctx.blk_px[64].
_jpg_decode_block:
    frame save rbx, r12, r13, r14, r15, align 16
        mov rbx, rdi                // ctx
        mov r12d, esi               // comp_idx
        shl r12, 4                  // * JpgComp.SIZE (16)
        lea r13, [rbx + JpgCtx.comps + r12] // comp*

        // Zero blk_coef[64]
        lea rdi, [rbx + JpgCtx.blk_coef]
        mov esi, 256
        call mem.zero

        // Quant table pointer in r14
        movzx eax, byte [r13 + JpgComp.qt_id]
        and eax, 3
        shl eax, 6
        lea r14, [rbx + JpgCtx.qtabs + rax]

        // 1. Decode DC coefficient
        movzx eax, byte [r13 + JpgComp.dc_tbl]
        and eax, 3
        shl eax, 9                  // * 512
        lea rsi, [rbx + JpgCtx.dc_htbl + rax]
        mov rdi, rbx
        call _jpg_huff_decode
        test rax, rax
        js .fail
        mov r15d, eax               // s = category (0..11)
        xor eax, eax
        test r15d, r15d
        jz .dc_have
        mov rdi, rbx
        mov esi, r15d
        call _jpg_get_bits
        // JPEG sign extension: if val < (1 << (s-1)), val -= (1 << s) - 1
        mov ecx, r15d
        dec ecx
        mov edx, 1
        shl edx, cl
        cmp eax, edx
        jae .dc_have
        shl edx, 1
        dec edx
        sub eax, edx
    .dc_have:
        add eax, [r13 + JpgComp.dc_pred]
        mov [r13 + JpgComp.dc_pred], eax
        movzx edx, byte [r14 + 0]
        imul eax, edx
        mov [rbx + JpgCtx.blk_coef + 0], eax

        // 2. Decode AC coefficients k = 1..63
        movzx eax, byte [r13 + JpgComp.ac_tbl]
        and eax, 3
        shl eax, 9
        lea r12, [rbx + JpgCtx.ac_htbl + rax]   // ac htbl*
        mov r15d, 1                 // k = 1
    .ac_lp:
        cmp r15d, 64
        jae .do_idct
        mov rdi, rbx
        mov rsi, r12
        call _jpg_huff_decode
        test rax, rax
        js .fail
        test eax, eax
        jz .do_idct                 // EOB (0x00)
        mov ecx, eax
        shr ecx, 4                  // run (0..15)
        and eax, 15                 // size (0..10)
        test eax, eax
        jnz .ac_val
        cmp ecx, 15
        jne .do_idct                // ZRL = 0xF0 skips 16 zeros
        add r15d, 16
        jmp .ac_lp
    .ac_val:
        add r15d, ecx
        cmp r15d, 64
        jae .fail
        push rax
        mov rdi, rbx
        mov esi, eax
        call _jpg_get_bits
        pop r8                      // size
        mov ecx, r8d
        dec ecx
        mov edx, 1
        shl edx, cl
        cmp eax, edx
        jae .ac_store
        shl edx, 1
        dec edx
        sub eax, edx
    .ac_store:
        lea r9, [rel jpg_zigzag]
        movzx ecx, byte [r9 + r15]
        movzx edx, byte [r14 + r15]
        imul eax, edx
        mov [rbx + JpgCtx.blk_coef + rcx * 4], eax
        inc r15d
        jmp .ac_lp

    .do_idct:
        lea rdi, [rbx + JpgCtx.blk_coef]
        lea rsi, [rbx + JpgCtx.blk_tmp]
        lea rdx, [rbx + JpgCtx.blk_px]
        call _jpg_idct8x8
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// ============================================================================
// jpg_decode(rdi=src, rsi=src_len, rdx=dst_rgba, rcx=dst_cap, r8=JpgInfo* out, r9=JpgCtx* ctx) -> rax=1/0
// ============================================================================
jpg_decode:
    frame save rbx, r12, r13, r14, r15, locals(dst: u64, dst_cap: u64, info: u64, mcu_w: u32, mcu_h: u32, mcu_cols: u32, mcu_rows: u32, mx: u32, my: u32, mcu_cnt: u32, ci: u32, by: u32, bx: u32, _p: u32), align 16
        test rdi, rdi
        jz .fail
        test rdx, rdx
        jz .fail
        test r8, r8
        jz .fail
        test r9, r9
        jz .fail
        cmp rsi, 4
        jb .fail
        cmp word [rdi], 0xD8FF      // SOI marker FF D8
        jne .fail

        mov [rsp + frame.dst], rdx
        mov [rsp + frame.dst_cap], rcx
        mov [rsp + frame.info], r8
        mov rbx, r9                 // ctx

        // Zero JpgCtx and save src/src_len
        push rdi
        push rsi
        mov rdi, rbx
        mov esi, JpgCtx.SIZE
        call mem.zero
        pop rsi
        pop rdi
        mov [rbx + JpgCtx.src], rdi
        mov [rbx + JpgCtx.src_len], rsi

        // 1. Parse JPEG markers until SOS (0xFFDA)
        mov r12d, 2                 // cursor after SOI
    .m_lp:
        cmp r12, rsi
        jae .fail
        // Skip fill 0xFF bytes
    .m_ff:
        cmp r12, rsi
        jae .fail
        movzx eax, byte [rdi + r12]
        inc r12
        cmp al, 0xFF
        jne .m_ff
    .m_code:
        cmp r12, rsi
        jae .fail
        movzx eax, byte [rdi + r12]
        inc r12
        cmp al, 0xFF
        je .m_code
        test eax, eax
        jz .m_lp
        cmp al, 0xD9                // EOI before SOS -> fail
        je .fail

        // Read 16-bit BE segment length (includes the 2 length bytes)
        lea rcx, [r12 + 2]
        cmp rcx, rsi
        ja .fail
        movzx r13d, byte [rdi + r12]
        shl r13d, 8
        movzx ecx, byte [rdi + r12 + 1]
        or r13d, ecx                // seg_len
        cmp r13d, 2
        jb .fail
        lea r14, [r12 + r13]        // seg_end
        cmp r14, rsi
        ja .fail
        add r12, 2                  // seg_body start

        // Dispatch marker in al
        cmp al, 0xDB                // DQT
        je .m_dqt
        cmp al, 0xC4                // DHT
        je .m_dht
        cmp al, 0xC0                // SOF0 (Baseline DCT)
        je .m_sof0
        cmp al, 0xDD                // DRI
        je .m_dri
        cmp al, 0xDA                // SOS
        je .m_sos
        cmp al, 0xC2                // SOF2 (Progressive - unsupported)
        je .fail
        // Skip APPn / COM / other markers
        mov r12, r14
        jmp .m_lp

    .m_dri:
        cmp r13d, 4
        jb .fail
        movzx eax, byte [rdi + r12]
        shl eax, 8
        movzx ecx, byte [rdi + r12 + 1]
        or eax, ecx
        mov [rbx + JpgCtx.dri], eax
        mov r12, r14
        jmp .m_lp

    .m_dqt:
        cmp r12, r14
        jae .m_lp
        movzx eax, byte [rdi + r12]
        inc r12
        mov ecx, eax
        shr ecx, 4                  // precision (only 0 = 8-bit supported)
        test ecx, ecx
        jnz .fail
        and eax, 3                  // table id 0..3
        lea rcx, [r12 + 64]
        cmp rcx, r14
        ja .fail
        shl eax, 6
        lea r8, [rbx + JpgCtx.qtabs + rax]
        lea r9, [rdi + r12]
        xor ecx, ecx
    .dqt_cp:
        mov al, [r9 + rcx]
        mov [r8 + rcx], al
        inc ecx
        cmp ecx, 64
        jb .dqt_cp
        add r12, 64
        jmp .m_dqt

    .m_dht:
        cmp r12, r14
        jae .m_lp
        lea rcx, [r12 + 17]
        cmp rcx, r14
        ja .fail
        movzx eax, byte [rdi + r12]
        inc r12
        mov ecx, eax
        shr ecx, 4                  // class: 0=DC, 1=AC
        and eax, 3                  // id 0..3
        shl eax, 9                  // * 512
        lea r8, [rbx + JpgCtx.dc_htbl + rax]
        test ecx, ecx
        jz .dht_tbl_ok
        lea r8, [rbx + JpgCtx.ac_htbl + rax]
    .dht_tbl_ok:
        // Build canonical Huffman maxcode/mincode/valptr tables from 16 length counts
        lea r15, [rdi + r12]
        xor r9d, r9d                // total symbols
        xor r10d, r10d              // code = 0
        xor ecx, ecx                // i = 0..15
    .dht_cnt:
        movzx eax, byte [r15 + rcx]
        mov [r8 + rcx * 4], eax         // counts[i]
        mov [r8 + 128 + rcx * 4], r9d   // valptr[i]
        mov [r8 + 192 + rcx * 4], r10d  // mincode[i]
        test eax, eax
        jz .dht_empty
        lea r11d, [r10d + eax - 1]
        mov [r8 + 64 + rcx * 4], r11d   // maxcode[i]
        add r10d, eax
        add r9d, eax
        jmp .dht_shl
    .dht_empty:
        mov dword [r8 + 64 + rcx * 4], -1
    .dht_shl:
        shl r10d, 1
        inc ecx
        cmp ecx, 16
        jb .dht_cnt

        add r12, 16
        cmp r9d, 256
        ja .fail
        lea rcx, [r12 + r9]
        cmp rcx, r14
        ja .fail
        lea r15, [rdi + r12]
        xor ecx, ecx
    .dht_sym:
        cmp ecx, r9d
        jae .dht_nx
        mov al, [r15 + rcx]
        mov [r8 + 256 + rcx], al
        inc ecx
        jmp .dht_sym
    .dht_nx:
        add r12, r9
        jmp .m_dht

    .m_sof0:
        cmp byte [rdi + r12], 8     // 8-bit precision only
        jne .fail
        movzx eax, byte [rdi + r12 + 1]
        shl eax, 8
        movzx ecx, byte [rdi + r12 + 2]
        or eax, ecx
        mov [rbx + JpgCtx.height], eax
        movzx edx, byte [rdi + r12 + 3]
        shl edx, 8
        movzx ecx, byte [rdi + r12 + 4]
        or edx, ecx
        mov [rbx + JpgCtx.width], edx
        test eax, eax
        jz .fail
        test edx, edx
        jz .fail
        cmp eax, JPG_MAX_DIM
        ja .fail
        cmp edx, JPG_MAX_DIM
        ja .fail
        movzx r8d, byte [rdi + r12 + 5] // ncomp
        cmp r8d, 1
        je .nc_ok
        cmp r8d, 3
        jne .fail
    .nc_ok:
        mov [rbx + JpgCtx.ncomp], r8d
        mov dword [rbx + JpgCtx.max_h], 1
        mov dword [rbx + JpgCtx.max_v], 1
        add r12, 6
        xor ecx, ecx
    .sof_c:
        cmp ecx, r8d
        jae .sof_done
        mov r9d, ecx
        shl r9d, 4
        lea r10, [rbx + JpgCtx.comps + r9]
        mov al, [rdi + r12]
        mov [r10 + JpgComp.id], al
        movzx eax, byte [rdi + r12 + 1]
        mov edx, eax
        shr edx, 4                  // hsamp
        and eax, 15                 // vsamp
        cmp edx, 1
        jb .fail
        cmp edx, 2
        ja .fail
        cmp eax, 1
        jb .fail
        cmp eax, 2
        ja .fail
        mov [r10 + JpgComp.hsamp], dl
        mov [r10 + JpgComp.vsamp], al
        cmp edx, [rbx + JpgCtx.max_h]
        jbe .mh_ok
        mov [rbx + JpgCtx.max_h], edx
    .mh_ok:
        cmp eax, [rbx + JpgCtx.max_v]
        jbe .mv_ok
        mov [rbx + JpgCtx.max_v], eax
    .mv_ok:
        mov al, [rdi + r12 + 2]
        mov [r10 + JpgComp.qt_id], al
        add r12, 3
        inc ecx
        jmp .sof_c
    .sof_done:
        mov r12, r14
        jmp .m_lp

    .m_sos:
        cmp dword [rbx + JpgCtx.width], 0
        je .fail
        movzx r8d, byte [rdi + r12] // ns
        cmp r8d, [rbx + JpgCtx.ncomp]
        jne .fail
        inc r12
        xor ecx, ecx
    .sos_c:
        cmp ecx, r8d
        jae .sos_start
        mov al, [rdi + r12]         // comp id
        movzx edx, byte [rdi + r12 + 1] // (dc<<4)|ac
        // Match component by id
        xor r9d, r9d
    .sos_find:
        cmp r9d, r8d
        jae .fail
        mov r10d, r9d
        shl r10d, 4
        cmp al, [rbx + JpgCtx.comps + r10 + JpgComp.id]
        je .sos_set
        inc r9d
        jmp .sos_find
    .sos_set:
        mov r11d, edx
        shr r11d, 4
        mov [rbx + JpgCtx.comps + r10 + JpgComp.dc_tbl], r11b
        and edx, 15
        mov [rbx + JpgCtx.comps + r10 + JpgComp.ac_tbl], dl
        add r12, 2
        inc ecx
        jmp .sos_c

    .sos_start:
        // Check dst_cap >= width * height * 4
        mov eax, [rbx + JpgCtx.width]
        mov ecx, [rbx + JpgCtx.height]
        imul rax, rcx
        shl rax, 2
        cmp rax, [rsp + frame.dst_cap]
        ja .fail

        mov [rbx + JpgCtx.pos], r14 // entropy stream begins right after SOS header!
        mov dword [rbx + JpgCtx.bit_buf], 0
        mov dword [rbx + JpgCtx.bit_cnt], 0

        // MCU dimensions: mcu_w = max_h * 8, mcu_h = max_v * 8
        mov eax, [rbx + JpgCtx.max_h]
        shl eax, 3
        mov [rsp + frame.mcu_w], eax
        mov ecx, [rbx + JpgCtx.max_v]
        shl ecx, 3
        mov [rsp + frame.mcu_h], ecx

        // mcu_cols = (width + mcu_w - 1) / mcu_w, mcu_rows = (height + mcu_h - 1) / mcu_h
        mov r8d, [rbx + JpgCtx.width]
        lea r8d, [r8d + eax - 1]
        mov eax, r8d
        xor edx, edx
        div dword [rsp + frame.mcu_w]
        mov [rsp + frame.mcu_cols], eax

        mov r8d, [rbx + JpgCtx.height]
        add r8d, [rsp + frame.mcu_h]
        dec r8d
        mov eax, r8d
        xor edx, edx
        div dword [rsp + frame.mcu_h]
        mov [rsp + frame.mcu_rows], eax

        mov dword [rsp + frame.mcu_cnt], 0
        mov dword [rsp + frame.my], 0

        // 2. Decode MCU grid
    .my_lp:
        mov eax, [rsp + frame.my]
        cmp eax, [rsp + frame.mcu_rows]
        jae .decode_ok
        mov dword [rsp + frame.mx], 0
    .mx_lp:
        mov eax, [rsp + frame.mx]
        cmp eax, [rsp + frame.mcu_cols]
        jae .my_next

        // Handle DRI restart marker if mcu_cnt > 0 && dri > 0 && (mcu_cnt % dri) == 0
        mov ecx, [rbx + JpgCtx.dri]
        test ecx, ecx
        jz .no_rst
        mov eax, [rsp + frame.mcu_cnt]
        test eax, eax
        jz .no_rst
        xor edx, edx
        div ecx
        test edx, edx
        jnz .no_rst
        // Reset DC predictors & bit reservoir, skip 0xFF 0xD0..0xD7 marker
        mov dword [rbx + JpgCtx.comps + 0 + JpgComp.dc_pred], 0
        mov dword [rbx + JpgCtx.comps + 16 + JpgComp.dc_pred], 0
        mov dword [rbx + JpgCtx.comps + 32 + JpgComp.dc_pred], 0
        mov dword [rbx + JpgCtx.bit_buf], 0
        mov dword [rbx + JpgCtx.bit_cnt], 0
        mov r8, [rbx + JpgCtx.pos]
        mov r9, [rbx + JpgCtx.src]
        mov r10, [rbx + JpgCtx.src_len]
    .rst_sk:
        cmp r8, r10
        jae .no_rst
        cmp byte [r9 + r8], 0xFF
        jne .rst_inc
        lea r11, [r8 + 1]
        cmp r11, r10
        jae .no_rst
        movzx eax, byte [r9 + r11]
        cmp al, 0xD0
        jb .rst_inc
        cmp al, 0xD7
        ja .rst_inc
        add r8, 2
        mov [rbx + JpgCtx.pos], r8
        jmp .no_rst
    .rst_inc:
        inc r8
        jmp .rst_sk
    .no_rst:

        // Decode each component's hsamp * vsamp 8x8 blocks into mcu_y / mcu_cb / mcu_cr (upsampled to mcu_w x mcu_h!)
        mov dword [rsp + frame.ci], 0
    .c_lp:
        mov r12d, [rsp + frame.ci]
        cmp r12d, [rbx + JpgCtx.ncomp]
        jae .write_mcu
        mov r13d, r12d
        shl r13d, 4
        movzx r14d, byte [rbx + JpgCtx.comps + r13 + JpgComp.vsamp]
        movzx r15d, byte [rbx + JpgCtx.comps + r13 + JpgComp.hsamp]
        mov dword [rsp + frame.by], 0
    .by_lp:
        cmp [rsp + frame.by], r14d
        jae .c_next
        mov dword [rsp + frame.bx], 0
    .bx_lp:
        cmp [rsp + frame.bx], r15d
        jae .by_next
        mov rdi, rbx
        mov esi, [rsp + frame.ci]
        call _jpg_decode_block
        test rax, rax
        jz .fail

        // Copy / upsample 8x8 blk_px into mcu_y (ci=0), mcu_cb (ci=1), or mcu_cr (ci=2) (stride 16)
        lea r8, [rbx + JpgCtx.mcu_y]
        cmp dword [rsp + frame.ci], 0
        je .plane_ok
        lea r8, [rbx + JpgCtx.mcu_cb]
        cmp dword [rsp + frame.ci], 1
        je .plane_ok
        lea r8, [rbx + JpgCtx.mcu_cr]
    .plane_ok:
        // scale_x = max_h / hsamp (1 or 2), scale_y = max_v / vsamp (1 or 2)
        mov eax, [rbx + JpgCtx.max_h]
        xor edx, edx
        div r15d
        mov r9d, eax                // sx (1 or 2)
        mov eax, [rbx + JpgCtx.max_v]
        xor edx, edx
        div r14d
        mov r10d, eax               // sy (1 or 2)

        // Base pixel inside 16x16 MCU buffer: (by*8, bx*8)
        xor ecx, ecx                // y = 0..7
    .up_y:
        cmp ecx, 8
        jae .bx_next
        xor edx, edx                // x = 0..7
    .up_x:
        cmp edx, 8
        jae .up_yn
        mov eax, ecx
        shl eax, 3
        add eax, edx
        mov r11b, [rbx + JpgCtx.blk_px + rax]

        // dst_y0 = by*8 + y*sy, dst_x0 = bx*8 + x*sx
        mov eax, ecx
        imul eax, r10d
        mov edi, [rsp + frame.by]
        shl edi, 3
        add eax, edi                // dy
        shl eax, 4                  // dy * 16
        mov esi, edx
        imul esi, r9d
        mov edi, [rsp + frame.bx]
        shl edi, 3
        add esi, edi                // dx
        add eax, esi

        mov [r8 + rax], r11b
        cmp r9d, 2
        jne .up_chk_y
        mov [r8 + rax + 1], r11b
    .up_chk_y:
        cmp r10d, 2
        jne .up_xn
        mov [r8 + rax + 16], r11b
        cmp r9d, 2
        jne .up_xn
        mov [r8 + rax + 17], r11b
    .up_xn:
        inc edx
        jmp .up_x
    .up_yn:
        inc ecx
        jmp .up_y

    .bx_next:
        inc dword [rsp + frame.bx]
        jmp .bx_lp
    .by_next:
        inc dword [rsp + frame.by]
        jmp .by_lp
    .c_next:
        inc dword [rsp + frame.ci]
        jmp .c_lp

        // Convert decoded MCU (Y or YCbCr) -> RGBA8 into dst[py, px]
    .write_mcu:
        mov r12d, [rsp + frame.my]
        imul r12d, [rsp + frame.mcu_h]  // base py
        mov r13d, [rsp + frame.mx]
        imul r13d, [rsp + frame.mcu_w]  // base px
        movss xmm4, [rel jpg_c_0]
        movss xmm5, [rel jpg_c_255]
        movss xmm6, [rel jpg_c_128]
        movss xmm7, [rel jpg_c_0_5]

        xor r8d, r8d                    // ly = 0..mcu_h-1
    .wm_y:
        cmp r8d, [rsp + frame.mcu_h]
        jae .mx_next
        lea r9d, [r12d + r8d]
        cmp r9d, [rbx + JpgCtx.height]
        jae .mx_next
        // dst row pointer
        mov eax, [rbx + JpgCtx.width]
        imul rax, r9
        shl rax, 2
        add rax, [rsp + frame.dst]
        mov r14, rax

        xor r10d, r10d                  // lx = 0..mcu_w-1
    .wm_x:
        cmp r10d, [rsp + frame.mcu_w]
        jae .wm_yn
        lea r11d, [r13d + r10d]
        cmp r11d, [rbx + JpgCtx.width]
        jae .wm_yn

        mov eax, r8d
        shl eax, 4
        add eax, r10d
        movzx ecx, byte [rbx + JpgCtx.mcu_y + rax]
        cmp dword [rbx + JpgCtx.ncomp], 1
        jne .wm_ycbcr
        // Grayscale -> (Y, Y, Y, 255)
        mov [r14 + r11 * 4 + 0], cl
        mov [r14 + r11 * 4 + 1], cl
        mov [r14 + r11 * 4 + 2], cl
        mov byte [r14 + r11 * 4 + 3], 255
        jmp .wm_xn
    .wm_ycbcr:
        cvtsi2ss xmm0, ecx              // Y
        addss xmm0, xmm7                // Y + 0.5 for rounding
        movzx ecx, byte [rbx + JpgCtx.mcu_cb + rax]
        cvtsi2ss xmm1, ecx
        subss xmm1, xmm6                // Cb - 128
        movzx ecx, byte [rbx + JpgCtx.mcu_cr + rax]
        cvtsi2ss xmm2, ecx
        subss xmm2, xmm6                // Cr - 128

        // R = Y + 1.402 * Cr
        movss xmm3, xmm2
        mulss xmm3, [rel jpg_c_1402]
        addss xmm3, xmm0
        maxss xmm3, xmm4
        minss xmm3, xmm5
        cvttss2si eax, xmm3
        mov [r14 + r11 * 4 + 0], al

        // G = Y - 0.344136 * Cb - 0.714136 * Cr
        movss xmm3, xmm1
        mulss xmm3, [rel jpg_c_m0344]
        addss xmm3, xmm0
        mulss xmm2, [rel jpg_c_m0714]
        addss xmm3, xmm2
        maxss xmm3, xmm4
        minss xmm3, xmm5
        cvttss2si eax, xmm3
        mov [r14 + r11 * 4 + 1], al

        // B = Y + 1.772 * Cb
        mulss xmm1, [rel jpg_c_1772]
        addss xmm1, xmm0
        maxss xmm1, xmm4
        minss xmm1, xmm5
        cvttss2si eax, xmm1
        mov [r14 + r11 * 4 + 2], al
        mov byte [r14 + r11 * 4 + 3], 255
    .wm_xn:
        inc r10d
        jmp .wm_x
    .wm_yn:
        inc r8d
        jmp .wm_y

    .mx_next:
        inc dword [rsp + frame.mcu_cnt]
        inc dword [rsp + frame.mx]
        jmp .mx_lp
    .my_next:
        inc dword [rsp + frame.my]
        jmp .my_lp

    .decode_ok:
        mov r8, [rsp + frame.info]
        mov eax, [rbx + JpgCtx.width]
        mov [r8 + JpgInfo.width], eax
        mov eax, [rbx + JpgCtx.height]
        mov [r8 + JpgInfo.height], eax
        mov eax, [rbx + JpgCtx.ncomp]
        mov [r8 + JpgInfo.ncomp], eax
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

end
end
