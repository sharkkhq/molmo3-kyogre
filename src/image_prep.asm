// src/image_prep.asm — Bare-Metal Zero-Libc Molmo3 Image Preprocessor (x86-64)
// Implements:
//   - Bilinear resize (align_corners=False, matching torchvision.transforms.Resize)
//   - Exact Molmo3 select_tiling(h, w, max_crops=8)
//   - Exact Molmo3 image_layout (global 378x378 crop + overlapping 378x378 high-res crops,
//     2x2 token_pooling with -1 edge padding, 3D (t, h, w) patch_pos_ids)
//   - Patchify + SigLIP normalization (u8/255 * 2 - 1) + 588->640 zero-padding for F16_W32 GEMM
//   - Exact Molmo3 image special-token ID emission (<low_res_im_start> ... <im_col> ... <im_end>)
//
// Dependencies: std/mem.asm (0 bytes emitted on import).
// All routines contract-verified by `kyogre check --target sysv_x64 --contracts`.

import "std/mem.asm" as mem

if_arch x86
    bits 64
end

M3_CROP_SIZE   = 378
M3_PATCH_SIZE  = 14
M3_GRID        = 27
M3_N_PATCHES   = 729                // 27 * 27
M3_MARGIN_L    = 4
M3_MARGIN_R    = 4
M3_MARGIN_PX   = 112                // 14 * (4 + 4)
M3_WINDOW      = 266                // (27 - 8) * 14
M3_POOL        = 2
M3_N_GLOBAL    = 14                 // ceil(27 / 2)
M3_MAX_CROPS   = 8
M3_MAX_TOTAL_CROPS = 9              // 1 global + 8 high-res
M3_PATCH_DIM   = 588                // 14 * 14 * 3
M3_PATCH_PAD   = 640                // padded to multiple of 64 for gemm_f16_tiled

// Layout descriptor populated by m3_image_layout (48 bytes)
struct M3ImageLayout, layout=c
    tile_h:          u32            // +0  high-res crop rows (1..8)
    tile_w:          u32            // +4  high-res crop cols (1..8)
    n_crops:         u32            // +8  1 + tile_h * tile_w (2..9)
    resized_h:       u32            // +12 tile_h * 266 + 112
    resized_w:       u32            // +16 tile_w * 266 + 112
    map_h:           u32            // +20 resized_h / 14
    map_w:           u32            // +24 resized_w / 14
    grid_h:          u32            // +28 ceil(map_h / 2)
    grid_w:          u32            // +32 ceil(map_w / 2)
    n_global_tokens: u32            // +36 196 (14*14)
    n_high_tokens:   u32            // +40 grid_h * grid_w
    n_total_tokens:  u32            // +44 196 + grid_h * grid_w
end
assert M3ImageLayout.SIZE == 48

// Parameters for m3_preprocess_rgba (64 bytes)
struct M3PrepParams, layout=c
    rgba:            u64            // +0   const u8* RGBA8 input image
    width:           u32            // +8   input width
    height:          u32            // +12  input height
    max_crops:       u32            // +16  default 8
    _pad0:           u32            // +20
    out_pixels_f32:  u64            // +24  f32[n_crops * 729 * 640] (caller-owned, ~16.8 MiB max)
    out_pooling:     u64            // +32  i32[n_total_tokens * 4]
    out_pos_ids:     u64            // +40  i32[n_crops * 729 * 3]
    scratch_rgb:     u64            // +48  u8* scratch >= 16 MiB (holds resized RGBA + mapping)
    out_layout:      u64            // +56  M3ImageLayout*
end
assert M3PrepParams.SIZE == 64

if_arch x86_64

// ============================================================================
// Machine-Checkable Contracts
// ============================================================================

// m3_select_tiling(edi=height, esi=width, edx=max_crops) -> (eax=tile_h, edx=tile_w)
contract m3_select_tiling
    inputs    rdi, rsi, rdx
    outputs   rax, rdx
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 48
    stack_net 0
end

// m3_resize_rgba_bilinear(rdi=src_rgba, esi=in_w, edx=in_h, rcx=dst_rgba, r8d=out_w, r9d=out_h)
contract m3_resize_rgba_bilinear
    inputs    rdi, rsi, rdx, rcx, r8, r9
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm11, flags
    stack_max 144
    stack_net 0
end

// m3_preprocess_rgba(rdi=const M3PrepParams*) -> rax=1 ok / 0 fail
contract m3_preprocess_rgba
    inputs    rdi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm11, flags
    stack_max 256
    stack_net 0
end

// m3_emit_image_tokens(rdi=const M3ImageLayout*, rsi=const u32* special_ids[6], rdx=u32* out, rcx=cap) -> rax=n_tokens or -1
// special_ids = [low_start_id, img_low_id, img_end_id, img_start_id, img_patch_id, img_col_id]
contract m3_emit_image_tokens
    inputs    rdi, rsi, rdx, rcx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 32
    stack_net 0
end

// m3_point_to_pixels(rdi=const M3ImageLayout*, esi=img_w, edx=img_h, ecx=local_patch, r8d=subpatch, r9d=loc) -> (rax=x_px or -1, rdx=y_px)
contract m3_point_to_pixels
    inputs    rdi, rsi, rdx, rcx, r8, r9
    outputs   rax, rdx
    clobbers  rax, rcx, rdx, r8..r11, xmm0..xmm3, flags
    stack_max 0
    stack_net 0
end

// ============================================================================
// Implementation
// ============================================================================

region rodata, align=16
c_half:      dword 0x3f000000       // 0.5f
c_one:       dword 0x3f800000       // 1.0f
c_zero:      dword 0x00000000       // 0.0f
c_255:       dword 0x437f0000       // 255.0f
c_big:       dword 0x4e6e6b28       // 1e9f
c_neg1:      dword 0xbf800000       // -1.0f
c_2_255:     dword 0x3c008081       // 2.0f / 255.0f = 0.0078431377f
end

region text, align=16

// Exact port of processing_molmo3.py:select_tiling(h - 112, w - 112, 266, max_crops)
m3_select_tiling:
    frame save rbx, r12, r13, r14, r15, align 16
        mov r12d, edi               // height
        mov r13d, esi               // width
        mov r14d, edx               // max_crops
        test r14d, r14d
        jnz .mc_ok
        mov r14d, M3_MAX_CROPS
    .mc_ok:
        sub r12d, M3_MARGIN_PX      // eh = h - 112 (signed!)
        sub r13d, M3_MARGIN_PX      // ew = w - 112 (signed!)
        // If eh <= 0 or ew <= 0 -> (1, 1) trivially satisfies scale >= 1
        cmp r12d, 0
        jle .ret_1x1
        cmp r13d, 0
        jle .ret_1x1

        cvtsi2ss xmm6, r12d         // (float)eh
        cvtsi2ss xmm7, r13d         // (float)ew

        // Track best >= 1.0 (smallest scale) AND best < 1.0 (largest scale)
        // Iterate total = 1..max_crops, then ti = 1..total where total % ti == 0 -> exact (ti*tj, ti) order!
        movss xmm4, [rel c_big]     // best_ge_scale = 1e9
        xorps xmm5, xmm5            // best_lt_scale = 0.0
        xor r8d, r8d                // best_ge_ti (0 = none found)
        xor r9d, r9d                // best_ge_tj
        mov r10d, 1                 // best_lt_ti
        mov r11d, 1                 // best_lt_tj

        mov ebx, 1                  // prod = 1..max_crops
    .prod_lp:
        cmp ebx, r14d
        ja .pick
        mov ecx, 1                  // ti = 1..prod
    .ti_lp:
        cmp ecx, ebx
        ja .prod_next
        // Check if prod % ti == 0 -> tj = prod / ti
        mov eax, ebx
        xor edx, edx
        div ecx
        test edx, edx
        jnz .ti_next
        mov r15d, eax               // tj = prod / ti

        // sh = (ti * 266) / eh, sw = (tj * 266) / ew, scale = min(sh, sw)
        imul eax, ecx, M3_WINDOW
        cvtsi2ss xmm0, eax
        divss xmm0, xmm6
        imul eax, r15d, M3_WINDOW
        cvtsi2ss xmm1, eax
        divss xmm1, xmm7
        minss xmm0, xmm1

        movss xmm2, [rel c_one]
        ucomiss xmm0, xmm2
        jb .is_lt
        // scale >= 1.0: pick strictly smaller (preserves earliest (ti*tj, ti) tie-break!)
        ucomiss xmm0, xmm4
        jae .ti_next
        movss xmm4, xmm0
        mov r8d, ecx
        mov r9d, r15d
        jmp .ti_next
    .is_lt:
        // scale < 1.0: pick strictly larger
        ucomiss xmm0, xmm5
        jbe .ti_next
        movss xmm5, xmm0
        mov r10d, ecx
        mov r11d, r15d
    .ti_next:
        inc ecx
        jmp .ti_lp
    .prod_next:
        inc ebx
        jmp .prod_lp

    .pick:
        test r8d, r8d
        jnz .use_ge
        mov eax, r10d
        mov edx, r11d
        jmp .done
    .use_ge:
        mov eax, r8d
        mov edx, r9d
        jmp .done
    .ret_1x1:
        mov eax, 1
        mov edx, 1
    .done:
    end
    ret

// Bilinear RGBA8 -> RGBA8 resize (align_corners=False)
// m3_resize_rgba_bilinear(rdi=src, esi=in_w, edx=in_h, rcx=dst, r8d=out_w, r9d=out_h)
m3_resize_rgba_bilinear:
    frame save rbx, r12, r13, r14, r15, locals(src: u64, dst: u64, in_w: u32, in_h: u32, out_w: u32, out_h: u32, scale_x: u32, scale_y: u32, y0: u32, y1: u32, fy: u32, omfy: u32), align 16
        mov [rsp + frame.src], rdi
        mov [rsp + frame.in_w], esi
        mov [rsp + frame.in_h], edx
        mov [rsp + frame.dst], rcx
        mov [rsp + frame.out_w], r8d
        mov [rsp + frame.out_h], r9d

        cvtsi2ss xmm0, esi
        cvtsi2ss xmm1, r8d
        divss xmm0, xmm1
        movss [rsp + frame.scale_x], xmm0

        cvtsi2ss xmm0, edx
        cvtsi2ss xmm1, r9d
        divss xmm0, xmm1
        movss [rsp + frame.scale_y], xmm0

        xor r12d, r12d              // oy = 0..out_h-1
    .y_lp:
        cmp r12d, [rsp + frame.out_h]
        jae .done

        // sy = clamp((oy + 0.5) * scale_y - 0.5, 0, in_h - 1)
        cvtsi2ss xmm0, r12d
        addss xmm0, [rel c_half]
        mulss xmm0, [rsp + frame.scale_y]
        subss xmm0, [rel c_half]
        maxss xmm0, [rel c_zero]
        mov eax, [rsp + frame.in_h]
        dec eax
        cvtsi2ss xmm1, eax
        minss xmm0, xmm1
        cvttss2si ebx, xmm0         // y0 = floor(sy) (non-negative!)
        cvtsi2ss xmm2, ebx
        subss xmm0, xmm2            // fy = sy - y0
        movss xmm3, [rel c_one]
        subss xmm3, xmm0            // 1 - fy
        mov [rsp + frame.y0], ebx
        movss [rsp + frame.fy], xmm0
        movss [rsp + frame.omfy], xmm3
        lea ecx, [ebx + 1]
        cmp ecx, eax
        jbe .y1_ok
        mov ecx, eax
    .y1_ok:
        mov [rsp + frame.y1], ecx

        // Precompute src row pointers: r14 = src + y0*in_w*4, r15 = src + y1*in_w*4
        mov eax, [rsp + frame.in_w]
        imul rax, rbx
        shl rax, 2
        add rax, [rsp + frame.src]
        mov r14, rax

        mov eax, [rsp + frame.in_w]
        imul rax, rcx
        shl rax, 2
        add rax, [rsp + frame.src]
        mov r15, rax

        // dst row pointer in r13
        mov eax, [rsp + frame.out_w]
        imul rax, r12
        shl rax, 2
        add rax, [rsp + frame.dst]
        mov r13, rax

        movss xmm8, [rsp + frame.scale_x]
        movss xmm9, [rsp + frame.fy]
        movss xmm10, [rsp + frame.omfy]
        mov r11d, [rsp + frame.in_w]
        dec r11d
        cvtsi2ss xmm11, r11d        // (float)(in_w - 1)

        xor ebx, ebx                // ox = 0..out_w-1
    .x_lp:
        cmp ebx, [rsp + frame.out_w]
        jae .y_next

        cvtsi2ss xmm0, ebx
        addss xmm0, [rel c_half]
        mulss xmm0, xmm8
        subss xmm0, [rel c_half]
        maxss xmm0, [rel c_zero]
        minss xmm0, xmm11
        cvttss2si r8d, xmm0         // x0
        cvtsi2ss xmm1, r8d
        subss xmm0, xmm1            // fx
        movss xmm2, [rel c_one]
        subss xmm2, xmm0            // 1 - fx
        lea r9d, [r8d + 1]
        cmp r9d, r11d
        jbe .x1_ok
        mov r9d, r11d
    .x1_ok:
        // Weights: w00 = omfy*omfx, w01 = omfy*fx, w10 = fy*omfx, w11 = fy*fx
        movss xmm3, xmm10
        mulss xmm3, xmm2            // w00
        movss xmm4, xmm10
        mulss xmm4, xmm0            // w01
        movss xmm5, xmm9
        mulss xmm5, xmm2            // w10
        movss xmm6, xmm9
        mulss xmm6, xmm0            // w11

        // 3 RGB channels (RGBA stride 4)
        shl r8, 2
        shl r9, 2
        lea r10, [r13 + rbx * 4]
        xor ecx, ecx
    .ch_lp:
        cmp ecx, 3
        jae .ch_done
        movzx eax, byte [r14 + r8]
        cvtsi2ss xmm0, eax
        mulss xmm0, xmm3
        movzx eax, byte [r14 + r9]
        cvtsi2ss xmm1, eax
        mulss xmm1, xmm4
        addss xmm0, xmm1
        movzx eax, byte [r15 + r8]
        cvtsi2ss xmm1, eax
        mulss xmm1, xmm5
        addss xmm0, xmm1
        movzx eax, byte [r15 + r9]
        cvtsi2ss xmm1, eax
        mulss xmm1, xmm6
        addss xmm0, xmm1
        maxss xmm0, [rel c_zero]
        minss xmm0, [rel c_255]
        cvttss2si eax, xmm0
        mov [r10 + rcx], al
        inc r8
        inc r9
        inc ecx
        jmp .ch_lp
    .ch_done:
        mov byte [r10 + 3], 255
        inc ebx
        jmp .x_lp

    .y_next:
        inc r12d
        jmp .y_lp
    .done:
    end
    ret

// Full Molmo3 RGBA8 preprocessing pipeline:
//   1. select_tiling -> populate M3ImageLayout
//   2. resize global (378x378) + high-res (resized_w x resized_h) into scratch_rgb
//   3. patchify + SigLIP normalize + 588->640 zero-pad all crops into out_pixels_f32
//   4. build exact mapping, 2x2 token_pooling, and (t, h, w) patch_pos_ids
m3_preprocess_rgba:
    frame save rbx, r12, r13, r14, r15, locals(p: u64, lay: u64, global_rgba: u64, hires_rgba: u64, map_buf: u64, ci: u32, cj: u32, crop_idx: u32, _p0: u32), align 16
        test rdi, rdi
        jz .fail
        mov [rsp + frame.p], rdi
        mov r12, [rdi + M3PrepParams.out_layout]
        test r12, r12
        jz .fail
        mov [rsp + frame.lay], r12

        // 1. Select tiling
        mov edi, [rdi + M3PrepParams.height]
        mov rbx, [rsp + frame.p]
        mov esi, [rbx + M3PrepParams.width]
        mov edx, [rbx + M3PrepParams.max_crops]
        call m3_select_tiling
        // eax = tile_h, edx = tile_w
        mov [r12 + M3ImageLayout.tile_h], eax
        mov [r12 + M3ImageLayout.tile_w], edx
        mov ecx, eax
        imul ecx, edx
        inc ecx
        mov [r12 + M3ImageLayout.n_crops], ecx

        imul r8d, eax, M3_WINDOW
        add r8d, M3_MARGIN_PX
        mov [r12 + M3ImageLayout.resized_h], r8d
        imul r9d, edx, M3_WINDOW
        add r9d, M3_MARGIN_PX
        mov [r12 + M3ImageLayout.resized_w], r9d

        // map_h = tile_h * 19 + 8, map_w = tile_w * 19 + 8
        imul r10d, eax, 19
        add r10d, 8
        mov [r12 + M3ImageLayout.map_h], r10d
        imul r11d, edx, 19
        add r11d, 8
        mov [r12 + M3ImageLayout.map_w], r11d

        // grid_h = (map_h + 1) >> 1, grid_w = (map_w + 1) >> 1
        lea ecx, [r10d + 1]
        shr ecx, 1
        mov [r12 + M3ImageLayout.grid_h], ecx
        lea esi, [r11d + 1]
        shr esi, 1
        mov [r12 + M3ImageLayout.grid_w], esi

        mov dword [r12 + M3ImageLayout.n_global_tokens], 196
        imul ecx, esi
        mov [r12 + M3ImageLayout.n_high_tokens], ecx
        add ecx, 196
        mov [r12 + M3ImageLayout.n_total_tokens], ecx

        // Partition scratch_rgb:
        //   global_rgba @ +0           (378*378*4 = 571,536 B -> align 64K = 589,824 B)
        //   map_buf     @ +589,824     (up to 160*160*4 = 102,400 B -> align 64K = 131,072 B)
        //   hires_rgba  @ +720,896     (up to 2240*2240*4 = ~20 MiB? Max 8 crops -> max area = 8*378*378*4 ~ 4.6 MiB!)
        mov rbx, [rsp + frame.p]
        mov rax, [rbx + M3PrepParams.scratch_rgb]
        mov [rsp + frame.global_rgba], rax
        lea rcx, [rax + 589824]
        mov [rsp + frame.map_buf], rcx
        lea rdx, [rax + 720896]
        mov [rsp + frame.hires_rgba], rdx

        // 2a. Resize global crop (378 x 378)
        mov rdi, [rbx + M3PrepParams.rgba]
        mov esi, [rbx + M3PrepParams.width]
        mov edx, [rbx + M3PrepParams.height]
        mov rcx, [rsp + frame.global_rgba]
        mov r8d, M3_CROP_SIZE
        mov r9d, M3_CROP_SIZE
        call m3_resize_rgba_bilinear

        // 2b. Resize high-res canvas (resized_w x resized_h)
        mov rbx, [rsp + frame.p]
        mov rdi, [rbx + M3PrepParams.rgba]
        mov esi, [rbx + M3PrepParams.width]
        mov edx, [rbx + M3PrepParams.height]
        mov rcx, [rsp + frame.hires_rgba]
        mov r8d, [r12 + M3ImageLayout.resized_w]
        mov r9d, [r12 + M3ImageLayout.resized_h]
        call m3_resize_rgba_bilinear

        // 3. Patchify all crops into out_pixels_f32 [n_crops, 729, 640]
        // Zero entire out_pixels_f32 first so padding [588..639] is guaranteed 0.0f
        mov rdi, [rbx + M3PrepParams.out_pixels_f32]
        mov esi, [r12 + M3ImageLayout.n_crops]
        imul rsi, M3_N_PATCHES * M3_PATCH_PAD * 4
        call mem.zero

        // Patchify crop 0 (global_rgba, stride = 378 * 4)
        movss xmm6, [rel c_2_255]
        movss xmm7, [rel c_neg1]
        mov r13, [rbx + M3PrepParams.out_pixels_f32]    // dst f32* for crop 0
        mov r14, [rsp + frame.global_rgba]
        mov r15d, M3_CROP_SIZE * 4                      // row byte stride
        xor r8d, r8d                                    // py = 0..26
    .g_py:
        cmp r8d, M3_GRID
        jae .hires_crops
        xor r9d, r9d                                    // px = 0..26
    .g_px:
        cmp r9d, M3_GRID
        jae .g_py_next
        // dst_patch = r13 + (py*27 + px) * 640 * 4
        imul eax, r8d, M3_GRID
        add eax, r9d
        imul rax, M3_PATCH_PAD * 4
        lea rdi, [r13 + rax]
        xor r10d, r10d                                  // dy = 0..13
    .g_dy:
        cmp r10d, M3_PATCH_SIZE
        jae .g_px_next
        imul eax, r8d, M3_PATCH_SIZE
        add eax, r10d
        imul rax, r15
        imul edx, r9d, M3_PATCH_SIZE * 4
        add rax, rdx
        lea rsi, [r14 + rax]                            // src row inside global_rgba
        xor r11d, r11d                                  // dx = 0..13
    .g_dx:
        cmp r11d, M3_PATCH_SIZE
        jae .g_dy_next
        movzx eax, byte [rsi + r11 * 4 + 0]
        cvtsi2ss xmm0, eax
        mulss xmm0, xmm6
        addss xmm0, xmm7
        movss [rdi + 0], xmm0
        movzx eax, byte [rsi + r11 * 4 + 1]
        cvtsi2ss xmm0, eax
        mulss xmm0, xmm6
        addss xmm0, xmm7
        movss [rdi + 4], xmm0
        movzx eax, byte [rsi + r11 * 4 + 2]
        cvtsi2ss xmm0, eax
        mulss xmm0, xmm6
        addss xmm0, xmm7
        movss [rdi + 8], xmm0
        add rdi, 12
        inc r11d
        jmp .g_dx
    .g_dy_next:
        inc r10d
        jmp .g_dy
    .g_px_next:
        inc r9d
        jmp .g_px
    .g_py_next:
        inc r8d
        jmp .g_py

        // Patchify high-res crops (ci = 0..tile_h-1, cj = 0..tile_w-1, crop_idx = 1..)
    .hires_crops:
        mov dword [rsp + frame.crop_idx], 1
        mov dword [rsp + frame.ci], 0
    .hc_i:
        mov eax, [rsp + frame.ci]
        cmp eax, [r12 + M3ImageLayout.tile_h]
        jae .build_layout
        mov dword [rsp + frame.cj], 0
    .hc_j:
        mov eax, [rsp + frame.cj]
        cmp eax, [r12 + M3ImageLayout.tile_w]
        jae .hc_i_next

        mov eax, [rsp + frame.crop_idx]
        imul rax, M3_N_PATCHES * M3_PATCH_PAD * 4
        mov rbx, [rsp + frame.p]
        mov r13, [rbx + M3PrepParams.out_pixels_f32]
        add r13, rax                                    // crop dst base

        mov r15d, [r12 + M3ImageLayout.resized_w]
        shl r15d, 2                                     // hires row byte stride
        // Crop top-left pixel in hires_rgba: (ci * 266, cj * 266)
        imul eax, [rsp + frame.ci], M3_WINDOW
        imul rax, r15
        imul edx, [rsp + frame.cj], M3_WINDOW * 4
        add rax, rdx
        mov r14, [rsp + frame.hires_rgba]
        add r14, rax

        xor r8d, r8d
    .h_py:
        cmp r8d, M3_GRID
        jae .hc_j_next
        xor r9d, r9d
    .h_px:
        cmp r9d, M3_GRID
        jae .h_py_next
        imul eax, r8d, M3_GRID
        add eax, r9d
        imul rax, M3_PATCH_PAD * 4
        lea rdi, [r13 + rax]
        xor r10d, r10d
    .h_dy:
        cmp r10d, M3_PATCH_SIZE
        jae .h_px_next
        imul eax, r8d, M3_PATCH_SIZE
        add eax, r10d
        imul rax, r15
        imul edx, r9d, M3_PATCH_SIZE * 4
        add rax, rdx
        lea rsi, [r14 + rax]
        xor r11d, r11d
    .h_dx:
        cmp r11d, M3_PATCH_SIZE
        jae .h_dy_next
        movzx eax, byte [rsi + r11 * 4 + 0]
        cvtsi2ss xmm0, eax
        mulss xmm0, xmm6
        addss xmm0, xmm7
        movss [rdi + 0], xmm0
        movzx eax, byte [rsi + r11 * 4 + 1]
        cvtsi2ss xmm0, eax
        mulss xmm0, xmm6
        addss xmm0, xmm7
        movss [rdi + 4], xmm0
        movzx eax, byte [rsi + r11 * 4 + 2]
        cvtsi2ss xmm0, eax
        mulss xmm0, xmm6
        addss xmm0, xmm7
        movss [rdi + 8], xmm0
        add rdi, 12
        inc r11d
        jmp .h_dx
    .h_dy_next:
        inc r10d
        jmp .h_dy
    .h_px_next:
        inc r9d
        jmp .h_px
    .h_py_next:
        inc r8d
        jmp .h_py

    .hc_j_next:
        inc dword [rsp + frame.crop_idx]
        inc dword [rsp + frame.cj]
        jmp .hc_j
    .hc_i_next:
        inc dword [rsp + frame.ci]
        jmp .hc_i

        // 4. Build mapping[map_h, map_w], patch_pos_ids[n_crops, 729, 3], and token_pooling[n_total_tokens, 4]
    .build_layout:
        // 4a. Zero patch_pos_ids and fill global crop (c=0): pos[0, r*27+c] = (0, r, c)
        mov rbx, [rsp + frame.p]
        mov rdi, [rbx + M3PrepParams.out_pos_ids]
        mov esi, [r12 + M3ImageLayout.n_crops]
        imul rsi, M3_N_PATCHES * 12
        call mem.zero

        mov r13, [rbx + M3PrepParams.out_pos_ids]
        xor r8d, r8d
    .gp_r:
        cmp r8d, M3_GRID
        jae .build_map
        xor r9d, r9d
    .gp_c:
        cmp r9d, M3_GRID
        jae .gp_r_next
        imul eax, r8d, M3_GRID
        add eax, r9d
        imul rax, 12
        mov dword [r13 + rax + 0], 0
        mov [r13 + rax + 4], r8d
        mov [r13 + rax + 8], r9d
        inc r9d
        jmp .gp_c
    .gp_r_next:
        inc r8d
        jmp .gp_r

        // 4b. Fill mapping[map_h, map_w] in exact crop order:
        // For each crop (ci, cj), valid r in [r0..r1), c in [c0..c1):
        //   my = (ci * 19) + r  (when ci==0, r starts at 0; when ci>0, r starts at 4 -> my = ci*19 + 4 + (r-4) = ci*19 + r!)
        //   WAIT: CHECK THAT ALGEBRA!
        //   ci=0: r in [0..23) (or [0..27) if tile_h==1) -> my = 0 + r!
        //   ci=1: r in [4..23) (or [4..27) if tile_h==2) -> first valid row is my=23 = 1*19 + 4 = ci*19 + r!!
        //   ci=k: my = k*19 + r ALWAYS!! That identity is 100% exact!
    .build_map:
        mov r14, [rsp + frame.map_buf]                  // i32[map_h * map_w]
        mov r15d, [r12 + M3ImageLayout.map_w]
        mov dword [rsp + frame.crop_idx], 1
        mov dword [rsp + frame.ci], 0
    .bm_i:
        mov eax, [rsp + frame.ci]
        cmp eax, [r12 + M3ImageLayout.tile_h]
        jae .build_pool
        mov dword [rsp + frame.cj], 0
    .bm_j:
        mov eax, [rsp + frame.cj]
        cmp eax, [r12 + M3ImageLayout.tile_w]
        jae .bm_i_next

        // r0 = (ci > 0) ? 4 : 0; r1 = (ci < tile_h - 1) ? 23 : 27
        xor r8d, r8d
        cmp dword [rsp + frame.ci], 0
        je .r0_ok
        mov r8d, M3_MARGIN_L
    .r0_ok:
        mov r9d, M3_GRID
        mov eax, [r12 + M3ImageLayout.tile_h]
        dec eax
        cmp [rsp + frame.ci], eax
        jae .r1_ok
        mov r9d, M3_GRID - M3_MARGIN_R
    .r1_ok:
        // c0 = (cj > 0) ? 4 : 0; c1 = (cj < tile_w - 1) ? 23 : 27
        xor r10d, r10d
        cmp dword [rsp + frame.cj], 0
        je .c0_ok
        mov r10d, M3_MARGIN_L
    .c0_ok:
        mov r11d, M3_GRID
        mov eax, [r12 + M3ImageLayout.tile_w]
        dec eax
        cmp [rsp + frame.cj], eax
        jae .c1_ok
        mov r11d, M3_GRID - M3_MARGIN_R
    .c1_ok:

        // Loop r = r0..r1-1, c = c0..c1-1
        mov ecx, r8d
    .bm_r:
        cmp ecx, r9d
        jae .bm_j_next
        mov edx, r10d
    .bm_c:
        cmp edx, r11d
        jae .bm_r_next
        // flat_patch = crop_idx * 729 + r * 27 + c
        imul eax, [rsp + frame.crop_idx], M3_N_PATCHES
        imul esi, ecx, M3_GRID
        add eax, esi
        add eax, edx
        // my = ci * 19 + r, mx = cj * 19 + c
        imul esi, [rsp + frame.ci], 19
        add esi, ecx
        imul edi, [rsp + frame.cj], 19
        add edi, edx
        // mapping[my * map_w + mx] = flat_patch
        mov ebx, esi
        imul ebx, r15d
        add ebx, edi
        mov [r14 + rbx * 4], eax
        // patch_pos_ids[flat_patch] = (1, my, mx)
        imul rbx, rax, 12
        mov dword [r13 + rbx + 0], 1
        mov [r13 + rbx + 4], esi
        mov [r13 + rbx + 8], edi
        inc edx
        jmp .bm_c
    .bm_r_next:
        inc ecx
        jmp .bm_r
    .bm_j_next:
        inc dword [rsp + frame.crop_idx]
        inc dword [rsp + frame.cj]
        jmp .bm_j
    .bm_i_next:
        inc dword [rsp + frame.ci]
        jmp .bm_i

        // 4c. Build token_pooling:
        // First 196 global tokens: 2x2 windows over 27x27 (pad_top=0, pad_bot=1, pad_left=0, pad_right=1)
    .build_pool:
        mov rbx, [rsp + frame.p]
        mov r13, [rbx + M3PrepParams.out_pooling]       // i32* cursor
        xor r8d, r8d                                    // gy = 0..13
    .pg_y:
        cmp r8d, M3_N_GLOBAL
        jae .pool_hires
        xor r9d, r9d                                    // gx = 0..13
    .pg_x:
        cmp r9d, M3_N_GLOBAL
        jae .pg_y_next
        xor r10d, r10d                                  // dy = 0..1
    .pg_dy:
        cmp r10d, 2
        jae .pg_x_next
        xor r11d, r11d                                  // dx = 0..1
    .pg_dx:
        cmp r11d, 2
        jae .pg_dy_next
        lea eax, [r8d * 2 + r10d]
        lea ecx, [r9d * 2 + r11d]
        cmp eax, M3_GRID
        jae .pg_pad
        cmp ecx, M3_GRID
        jae .pg_pad
        imul eax, M3_GRID
        add eax, ecx
        mov [r13], eax
        jmp .pg_st
    .pg_pad:
        mov dword [r13], -1
    .pg_st:
        add r13, 4
        inc r11d
        jmp .pg_dx
    .pg_dy_next:
        inc r10d
        jmp .pg_dy
    .pg_x_next:
        inc r9d
        jmp .pg_x
    .pg_y_next:
        inc r8d
        jmp .pg_y

        // High-res tokens: 2x2 windows over mapping[map_h, map_w]
        // Note: h_pad = (-map_h) & 1 -> h_pad // 2 == 0 ALWAYS for pool=2!
        // So padding is ALWAYS at bottom/right edge (r >= map_h or c >= map_w -> -1)!
    .pool_hires:
        mov r14, [rsp + frame.map_buf]
        mov r15d, [r12 + M3ImageLayout.map_w]
        mov esi, [r12 + M3ImageLayout.map_h]
        xor r8d, r8d                                    // gy = 0..grid_h-1
    .ph_y:
        cmp r8d, [r12 + M3ImageLayout.grid_h]
        jae .ok
        xor r9d, r9d                                    // gx = 0..grid_w-1
    .ph_x:
        cmp r9d, [r12 + M3ImageLayout.grid_w]
        jae .ph_y_next
        xor r10d, r10d
    .ph_dy:
        cmp r10d, 2
        jae .ph_x_next
        xor r11d, r11d
    .ph_dx:
        cmp r11d, 2
        jae .ph_dy_next
        lea eax, [r8d * 2 + r10d]
        lea ecx, [r9d * 2 + r11d]
        cmp eax, esi
        jae .ph_pad
        cmp ecx, r15d
        jae .ph_pad
        imul eax, r15d
        add eax, ecx
        mov eax, [r14 + rax * 4]
        mov [r13], eax
        jmp .ph_st
    .ph_pad:
        mov dword [r13], -1
    .ph_st:
        add r13, 4
        inc r11d
        jmp .ph_dx
    .ph_dy_next:
        inc r10d
        jmp .ph_dy
    .ph_x_next:
        inc r9d
        jmp .ph_x
    .ph_y_next:
        inc r8d
        jmp .ph_y

    .ok:
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// Emit exact Molmo3 image token sequence:
//   <low_res_im_start> + <im_low>*196 + <im_end>
// + <im_start> + (<im_patch>*grid_w + <im_col>)*grid_h + <im_end>
// special_ids[6] = [low_start_id, img_low_id, img_end_id, img_start_id, img_patch_id, img_col_id]
m3_emit_image_tokens:
    frame save rbx, align 16
        // Compute total length = 1 + 196 + 1 + 1 + (grid_w + 1) * grid_h + 1 = 200 + (grid_w + 1) * grid_h
        mov r8d, [rdi + M3ImageLayout.grid_h]
        mov r9d, [rdi + M3ImageLayout.grid_w]
        lea eax, [r9d + 1]
        imul eax, r8d
        add eax, 200
        cmp rax, rcx
        ja .fail

        xor r10, r10                // write idx
        mov ebx, [rsi + 0]          // low_start_id
        mov [rdx + r10 * 4], ebx
        inc r10

        mov ebx, [rsi + 4]          // img_low_id
        mov ecx, 196
    .low_lp:
        mov [rdx + r10 * 4], ebx
        inc r10
        dec ecx
        jnz .low_lp

        mov ebx, [rsi + 8]          // img_end_id
        mov [rdx + r10 * 4], ebx
        inc r10

        mov ebx, [rsi + 12]         // img_start_id
        mov [rdx + r10 * 4], ebx
        inc r10

        xor r11d, r11d              // y = 0..grid_h-1
    .row_lp:
        cmp r11d, r8d
        jae .row_done
        mov ebx, [rsi + 16]         // img_patch_id
        mov ecx, r9d
    .col_lp:
        mov [rdx + r10 * 4], ebx
        inc r10
        dec ecx
        jnz .col_lp
        mov ebx, [rsi + 20]         // img_col_id
        mov [rdx + r10 * 4], ebx
        inc r10
        inc r11d
        jmp .row_lp
    .row_done:
        mov ebx, [rsi + 8]          // img_end_id
        mov [rdx + r10 * 4], ebx
        inc r10
        mov rax, r10
        jmp .done
    .fail:
        mov rax, -1
    .done:
    end
    ret

// Exact port of processing_molmo3.py:_point_to_pixels(triple, metadata) -> (rax=x_px or -1, rdx=y_px)
// Since pool=2 pads strictly on bottom/right (h_pad//2 == 0), high-res token hi = local_patch - n_global_tokens
// maps directly to (gy, gx) = divmod(hi, grid_w), patch (y, x) = (2*gy + sub//2, 2*gx + sub%2),
// and loc in 0..15 maps to dx = (loc//4 + 0.5)/4, dy = (loc%4 + 0.5)/4!
m3_point_to_pixels:
    mov r10d, edx                   // save img_h
    cmp ecx, [rdi + M3ImageLayout.n_global_tokens]
    jb .invalid
    sub ecx, [rdi + M3ImageLayout.n_global_tokens]
    cmp ecx, [rdi + M3ImageLayout.n_high_tokens]
    jae .invalid
    cmp r8d, 4
    jae .invalid
    cmp r9d, 16
    jae .invalid
    mov r11d, [rdi + M3ImageLayout.grid_w]
    test r11d, r11d
    jz .invalid

    // (gy, gx) = divmod(hi, grid_w)
    mov eax, ecx
    xor edx, edx
    div r11d                        // eax = gy, edx = gx
    // y_patch = gy * 2 + (sub >> 1), x_patch = gx * 2 + (sub & 1)
    shl eax, 1
    mov ecx, r8d
    shr ecx, 1
    add eax, ecx                    // eax = y_patch
    shl edx, 1
    and r8d, 1
    add edx, r8d                    // edx = x_patch

    cmp eax, [rdi + M3ImageLayout.map_h]
    jae .invalid
    cmp edx, [rdi + M3ImageLayout.map_w]
    jae .invalid

    // x_px = round(((x_patch * 4 + (loc >> 2)) + 0.5) * img_w / (map_w * 4))
    shl edx, 2
    mov ecx, r9d
    shr ecx, 2
    add edx, ecx
    cvtsi2ss xmm0, edx
    addss xmm0, [rel c_half]
    cvtsi2ss xmm1, esi              // img_w
    mulss xmm0, xmm1
    mov ecx, [rdi + M3ImageLayout.map_w]
    shl ecx, 2
    cvtsi2ss xmm2, ecx
    divss xmm0, xmm2
    cvtss2si r8d, xmm0              // rounded x_px
    test r8d, r8d
    jns .x_lo
    xor r8d, r8d
.x_lo:
    cmp r8d, esi
    jb .x_hi
    lea r8d, [esi - 1]
.x_hi:

    // y_px = round(((y_patch * 4 + (loc & 3)) + 0.5) * img_h / (map_h * 4))
    shl eax, 2
    and r9d, 3
    add eax, r9d
    cvtsi2ss xmm0, eax
    addss xmm0, [rel c_half]
    cvtsi2ss xmm1, r10d             // img_h
    mulss xmm0, xmm1
    mov ecx, [rdi + M3ImageLayout.map_h]
    shl ecx, 2
    cvtsi2ss xmm2, ecx
    divss xmm0, xmm2
    cvtss2si edx, xmm0              // rounded y_px
    test edx, edx
    jns .y_lo
    xor edx, edx
.y_lo:
    cmp edx, r10d
    jb .y_hi
    lea edx, [r10d - 1]
.y_hi:
    mov eax, r8d
    ret

.invalid:
    mov rax, -1
    xor edx, edx
    ret

end
end
