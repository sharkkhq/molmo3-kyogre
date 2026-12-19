// src/molmo3_server.asm — Bare-Metal Zero-Libc Molmo3-8B OpenAI-Compatible HTTP/SSE Server
// Standalone x86-64 ELF64 executable (zero libc, zero Vulkan, zero ROCm, zero OpenSSL).
// Drives AMD Radeon RX 6700 XT directly via /dev/dri/renderD* and serves OpenCode V2
// at http://127.0.0.1:<port>/v1 (GET /health, GET /v1/models, POST /v1/chat/completions).
//
// Usage:
//   ./build/molmo3_server <model.m3k> <tokenizer.m3t> [port=8090]

bits 64
org 0x400000

import "std/elf64_exe.asm" as elf_exe
import "std/abi/linux.asm" as sys
import "std/mem.asm" as mem
import "std/fmt.asm" as fmt
import "std/parse.asm" as prs
import "std/json.asm" as json
import "std/enc/codec.asm" as codec
import "std/net/http.asm" as http
import "std/os/linux.asm" as linux
import "std/os/net_linux.asm" as net
import "std/gpu/types.asm" as gt
import "std/gpu/amd/pm4.asm" as apm4
import "std/gpu/amd/compute.asm" as acs
import "std/gpu/drm/amdgpu_rt.asm" as amdgpu
import "molmo3/m3k_format.asm" as m3k
import "molmo3/gpu_dispatch.asm" as gdisp
import "molmo3/tokenizer.asm" as tok
import "molmo3/image_prep.asm" as imgp
import "molmo3/image_decode.asm" as imgdec
import "molmo3/engine.asm" as eng

REQ_BUF_CAP     = 33554432          // 32 MiB HTTP request buffer (large base64 screenshots)
RAW_IMG_CAP     = 16777216          // 16 MiB decoded PNG bytes
RGBA_BUF_CAP    = 67108864          // 64 MiB RGBA8 (up to 4096x4096x4)
PNG_SCR_CAP     = 33554432          // 32 MiB PNG inflate scratch
PIXELS_CAP      = 20971520          // 20 MiB f32[9*729*640]
PREP_SCR_CAP    = 25165824          // 24 MiB image prep scratch
JSON_TOKS_CAP   = 65536             // 65,536 JSON DOM tokens (~1.5 MiB)
STR_SCR_CAP     = 16777216          // 16 MiB string unescape / base64 scratch
MAX_PROMPT_TOKS = 16384
MAX_GEN_CAP     = 2048

ehdr:
    emit elf_exe.wx(entry=_start, text_end=file_end, mem_end=bss_end)

// ============================================================================
// Contracts
// ============================================================================

contract log_str
    inputs    rdi, rsi
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 16
    stack_net 0
end

contract cstr_len
    inputs    rdi
    outputs   rax
    clobbers  rax, flags
    stack_max 0
    stack_net 0
end

contract alloc_anon
    inputs    rdi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 16
    stack_net 0
end

contract send_http_json
    inputs    rdi, esi, rdx, rcx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 288
    stack_net 0
end

contract utf8_complete_prefix
    inputs    rdi, rsi
    outputs   rax
    clobbers  rax, rcx, rdx, r8, flags
    stack_max 0
    stack_net 0
end

contract send_sse_delta
    inputs    rdi, rsi, rdx, rcx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 256
    stack_net 0
end

contract build_hybrid_mask
    inputs    rdi, esi, rdx
    outputs   none
    clobbers  rax, rcx, r8..r11, flags
    stack_max 0
    stack_net 0
end

contract append_text_tokens
    inputs    rdi, rsi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 256
    stack_net 0
end

contract append_one_tok
    inputs    edi
    outputs   rax
    clobbers  rax, rcx, rdx, flags
    stack_max 0
    stack_net 0
end

// format_point_xy(rdi=u8* dst, rsi=const M3ImageLayout*, edx=img_w, ecx=img_h, r8d=in_pt_list) -> rax=len
contract format_point_xy
    inputs    rdi, rsi, rdx, rcx, r8
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm3, flags
    stack_max 128
    stack_net 0
end

contract handle_chat_completions
    inputs    rdi, rsi, rdx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract handle_client
    inputs    rdi
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract _start
    outputs   none
    clobbers  rax, rbx, rcx, rdx, rsi, rdi, r8..r15, xmm0..xmm15, flags
    noreturn
end

// ============================================================================
// Implementation
// ============================================================================

align 16
log_str:
    frame save align 16
        mov rdx, rsi
        mov rsi, rdi
        mov edi, sys.STDOUT
        call linux.write_all
    end
    ret

cstr_len:
    xor eax, eax
.lp:
    cmp byte [rdi + rax], 0
    je .done
    inc rax
    jmp .lp
.done:
    ret

alloc_anon:
    frame save align 16
        mov esi, sys.PROT_READ | sys.PROT_WRITE
        call linux.mmap_anon
        cmp rax, -4096
        jb .ok
        xor eax, eax
    .ok:
    end
    ret

// send_http_json(rdi=fd, esi=status, rdx=body_ptr, rcx=body_len)
send_http_json:
    frame save rbx, r12, r13, r14, align 16
        mov rbx, rdi                // fd
        mov r12d, esi               // status
        mov r13, rdx                // body
        mov r14, rcx                // body_len

        mov rdi, [rel g_resp_buf]
        mov esi, 262144
        mov edx, r12d
        lea rcx, [rel str_ctype_json]
        mov r8, r13
        mov r9, r14
        call http.build_response
        test rax, rax
        js .done
        mov rdi, rbx
        mov rsi, [rel g_resp_buf]
        mov rdx, rax
        call net.send_all
    .done:
    end
    ret

// utf8_complete_prefix(rdi=const u8* buf, rsi=len) -> rax=longest complete UTF-8 prefix <= len
// Prevents splitting a multi-byte UTF-8 sequence across SSE JSON chunks!
utf8_complete_prefix:
    test rsi, rsi
    jz .ret0
    // Scan backward up to 3 bytes to find the start byte of the final character
    mov rcx, rsi
    dec rcx
    xor edx, edx                    // count of trailing continuation bytes (10xxxxxx)
.bk:
    movzx eax, byte [rdi + rcx]
    mov r8d, eax
    and r8d, 0xC0
    cmp r8d, 0x80
    jne .lead
    inc edx
    test rcx, rcx
    jz .ret_all                     // malformed leading cont bytes -> flush as-is
    dec rcx
    cmp edx, 3
    jb .bk
    jmp .ret_all
.lead:
    // rcx = index of last lead byte, have = rsi - rcx bytes, expected length from lead byte:
    //   0xxxxxxx -> 1, 110xxxxx -> 2, 1110xxxx -> 3, 11110xxx -> 4
    cmp al, 0x80
    jb .ret_all                     // ASCII -> complete!
    mov r8d, 2
    cmp al, 0xE0
    jb .chk_need
    mov r8d, 3
    cmp al, 0xF0
    jb .chk_need
    mov r8d, 4
.chk_need:
    mov rax, rsi
    sub rax, rcx                    // available bytes for last char
    cmp rax, r8
    jae .ret_all
    mov rax, rcx                    // incomplete trailing char -> emit up to rcx only!
    ret
.ret_all:
    mov rax, rsi
    ret
.ret0:
    xor eax, eax
    ret

// send_sse_delta(rdi=fd, rsi=content_ptr (or 0), rdx=content_len, rcx=finish_reason_cstr (or 0))
send_sse_delta:
    frame save rbx, r12, r13, r14, locals(jw: json.JsonWriter), align 16
        mov rbx, rdi                // fd
        mov r12, rsi                // content_ptr
        mov r13, rdx                // content_len
        mov r14, rcx                // finish_reason_cstr

        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_resp_buf]
        mov edx, 65536
        call json.writer_init

        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_sse_pre]
        mov edx, str_sse_pre_end - str_sse_pre
        call json.writer_raw

        test r12, r12
        jz .no_content
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_sse_ckey]
        mov edx, str_sse_ckey_end - str_sse_ckey
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov rsi, r12
        mov rdx, r13
        call json.writer_string
    .no_content:
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_sse_mid]
        mov edx, str_sse_mid_end - str_sse_mid
        call json.writer_raw

        test r14, r14
        jz .fr_null
        mov rdi, r14
        call cstr_len
        mov rdx, rax
        lea rdi, [rsp + frame.jw]
        mov rsi, r14
        call json.writer_string
        jmp .fr_end
    .fr_null:
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_null]
        mov edx, 4
        call json.writer_raw
    .fr_end:
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_sse_suf]
        mov edx, str_sse_suf_end - str_sse_suf
        call json.writer_raw

        mov rdi, rbx
        mov rsi, [rel g_resp_buf]
        mov rdx, [rsp + frame.jw + json.JsonWriter.len]
        call net.send_all
    end
    ret

// build_hybrid_mask(rdi=const u32* prompt_ids, esi=prompt_len, rdx=u32* out_max_kv)
// Exact match to modeling_molmo3.py:480 bidirectional_mask_fn:
// Contiguous runs of vision tokens attend bidirectionally (new span at frame_start_id); causal elsewhere!
build_hybrid_mask:
    xor ecx, ecx                    // i = 0
.lp:
    cmp ecx, esi
    jae .done
    // Check if prompt_ids[i] is a vision token:
    //   img_patch_id, img_low_id, img_col_id, img_start_id, low_start_id, img_end_id, frame_start_id, frame_end_id
    mov eax, [rdi + rcx * 4]
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_patch_id]
    je .vis_start
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_low_id]
    je .vis_start
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_col_id]
    je .vis_start
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_start_id]
    je .vis_start
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.low_start_id]
    je .vis_start
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_end_id]
    je .vis_start
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.frame_start_id]
    je .vis_start
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.frame_end_id]
    je .vis_start
    // Non-vision token: causal max_kv_pos[i] = i
    mov [rdx + rcx * 4], ecx
    inc ecx
    jmp .lp

.vis_start:
    // Find end of contiguous vision span [rcx .. r8 - 1] (stop before a new frame_start_id)
    lea r8d, [ecx + 1]
.span_lp:
    cmp r8d, esi
    jae .span_fill
    mov eax, [rdi + r8 * 4]
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.frame_start_id]
    je .span_fill
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_patch_id]
    je .span_inc
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_low_id]
    je .span_inc
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_col_id]
    je .span_inc
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_start_id]
    je .span_inc
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.low_start_id]
    je .span_inc
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_end_id]
    je .span_inc
    cmp eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.frame_end_id]
    jne .span_fill
.span_inc:
    inc r8d
    jmp .span_lp

.span_fill:
    lea r9d, [r8d - 1]              // span end (inclusive)
.fill_lp:
    cmp ecx, r8d
    jae .lp
    mov [rdx + rcx * 4], r9d
    inc ecx
    jmp .fill_lp
.done:
    ret

// append_one_tok(edi=token_id) -> rax=1 ok / 0 overflow
append_one_tok:
    mov ecx, [rel g_prompt_len]
    cmp ecx, MAX_PROMPT_TOKS
    jae .fail
    lea rdx, [rel g_prompt_ids]
    mov [rdx + rcx * 4], edi
    inc ecx
    mov [rel g_prompt_len], ecx
    mov eax, 1
    ret
.fail:
    xor eax, eax
    ret

// format_point_xy(rdi=u8* dst, rsi=const M3ImageLayout*, edx=img_w, ecx=img_h, r8d=in_pt_list) -> rax=len
// Formats resolved Phase 2 grounding triple into "(x,y)#" or " (x,y)#" in original image pixels!
format_point_xy:
    frame save rbx, r12, r13, r14, r15, align 16
        mov rbx, rdi                // dst
        mov r14, rdi                // dst_start
        mov r15d, r8d               // in_pt_list

        mov rdi, rsi                // lay
        mov esi, edx                // img_w
        mov edx, ecx                // img_h
        mov ecx, [rel g_eng + eng.M3Engine.grd_patch]
        mov r8d, [rel g_eng + eng.M3Engine.grd_subpatch]
        mov r9d, [rel g_eng + eng.M3Engine.grd_loc]
        call imgp.m3_point_to_pixels
        test rax, rax
        js .ret0
        mov r12, rax                // x_px
        mov r13, rdx                // y_px

        test r15d, r15d
        jz .no_sp
        mov byte [rbx], 32          // ' '
        inc rbx
    .no_sp:
        mov byte [rbx], 40          // '('
        inc rbx
        mov rdi, rbx
        mov esi, 24
        mov rdx, r12
        call fmt.u64_dec
        add rbx, rax
        mov byte [rbx], 44          // ','
        inc rbx
        mov rdi, rbx
        mov esi, 24
        mov rdx, r13
        call fmt.u64_dec
        add rbx, rax
        mov byte [rbx], 41          // ')'
        mov byte [rbx + 1], 35      // '#'
        add rbx, 2
        mov rax, rbx
        sub rax, r14
        jmp .done
    .ret0:
        xor eax, eax
    .done:
    end
    ret

// append_text_tokens(rdi=const u8* text, rsi=len) -> rax=1 ok / 0 fail
append_text_tokens:
    frame save rbx, align 16
        test rsi, rsi
        jz .ok
        mov edx, [rel g_prompt_len]
        mov r8d, MAX_PROMPT_TOKS
        sub r8d, edx
        jbe .fail
        lea rcx, [rel g_prompt_ids]
        lea rcx, [rcx + rdx * 4]
        mov rdx, rsi
        mov rsi, rdi
        lea rdi, [rel g_tok]
        lea r9, [rel g_tok_scratch]
        call tok.tok_encode
        test rax, rax
        js .fail
        add [rel g_prompt_len], eax
    .ok:
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// load_image_source(rdi=const u8* url_ptr, rsi=url_len) -> rax=raw_len (bytes in g_raw_img) or 0
// Handles data:...;base64,... URIs, file:// URIs (incl. file://localhost/), and raw local paths.
contract load_image_source
    inputs    rdi, rsi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 4368
    stack_net 0
end

load_image_source:
    frame save rbx, r12, r13, r14, r15, locals(path: u8[4096], st: u8[144]), align 16
        mov rbx, rdi                // url_ptr
        mov r12, rsi                // url_len
        test r12, r12
        jz .fail_early

        // Case A: "data:" URI -> find "base64," and base64-decode into g_raw_img
        cmp r12, 5
        jb .chk_file_uri
        cmp dword [rbx], 0x61746164     // "data"
        jne .chk_file_uri
        cmp byte [rbx + 4], ':'
        jne .chk_file_uri
        xor r10, r10
    .b64_find:
        lea r11, [r10 + 7]
        cmp r11, r12
        ja .fail_early
        cmp dword [rbx + r10], 0x65736162    // "base"
        jne .b64_inc
        cmp word [rbx + r10 + 4], 0x3436     // "64"
        jne .b64_inc
        cmp byte [rbx + r10 + 6], ','
        je .b64_found
    .b64_inc:
        inc r10
        jmp .b64_find
    .b64_found:
        add r10, 7
        lea rdi, [rbx + r10]
        mov rsi, r12
        sub rsi, r10
        mov rdx, [rel g_raw_img]
        mov ecx, RAW_IMG_CAP
        call codec.base64_decode
        test rdx, rdx
        jz .fail_early
        test rax, rax
        jz .fail_early
        jmp .done

        // Case B: "file://" URI -> strip prefix (and "localhost" if present), fall through to Case C
    .chk_file_uri:
        cmp r12, 7
        jb .chk_local
        cmp dword [rbx], 0x656c6966     // "file"
        jne .chk_local
        cmp byte [rbx + 4], 0x3a        // ':'
        jne .chk_local
        cmp word [rbx + 5], 0x2f2f      // "//"
        jne .chk_local
        add rbx, 7
        sub r12, 7
        // "file://localhost/..." -> strip "localhost", keep leading '/'
        cmp r12, 10
        jb .local_path
        cmp dword [rbx], 0x61636f6c     // "loca"
        jne .local_path
        cmp dword [rbx + 4], 0x736f686c // "lhos"
        jne .local_path
        cmp byte [rbx + 8], 0x74        // 't'
        jne .local_path
        cmp byte [rbx + 9], 0x2f        // '/'
        jne .local_path
        add rbx, 9
        sub r12, 9
        jmp .local_path

        // Case C: local filesystem path. Raw paths with "://" scheme are rejected.
    .chk_local:
        movzx eax, byte [rbx]
        cmp al, '/'
        je .local_path
        cmp al, '.'
        je .local_path
        // Scan for "://" scheme delimiter
        xor r10, r10
    .scheme_lp:
        lea r11, [r10 + 3]
        cmp r11, r12
        ja .local_path
        cmp byte [rbx + r10], ':'
        jne .scheme_nx
        cmp word [rbx + r10 + 1], 0x2f2f    // "//"
        je .fail_early
    .scheme_nx:
        inc r10
        jmp .scheme_lp

    .local_path:
        test r12, r12
        jz .fail_early
        cmp r12, 4096
        jae .fail_early
        // Copy to NUL-terminated stack buffer, rejecting embedded NUL bytes
        xor ecx, ecx
    .copy_lp:
        cmp rcx, r12
        jae .copy_done
        mov al, [rbx + rcx]
        test al, al
        jz .fail_early
        mov [rsp + frame.path + rcx], al
        inc rcx
        jmp .copy_lp
    .copy_done:
        mov byte [rsp + frame.path + r12], 0

        mov rdi, sys.AT_FDCWD
        lea rsi, [rsp + frame.path]
        mov edx, sys.O_RDONLY | sys.O_CLOEXEC | sys.O_NONBLOCK
        xor ecx, ecx
        call linux.openat
        test rax, rax
        js .fail_early
        mov r13, rax                    // fd

        mov rdi, r13
        lea rsi, [rsp + frame.st]
        call linux.fstat
        test rax, rax
        js .fail_fd
        mov eax, [rsp + frame.st + 24]  // st_mode
        and eax, 0xF000
        cmp eax, 0x8000                 // S_IFREG
        jne .fail_fd
        mov r14, [rsp + frame.st + 48]  // st_size
        test r14, r14
        jz .fail_fd
        cmp r14, RAW_IMG_CAP
        ja .fail_fd

        mov r15, [rel g_raw_img]        // dst cursor
        mov r12, r14                    // remaining bytes
    .read_lp:
        test r12, r12
        jz .read_done
        mov rdi, r13
        mov rsi, r15
        mov rdx, r12
        call linux.read
        cmp rax, -sys.EINTR
        je .read_lp
        test rax, rax
        jle .fail_fd
        add r15, rax
        sub r12, rax
        jmp .read_lp
    .read_done:
        mov rdi, r13
        call linux.close
        mov rax, r14
        jmp .done
    .fail_fd:
        mov rdi, r13
        call linux.close
    .fail_early:
        xor eax, eax
    .done:
    end
    ret

// ============================================================================
// POST /v1/chat/completions handler (OpenCode V2 multimodal + streaming SSE!)
// handle_chat_completions(rdi=client_fd, rsi=body_ptr, rdx=body_len)
// ============================================================================
handle_chat_completions:
    frame save rbx, r12, r13, r14, r15, locals(doc: json.JsonDoc, fd: i64, stream: u32, max_toks: u32, n_img_toks: u32, has_sys: u32, sys_len: u64, prev_role: u32, msg_idx: i32, part_idx: i32, img_w: u32, img_h: u32, prep: imgp.M3PrepParams, lay: imgp.M3ImageLayout, utf8_len: u64, gen_cnt: u32, finish_len: u32, in_pt_list: u32, step_done: u32, cur_tok: i64, total_out: u64, jw: json.JsonWriter), align 16
        mov [rsp + frame.fd], rdi
        mov dword [rsp + frame.stream], 0
        mov dword [rsp + frame.max_toks], 512
        mov dword [rsp + frame.n_img_toks], 0
        mov dword [rsp + frame.has_sys], 0
        mov qword [rsp + frame.sys_len], 0
        mov dword [rsp + frame.prev_role], 0    // 0=none, 1=user, 2=assistant
        mov dword [rel g_prompt_len], 0

        // 1. Parse JSON request body
        mov rdi, rsi
        mov rsi, rdx
        mov rdx, [rel g_json_toks]
        mov ecx, JSON_TOKS_CAP
        lea r8, [rsp + frame.doc]
        call json.parse
        test rax, rax
        jz .err_bad_json

        // Read optional "stream" boolean
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_stream]
        call json.object_get
        test rax, rax
        js .chk_max_toks
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        call json.as_bool
        test rax, rax
        jz .chk_max_toks
        mov [rsp + frame.stream], edx

    .chk_max_toks:
        // Read optional "max_tokens" or "max_completion_tokens"
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_max_tokens]
        call json.object_get
        test rax, rax
        jns .got_mt
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_max_comp]
        call json.object_get
        test rax, rax
        js .get_msgs
    .got_mt:
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .get_msgs
        test edx, edx
        jz .get_msgs
        cmp edx, MAX_GEN_CAP
        jbe .mt_ok
        mov edx, MAX_GEN_CAP
    .mt_ok:
        mov [rsp + frame.max_toks], edx

    .get_msgs:
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_messages]
        call json.object_get
        test rax, rax
        js .err_bad_json
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        call json.first_child
        mov [rsp + frame.msg_idx], eax

        // 2. Walk messages array: fold system -> first user, merge consecutive same-role, images first!
    .msg_lp:
        mov r12d, [rsp + frame.msg_idx]
        test r12d, r12d
        js .msgs_done

        // Get role string
        lea rdi, [rsp + frame.doc]
        mov esi, r12d
        lea rdx, [rel str_k_role]
        call json.object_get
        test rax, rax
        js .msg_next
        mov r13d, eax                   // role tok idx

        // Classify role: 1=user, 2=assistant, 3=system/developer
        xor r14d, r14d
        lea rdi, [rsp + frame.doc]
        mov esi, r13d
        lea rdx, [rel str_r_user]
        call json.token_equals
        test rax, rax
        jnz .role_user
        lea rdi, [rsp + frame.doc]
        mov esi, r13d
        lea rdx, [rel str_r_assistant]
        call json.token_equals
        test rax, rax
        jnz .role_asst
        lea rdi, [rsp + frame.doc]
        mov esi, r13d
        lea rdx, [rel str_r_system]
        call json.token_equals
        test rax, rax
        jnz .role_sys
        lea rdi, [rsp + frame.doc]
        mov esi, r13d
        lea rdx, [rel str_r_developer]
        call json.token_equals
        test rax, rax
        jz .msg_next
    .role_sys:
        mov r14d, 3
        jmp .got_role
    .role_user:
        mov r14d, 1
        jmp .got_role
    .role_asst:
        mov r14d, 2
    .got_role:

        // Get content token
        lea rdi, [rsp + frame.doc]
        mov esi, r12d
        lea rdx, [rel str_k_content]
        call json.object_get
        test rax, rax
        js .msg_next
        mov r15d, eax                   // content tok idx

        // Handle system/developer role: buffer text into g_sys_buf to prepend to first user turn
        cmp r14d, 3
        jne .non_sys
        mov rcx, [rel g_json_toks]
        imul rax, r15, json.JsonToken.SIZE
        cmp byte [rcx + rax + json.JsonToken.kind], json.JSON_STRING
        jne .msg_next
        lea rdi, [rsp + frame.doc]
        mov esi, r15d
        mov rdx, [rel g_sys_buf]
        add rdx, [rsp + frame.sys_len]
        mov ecx, 65536
        sub rcx, [rsp + frame.sys_len]
        jbe .msg_next
        call json.unescape
        test rax, rax
        js .msg_next
        add [rsp + frame.sys_len], rax
        mov dword [rsp + frame.has_sys], 1
        jmp .msg_next

    .non_sys:
        // Open/close Molmo3 chat turn tags when role changes (strictly alternating user/assistant!)
        mov eax, [rsp + frame.prev_role]
        cmp eax, r14d
        je .same_role_sep
        test eax, eax
        jz .open_role
        // Close previous turn with "<|im_end|>\n"
        lea rdi, [rel str_tpl_end]
        mov esi, str_tpl_end_end - str_tpl_end
        call append_text_tokens
    .open_role:
        cmp r14d, 1
        jne .open_asst
        lea rdi, [rel str_tpl_user]
        mov esi, str_tpl_user_end - str_tpl_user
        call append_text_tokens
        jmp .role_opened
    .open_asst:
        lea rdi, [rel str_tpl_asst]
        mov esi, str_tpl_asst_end - str_tpl_asst
        call append_text_tokens
    .role_opened:
        mov [rsp + frame.prev_role], r14d
        jmp .emit_content
    .same_role_sep:
        lea rdi, [rel str_nl]
        mov esi, 1
        call append_text_tokens

    .emit_content:
        // Check if content is JSON_STRING or JSON_ARRAY
        mov rcx, [rel g_json_toks]
        imul rax, r15, json.JsonToken.SIZE
        movzx ebx, byte [rcx + rax + json.JsonToken.kind]
        cmp ebx, json.JSON_STRING
        je .content_str
        cmp ebx, json.JSON_ARRAY
        jne .msg_next

        // ---- JSON_ARRAY content: Pass A = images FIRST (Molmo3 training order!), Pass B = text ----
        // Pass A: find image_url parts -> decode base64 PNG -> preprocess -> GPU encode -> emit image tokens
        lea rdi, [rsp + frame.doc]
        mov esi, r15d
        call json.first_child
        mov [rsp + frame.part_idx], eax
    .pa_lp:
        mov ebx, [rsp + frame.part_idx]
        test ebx, ebx
        js .pass_b
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_k_type]
        call json.object_get
        test rax, rax
        js .pa_nx
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        lea rdx, [rel str_t_imgurl]
        call json.token_equals
        test rax, rax
        jz .pa_nx

        // Get image_url.url string
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_t_imgurl]
        call json.object_get
        test rax, rax
        js .pa_nx
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        lea rdx, [rel str_k_url]
        call json.object_get
        test rax, rax
        js .pa_nx
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        mov rdx, [rel g_str_scr]
        mov ecx, STR_SCR_CAP
        call json.unescape
        test rax, rax
        js .err_bad_img

        // Load raw image bytes from data: URI, file:// URI, or local path into g_raw_img
        mov rdi, [rel g_str_scr]
        mov rsi, rax
        call load_image_source
        test rax, rax
        jz .err_bad_img

        // Decode any supported format (PNG/JPEG/WebP/BMP/GIF/QOI/TIFF/PNM/TGA) -> g_rgba_buf
        mov rsi, rax
        mov rdi, [rel g_raw_img]
        mov rdx, [rel g_rgba_buf]
        mov ecx, RGBA_BUF_CAP
        mov r8, [rel g_png_scr]
        mov r9d, PNG_SCR_CAP
        call imgdec.m3_decode_image_rgba
        test rax, rax
        jz .err_unsupported_img
        mov [rsp + frame.img_w], eax
        mov [rsp + frame.img_h], edx

    .img_decoded:
        // Guard against mismatched ViT grid (e.g. Tiny-Molmo3 vit_grid=4 vs 378x378 M3_GRID=27 preprocessor)
        // and reject > 1 image per request until multi-image feature accumulation is added in Milestone 4.
        cmp dword [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.vit_grid], imgp.M3_GRID
        jne .err_unsupported_img
        cmp dword [rsp + frame.n_img_toks], 0
        jne .err_unsupported_img

        // Preprocess RGBA -> Molmo3 crops, normalized pixels, pooling, pos_ids
        mov rax, [rel g_rgba_buf]
        mov [rsp + frame.prep + imgp.M3PrepParams.rgba], rax
        mov eax, [rsp + frame.img_w]
        mov [rsp + frame.prep + imgp.M3PrepParams.width], eax
        mov eax, [rsp + frame.img_h]
        mov [rsp + frame.prep + imgp.M3PrepParams.height], eax
        mov dword [rsp + frame.prep + imgp.M3PrepParams.max_crops], 8
        mov rax, [rel g_prep_pixels]
        mov [rsp + frame.prep + imgp.M3PrepParams.out_pixels_f32], rax
        lea rax, [rel g_pooling_buf]
        mov [rsp + frame.prep + imgp.M3PrepParams.out_pooling], rax
        lea rax, [rel g_pos_ids_buf]
        mov [rsp + frame.prep + imgp.M3PrepParams.out_pos_ids], rax
        mov rax, [rel g_prep_scr]
        mov [rsp + frame.prep + imgp.M3PrepParams.scratch_rgb], rax
        lea rax, [rsp + frame.lay]
        mov [rsp + frame.prep + imgp.M3PrepParams.out_layout], rax
        lea rdi, [rsp + frame.prep]
        call imgp.m3_preprocess_rgba
        test rax, rax
        jz .err_bad_img

        // Run GPU ViT + Connector -> writes image_features to bo_scratch + off_img_feats!
        lea rdi, [rel g_eng]
        mov rsi, [rel g_prep_pixels]
        lea rdx, [rel g_pooling_buf]
        lea rcx, [rel g_pos_ids_buf]
        mov r8d, [rsp + frame.lay + imgp.M3ImageLayout.n_crops]
        mov r9d, [rsp + frame.lay + imgp.M3ImageLayout.n_total_tokens]
        mov [rsp + frame.n_img_toks], r9d
        call eng.m3_engine_encode_image
        test rax, rax
        jz .err_gpu

        // Emit exact Molmo3 image tokens into g_prompt_ids!
        lea rdi, [rsp + frame.lay]
        lea rsi, [rel g_img_special_ids]
        mov edx, [rel g_prompt_len]
        lea r8, [rel g_prompt_ids]
        lea rdx, [r8 + rdx * 4]
        mov ecx, MAX_PROMPT_TOKS
        sub ecx, [rel g_prompt_len]
        call imgp.m3_emit_image_tokens
        test rax, rax
        js .err_bad_json
        add [rel g_prompt_len], eax

    .pa_nx:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.part_idx]
        call json.next
        mov [rsp + frame.part_idx], eax
        jmp .pa_lp

        // Pass B: prepend folded system prompt (once, on first user turn!) then emit text parts
    .pass_b:
        cmp r14d, 1
        jne .pb_start
        cmp dword [rsp + frame.has_sys], 0
        je .pb_start
        mov rdi, [rel g_sys_buf]
        mov rsi, [rsp + frame.sys_len]
        call append_text_tokens
        lea rdi, [rel str_sys_sep]
        mov esi, 2
        call append_text_tokens
        mov dword [rsp + frame.has_sys], 0
    .pb_start:
        lea rdi, [rsp + frame.doc]
        mov esi, r15d
        call json.first_child
        mov [rsp + frame.part_idx], eax
    .pb_lp:
        mov ebx, [rsp + frame.part_idx]
        test ebx, ebx
        js .msg_next
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_k_type]
        call json.object_get
        test rax, rax
        js .pb_nx
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        lea rdx, [rel str_t_text]
        call json.token_equals
        test rax, rax
        jz .pb_nx
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_t_text]
        call json.object_get
        test rax, rax
        js .pb_nx
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        mov rdx, [rel g_str_scr]
        mov ecx, STR_SCR_CAP
        call json.unescape
        test rax, rax
        js .pb_nx
        mov rdi, [rel g_str_scr]
        mov rsi, rax
        call append_text_tokens
    .pb_nx:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.part_idx]
        call json.next
        mov [rsp + frame.part_idx], eax
        jmp .pb_lp

    .content_str:
        // Prepend folded system prompt on first user turn
        cmp r14d, 1
        jne .cstr_body
        cmp dword [rsp + frame.has_sys], 0
        je .cstr_body
        mov rdi, [rel g_sys_buf]
        mov rsi, [rsp + frame.sys_len]
        call append_text_tokens
        lea rdi, [rel str_sys_sep]
        mov esi, 2
        call append_text_tokens
        mov dword [rsp + frame.has_sys], 0
    .cstr_body:
        lea rdi, [rsp + frame.doc]
        mov esi, r15d
        mov rdx, [rel g_str_scr]
        mov ecx, STR_SCR_CAP
        call json.unescape
        test rax, rax
        js .msg_next
        mov rdi, [rel g_str_scr]
        mov rsi, rax
        call append_text_tokens

    .msg_next:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.msg_idx]
        call json.next
        mov [rsp + frame.msg_idx], eax
        jmp .msg_lp

    .msgs_done:
        // Close last user turn and add generation prompt "<|im_start|>assistant\n"
        cmp dword [rsp + frame.prev_role], 0
        je .err_bad_json
        lea rdi, [rel str_tpl_end]
        mov esi, str_tpl_end_end - str_tpl_end
        call append_text_tokens
        lea rdi, [rel str_tpl_asst]
        mov esi, str_tpl_asst_end - str_tpl_asst
        call append_text_tokens

        // 3. Build hybrid bidirectional-vision + causal mask & run GPU prefill!
        lea rdi, [rel g_prompt_ids]
        mov esi, [rel g_prompt_len]
        lea rdx, [rel g_max_kv_buf]
        call build_hybrid_mask

    .do_prefill:
        lea rdi, [rel g_eng]
        lea rsi, [rel g_prompt_ids]
        lea rdx, [rel g_max_kv_buf]
        mov ecx, [rel g_prompt_len]
        mov r8d, [rsp + frame.n_img_toks]
        call eng.m3_engine_prefill
        test rax, rax
        js .err_gpu
        mov [rsp + frame.cur_tok], rax

        // If streaming, send SSE HTTP headers only AFTER prefill succeeded!
        cmp dword [rsp + frame.stream], 0
        je .init_gen
        mov rdi, [rsp + frame.fd]
        lea rsi, [rel str_sse_hdr]
        mov edx, str_sse_hdr_end - str_sse_hdr
        call net.send_all

    .init_gen:
        mov qword [rsp + frame.utf8_len], 0
        mov qword [rsp + frame.total_out], 0
        mov dword [rsp + frame.gen_cnt], 0
        mov dword [rsp + frame.finish_len], 0
        mov dword [rsp + frame.in_pt_list], 0

        // 4. Autoregressive decode loop (1 PM4 IB per token!)
    .gen_lp:
        mov r12, [rsp + frame.cur_tok]
        mov dword [rsp + frame.step_done], 0
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.eos_id]
        je .gen_stop
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.pad_id]
        je .gen_stop

        // Phase 2 Grounding tokens: suppress raw <|POINT_PATCH|>/<|CENTER_PATCH|>/<|POINT_SUBPATCH|>,
        // and on <|POINT_LOC|> resolve coordinates first and emit formatted "(x,y)#"!
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        je .gen_next
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.center_patch_id]
        je .gen_next
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.pt_sub_id]
        je .gen_next
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.seg_mask_id]
        je .gen_next
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.pt_loc_id]
        jne .gen_normal_tok

        // Resolve <|POINT_LOC|> now so g_eng.grd_patch/subpatch/loc hold the finished point!
        inc dword [rsp + frame.gen_cnt]
        mov eax, [rsp + frame.gen_cnt]
        cmp eax, [rsp + frame.max_toks]
        jae .gen_length
        lea rdi, [rel g_eng]
        mov esi, r12d
        call eng.m3_engine_decode_step
        test rax, rax
        js .gen_stop
        mov [rsp + frame.cur_tok], rax
        mov dword [rsp + frame.step_done], 1

        cmp dword [rel g_eng + eng.M3Engine.grd_pt_valid], 0
        je .gen_lp
        lea rdi, [rel g_pt_fmt]
        lea rsi, [rsp + frame.lay]
        mov edx, [rsp + frame.img_w]
        mov ecx, [rsp + frame.img_h]
        mov r8d, [rsp + frame.in_pt_list]
        call format_point_xy
        test rax, rax
        jz .gen_lp
        mov dword [rsp + frame.in_pt_list], 1
        mov rdx, rax
        lea rax, [rel g_pt_fmt]
        jmp .emit_bytes

    .gen_normal_tok:
        // Decode token -> UTF-8 bytes
        lea rdi, [rel g_tok]
        mov esi, r12d
        call tok.tok_decode
        // rax = ptr, rdx = len
        test rdx, rdx
        jz .gen_next

        // Reset in_pt_list when closing quote '"' or '>' appears after coords="..."
        cmp dword [rsp + frame.in_pt_list], 0
        je .emit_bytes
        movzx ecx, byte [rax]
        cmp cl, 34                      // '"'
        je .clr_pt_list
        cmp cl, 62                      // '>'
        jne .emit_bytes
    .clr_pt_list:
        mov dword [rsp + frame.in_pt_list], 0

    .emit_bytes:
        cmp dword [rsp + frame.stream], 0
        je .acc_nonstream

        // Streaming SSE with UTF-8 multi-byte boundary buffering!
        mov r13, [rsp + frame.utf8_len]
        lea rdi, [rel g_utf8_buf]
        add rdi, r13
        mov rsi, rax
        push rdx
        call mem.copy
        pop rdx
        add r13, rdx
        mov [rsp + frame.utf8_len], r13

        lea rdi, [rel g_utf8_buf]
        mov rsi, r13
        call utf8_complete_prefix
        test rax, rax
        jz .gen_next
        mov r14, rax                    // bytes ready to stream
        mov rdi, [rsp + frame.fd]
        lea rsi, [rel g_utf8_buf]
        mov rdx, r14
        xor ecx, ecx
        call send_sse_delta
        // Shift leftover incomplete UTF-8 bytes (0..3 B) to front
        sub r13, r14
        mov [rsp + frame.utf8_len], r13
        test r13, r13
        jz .gen_next
        lea rdi, [rel g_utf8_buf]
        lea rsi, [rdi + r14]
        mov rdx, r13
        call mem.copy
        jmp .gen_next

    .acc_nonstream:
        mov r13, [rsp + frame.total_out]
        lea r8, [r13 + rdx]
        cmp r8, 200000
        jae .gen_stop
        mov rdi, [rel g_out_text]
        add rdi, r13
        mov rsi, rax
        push rdx
        call mem.copy
        pop rdx
        add [rsp + frame.total_out], rdx

    .gen_next:
        cmp dword [rsp + frame.step_done], 0
        jne .gen_lp
        inc dword [rsp + frame.gen_cnt]
        mov eax, [rsp + frame.gen_cnt]
        cmp eax, [rsp + frame.max_toks]
        jae .gen_length

        lea rdi, [rel g_eng]
        mov esi, r12d
        call eng.m3_engine_decode_step
        test rax, rax
        js .gen_stop
        mov [rsp + frame.cur_tok], rax
        jmp .gen_lp

    .gen_length:
        mov dword [rsp + frame.finish_len], 1
    .gen_stop:
        cmp dword [rsp + frame.stream], 0
        je .send_full_json

        // Flush any remaining buffered bytes, send finish_reason chunk + data: [DONE]
        cmp qword [rsp + frame.utf8_len], 0
        je .sse_fin
        mov rdi, [rsp + frame.fd]
        lea rsi, [rel g_utf8_buf]
        mov rdx, [rsp + frame.utf8_len]
        xor ecx, ecx
        call send_sse_delta
    .sse_fin:
        lea rcx, [rel str_fr_stop]
        cmp dword [rsp + frame.finish_len], 0
        je .sse_fr_ok
        lea rcx, [rel str_fr_length]
    .sse_fr_ok:
        mov rdi, [rsp + frame.fd]
        xor esi, esi
        xor edx, edx
        call send_sse_delta
        mov rdi, [rsp + frame.fd]
        lea rsi, [rel str_sse_done]
        mov edx, str_sse_done_end - str_sse_done
        call net.send_all
        jmp .done

    .send_full_json:
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_str_scr]
        mov edx, 262144
        call json.writer_init
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_cc_pre]
        mov edx, str_cc_pre_end - str_cc_pre
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_out_text]
        mov rdx, [rsp + frame.total_out]
        call json.writer_string
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_cc_mid]
        mov edx, str_cc_mid_end - str_cc_mid
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_fr_stop]
        mov edx, 4
        cmp dword [rsp + frame.finish_len], 0
        je .cc_fr_ok
        lea rsi, [rel str_fr_length]
        mov edx, 6
    .cc_fr_ok:
        call json.writer_string
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_cc_suf]
        mov edx, str_cc_suf_end - str_cc_suf
        call json.writer_raw

        mov rdi, [rsp + frame.fd]
        mov esi, 200
        mov rdx, [rel g_str_scr]
        mov rcx, [rsp + frame.jw + json.JsonWriter.len]
        call send_http_json
        jmp .done

    .err_bad_json:
        mov rdi, [rsp + frame.fd]
        mov esi, 400
        lea rdx, [rel str_err_json]
        mov ecx, str_err_json_end - str_err_json
        call send_http_json
        jmp .done
    .err_bad_img:
        mov rdi, [rsp + frame.fd]
        mov esi, 400
        lea rdx, [rel str_err_img]
        mov ecx, str_err_img_end - str_err_img
        call send_http_json
        jmp .done
    .err_unsupported_img:
        mov rdi, [rsp + frame.fd]
        mov esi, 400
        lea rdx, [rel str_err_fmt]
        mov ecx, str_err_fmt_end - str_err_fmt
        call send_http_json
        jmp .done
    .err_gpu:
        mov rdi, [rsp + frame.fd]
        mov esi, 500
        lea rdx, [rel str_err_gpu]
        mov ecx, str_err_gpu_end - str_err_gpu
        call send_http_json
    .done:
    end
    ret

// handle_client(rdi=client_fd)
handle_client:
    frame save rbx, r12, r13, locals(req: http.HttpRequest), align 16
        mov rbx, rdi                // client_fd
        mov r12, [rel g_req_buf]
        xor r13, r13                // total bytes read

    .rd_lp:
        mov rdi, rbx
        lea rsi, [r12 + r13]
        mov edx, REQ_BUF_CAP
        sub rdx, r13
        jbe .close
        call net.recv_some
        test rax, rax
        jle .close
        add r13, rax

        mov rdi, r12
        mov rsi, r13
        lea rdx, [rsp + frame.req]
        call http.parse_request
        cmp rax, http.HTTP_INCOMPLETE
        je .rd_lp
        cmp rax, http.HTTP_OK
        jne .close

        // Dispatch by path
        mov eax, [rsp + frame.req + http.HttpRequest.path_off]
        lea rsi, [r12 + rax]
        mov ecx, [rsp + frame.req + http.HttpRequest.path_len]

        // GET /health
        cmp ecx, 7
        jne .chk_models
        cmp dword [rsi], 0x6165682f         // "/hea"
        jne .chk_models
        mov rdi, rbx
        mov esi, 200
        lea rdx, [rel str_health_body]
        mov ecx, str_health_body_end - str_health_body
        call send_http_json
        jmp .close

    .chk_models:
        // GET /v1/models
        cmp ecx, 10
        jne .chk_chat
        cmp dword [rsi], 0x2f31762f         // "/v1/"
        jne .chk_chat
        cmp dword [rsi + 4], 0x65646f6d     // "mode"
        jne .chk_chat
        mov rdi, rbx
        mov esi, 200
        lea rdx, [rel str_models_body]
        mov ecx, str_models_body_end - str_models_body
        call send_http_json
        jmp .close

    .chk_chat:
        // POST /v1/chat/completions
        cmp ecx, 20
        jne .not_found
        cmp dword [rsi], 0x2f31762f         // "/v1/"
        jne .not_found
        cmp dword [rsi + 4], 0x74616863     // "chat"
        jne .not_found
        mov eax, [rsp + frame.req + http.HttpRequest.body_off]
        lea rsi, [r12 + rax]
        mov edx, [rsp + frame.req + http.HttpRequest.body_len]
        mov rdi, rbx
        call handle_chat_completions
        jmp .close

    .not_found:
        mov rdi, rbx
        mov esi, 404
        lea rdx, [rel str_404]
        mov ecx, str_404_end - str_404
        call send_http_json

    .close:
        mov rdi, rbx
        call linux.close
    end
    ret

// ============================================================================
// Entry Point: _start (zero libc, parses Linux argv directly from [rsp])
// ============================================================================
_start:
    mov r12, [rsp]                  // argc
    cmp r12, 3
    jb .usage
    mov r13, [rsp + 16]             // argv[1] = model.m3k
    mov r14, [rsp + 24]             // argv[2] = tokenizer.m3t
    mov r15d, 8090                  // default port
    cmp r12, 4
    jb .port_ok
    mov rdi, [rsp + 32]             // argv[3] = port
    call cstr_len
    mov rsi, rax
    mov rdi, [rsp + 32]
    call fmt.parse_u64
    test rdx, rdx
    jz .usage
    mov r15d, eax
.port_ok:

    // 1. Open & mmap tokenizer.m3t
    mov rdi, sys.AT_FDCWD
    mov rsi, r14
    mov edx, sys.O_RDONLY | sys.O_CLOEXEC
    xor ecx, ecx
    call linux.openat
    test rax, rax
    js .fail_tok
    mov rbx, rax
    mov rdi, rbx
    lea rsi, [rel g_stat_buf]
    call linux.fstat
    test rax, rax
    js .fail_tok
    mov rsi, [rel g_stat_buf + 48]
    xor edi, edi
    mov edx, sys.PROT_READ
    mov ecx, sys.MAP_PRIVATE
    mov r8, rbx
    xor r9d, r9d
    call linux.mmap
    cmp rax, -4096
    jae .fail_tok
    push rax
    mov rdi, rbx
    call linux.close
    pop rsi
    lea rdi, [rel g_tok]
    mov rdx, [rel g_stat_buf + 48]
    call tok.tok_init
    test rax, rax
    jz .fail_tok

    // 2. Initialize bare-metal Molmo3 GPU engine on RX 6700 XT!
    lea rdi, [rel msg_loading]
    mov esi, msg_loading_end - msg_loading
    call log_str

    lea rdi, [rel g_eng]
    mov rsi, r13
    call eng.m3_engine_init
    test rax, rax
    jz .fail_eng

    // Copy Molmo3 image special token IDs from engine header for m3_emit_image_tokens
    mov eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.low_start_id]
    mov [rel g_img_special_ids + 0], eax
    mov eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_low_id]
    mov [rel g_img_special_ids + 4], eax
    mov eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_end_id]
    mov [rel g_img_special_ids + 8], eax
    mov eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_start_id]
    mov [rel g_img_special_ids + 12], eax
    mov eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_patch_id]
    mov [rel g_img_special_ids + 16], eax
    mov eax, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.img_col_id]
    mov [rel g_img_special_ids + 20], eax

    // 3. Allocate host working buffers via mmap_anon
    mov edi, REQ_BUF_CAP
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_req_buf], rax

    mov edi, RAW_IMG_CAP
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_raw_img], rax

    mov edi, RGBA_BUF_CAP
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_rgba_buf], rax

    mov edi, PNG_SCR_CAP
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_png_scr], rax

    mov edi, PIXELS_CAP
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_prep_pixels], rax

    mov edi, PREP_SCR_CAP
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_prep_scr], rax

    mov edi, JSON_TOKS_CAP * json.JsonToken.SIZE
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_json_toks], rax

    mov edi, STR_SCR_CAP
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_str_scr], rax

    mov edi, 262144
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_resp_buf], rax

    mov edi, 262144
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_out_text], rax

    mov edi, 65536
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_sys_buf], rax

    // 4. Listen on 127.0.0.1:<port>
    mov edi, 0x0100007F             // 127.0.0.1 in network byte order
    mov esi, r15d
    mov edx, 16
    call net.tcp_listen
    test rax, rax
    js .fail_net
    mov rbx, rax                    // listen_fd

    lea rdi, [rel msg_ready]
    mov esi, msg_ready_end - msg_ready
    call log_str

    // 5. Main accept loop
.accept_lp:
    mov rdi, rbx
    xor esi, esi
    call net.tcp_accept
    test rax, rax
    js .accept_lp
    mov rdi, rax
    call handle_client
    jmp .accept_lp

.usage:
    lea rdi, [rel msg_usage]
    mov esi, msg_usage_end - msg_usage
    call log_str
    mov edi, 1
    call linux.exit
.fail_tok:
    lea rdi, [rel msg_ftok]
    mov esi, msg_ftok_end - msg_ftok
    call log_str
    mov edi, 2
    call linux.exit
.fail_eng:
    lea rdi, [rel msg_feng]
    mov esi, msg_feng_end - msg_feng
    call log_str
    mov edi, 3
    call linux.exit
.fail_oom:
    mov edi, 4
    call linux.exit
.fail_net:
    lea rdi, [rel msg_fnet]
    mov esi, msg_fnet_end - msg_fnet
    call log_str
    mov edi, 5
    call linux.exit

// ============================================================================
// Emitted Stdlib + Project Code & Rodata
// ============================================================================
emit mem.text
emit fmt.text
emit prs.text
emit json.text
emit codec.text
emit imgdec.text
emit http.text
emit linux.text
emit linux.ipc
emit linux.net
emit net.text
emit apm4.text
emit acs.text
emit amdgpu.text
emit gdisp.text
emit tok.text
emit imgp.text
emit eng.text

align 256
emit codec.rodata
emit imgdec.rodata
emit imgp.rodata
emit eng.rodata

// ============================================================================
// Strings & Templates
// ============================================================================
msg_usage:       byte "Usage: molmo3_server <model.m3k> <tokenizer.m3t> [port=8090]\n"
msg_usage_end:
msg_loading:     byte "MOLMO3_SERVER: loading weights into RX 6700 XT VRAM...\n"
msg_loading_end:
msg_ready:       byte "MOLMO3_SERVER_READY\n"
msg_ready_end:
msg_ftok:        byte "ERR: failed to load .m3t tokenizer\n"
msg_ftok_end:
msg_feng:        byte "ERR: failed to init Molmo3 GPU engine\n"
msg_feng_end:
msg_fnet:        byte "ERR: failed to bind TCP port\n"
msg_fnet_end:

str_ctype_json:  byte "application/json", 0
str_k_stream:    byte "stream", 0
str_k_max_tokens:byte "max_tokens", 0
str_k_max_comp:  byte "max_completion_tokens", 0
str_k_messages:  byte "messages", 0
str_k_role:      byte "role", 0
str_k_content:   byte "content", 0
str_k_type:      byte "type", 0
str_k_url:       byte "url", 0
str_r_user:      byte "user", 0
str_r_assistant: byte "assistant", 0
str_r_system:    byte "system", 0
str_r_developer: byte "developer", 0
str_t_text:      byte "text", 0
str_t_imgurl:    byte "image_url", 0
str_fr_stop:     byte "stop", 0
str_fr_length:   byte "length", 0
str_null:        byte "null"
str_nl:          byte 10
str_sys_sep:     byte 10, 10

str_tpl_user:    byte "<|im_start|>user", 10
str_tpl_user_end:
str_tpl_asst:    byte "<|im_start|>assistant", 10
str_tpl_asst_end:
str_tpl_end:     byte "<|im_end|>", 10
str_tpl_end_end:

str_health_body: byte "{\"status\":\"ok\",\"engine\":\"molmo3-sapphire-rdna2\"}"
str_health_body_end:
str_models_body: byte "{\"object\":\"list\",\"data\":[{\"id\":\"molmo3-8b\",\"object\":\"model\",\"owned_by\":\"local-molmo3\"}]}"
str_models_body_end:
str_404:         byte "{\"error\":{\"message\":\"not found\"}}"
str_404_end:
str_err_json:    byte "{\"error\":{\"message\":\"invalid request JSON\"}}"
str_err_json_end:
str_err_img:     byte "{\"error\":{\"message\":\"invalid base64 image payload\"}}"
str_err_img_end:
str_err_fmt:     byte "{\"error\":{\"message\":\"unsupported or corrupt image format (supports PNG/JPEG/WebP/BMP/GIF/QOI/TIFF/PNM/TGA)\"}}"
str_err_fmt_end:
str_err_gpu:     byte "{\"error\":{\"message\":\"GPU inference failed\"}}"
str_err_gpu_end:

str_sse_hdr:
    byte "HTTP/1.1 200 OK", 13, 10
    byte "Content-Type: text/event-stream", 13, 10
    byte "Cache-Control: no-cache", 13, 10
    byte "Connection: close", 13, 10, 13, 10
str_sse_hdr_end:

str_sse_pre:     byte "data: {\"id\":\"chatcmpl-m3\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"molmo3-8b\",\"choices\":[{\"index\":0,\"delta\":{"
str_sse_pre_end:
str_sse_ckey:    byte "\"content\":"
str_sse_ckey_end:
str_sse_mid:     byte "},\"finish_reason\":"
str_sse_mid_end:
str_sse_suf:     byte "}]}\n\n"
str_sse_suf_end:
str_sse_done:    byte "data: [DONE]\n\n"
str_sse_done_end:

str_cc_pre:      byte "{\"id\":\"chatcmpl-m3\",\"object\":\"chat.completion\",\"created\":0,\"model\":\"molmo3-8b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
str_cc_pre_end:
str_cc_mid:      byte "},\"finish_reason\":"
str_cc_mid_end:
str_cc_suf:      byte "}]}"
str_cc_suf_end:

align 0x1000
file_end:

// ============================================================================
// Zero-Initialized BSS (in-memory only, 0 bytes on disk!)
// ============================================================================
region bss, address=file_end
    g_req_buf:         reserve u64, align=8
    g_raw_img:         reserve u64, align=8
    g_rgba_buf:        reserve u64, align=8
    g_png_scr:         reserve u64, align=8
    g_prep_pixels:     reserve u64, align=8
    g_prep_scr:        reserve u64, align=8
    g_json_toks:       reserve u64, align=8
    g_str_scr:         reserve u64, align=8
    g_resp_buf:        reserve u64, align=8
    g_out_text:        reserve u64, align=8
    g_sys_buf:         reserve u64, align=8
    g_prompt_len:      reserve u32, align=4
    g_img_special_ids: reserve u32[6], align=4
    g_stat_buf:        reserve u8[144], align=8
    g_utf8_buf:        reserve u8[256], align=16
    g_pt_fmt:          reserve u8[64], align=16
    g_tok:             reserve tok.Tokenizer, align=16
    g_tok_scratch:     reserve u32[4096], align=16
    g_prompt_ids:      reserve u32[MAX_PROMPT_TOKS], align=16
    g_max_kv_buf:      reserve u32[MAX_PROMPT_TOKS], align=16
    g_pooling_buf:     reserve u32[6400], align=16
    g_pos_ids_buf:     reserve u32[19683], align=16
    g_eng:             reserve eng.M3Engine, align=16
    bss_end:
end
