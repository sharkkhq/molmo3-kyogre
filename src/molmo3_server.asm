// src/molmo3_server.asm — Bare-Metal Zero-Libc Molmo3-8B HTTP/SSE & Native MCP Server
// Standalone strict-W^X x86-64 ELF64 executable (zero libc, zero Vulkan, zero ROCm, zero ImageMagick).
// Drives discrete AMD Radeon RX 6700 XT directly via /dev/dri/renderD* and serves OpenCode V2 via:
//   - Native stdio MCP server (`--mcp`, lazy VRAM = 0 B when idle, auto-unload on idle timeout)
//   - OpenAI-compatible HTTP/SSE + REST + Streamable HTTP MCP (`/health`, `/v1/models`,
//     `/v1/chat/completions`, `/v1/inspect`, `/v1/point`, `/v1/unload`, `/mcp`)
//   - One-shot CLI (`--ask <image> <prompt>`, `--point <image> <target>`)
//
// Usage:
//   ./build/molmo3_server [options] <model.m3k> <tokenizer.m3t> [port=8090]

bits 64
org 0x400000

import "std/elf64_exe.asm" as elf_exe
import "std/abi/linux.asm" as sys
import "std/mem.asm" as mem
import "std/fmt.asm" as fmt
import "std/fmt_float.asm" as ff
import "std/math/f64_bits.asm" as fb
import "std/parse.asm" as prs
import "std/json.asm" as json
import "std/enc/codec.asm" as codec
import "std/net/http.asm" as http
import "std/os/linux.asm" as linux
import "std/os/net_linux.asm" as net
import "std/image/png.asm" as ipng
import "std/image/scale.asm" as iscale
import "std/image/metrics.asm" as im
import "std/image/geometry.asm" as ig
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
import "molmo3/mcp.asm" as mcp
import "molmo3/compare_bridge.asm" as cmpb

REQ_BUF_CAP     = 33554432          // 32 MiB HTTP / MCP request buffer
RAW_IMG_CAP     = 16777216          // 16 MiB raw encoded image bytes
RGBA_BUF_CAP    = 67108864          // 64 MiB RGBA8 (up to 4096x4096x4)
IMG_SCR_CAP     = 100663296         // 96 MiB image decode scratch (demand-paged, handles 12MP EXIF JPEGs)
PIXELS_CAP      = 20971520          // 20 MiB f32[9*729*640]
PREP_SCR_CAP    = 25165824          // 24 MiB image prep scratch
JSON_TOKS_CAP   = 65536             // 65,536 JSON DOM tokens (~1.5 MiB)
STR_SCR_CAP     = 16777216          // 16 MiB string unescape / base64 scratch
RESP_BUF_CAP    = 2097152           // 2 MiB HTTP / MCP response buffer (fits 6x-escaped 200 KB output + headers)
MAX_PROMPT_TOKS = 16384
MAX_GEN_CAP     = 2048
MCP_DEFAULT_IDLE_SEC = 300          // Auto-unload VRAM after 5 min idle in --mcp / --lazy mode
MAX_IDLE_SEC    = 86400000          // ~2.7 years cap so idle_timeout_sec * 1000 never overflows u64

// Single-turn multimodal inference request descriptor (80 bytes)
struct M3InferReq, layout=c
    sys_ptr:    u64                 // +0
    sys_len:    u64                 // +8
    img_ptr:    u64                 // +16
    img_len:    u64                 // +24
    user_ptr:   u64                 // +32
    user_len:   u64                 // +40
    max_toks:   u32                 // +48
    out_img_w:  u32                 // +52
    out_img_h:  u32                 // +56
    out_err:    u32                 // +60 (0=ok, 1=bad_img, 2=unsupported_img, 3=gpu_err)
    rgba_ptr:   u64                 // +64 optional pre-decoded RGBA8 (e.g. annotated compare composite)
    rgba_w:     u32                 // +72
    rgba_h:     u32                 // +76
end
assert M3InferReq.SIZE == 80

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

contract cstr_eq
    inputs    rdi, rsi
    outputs   rax
    clobbers  rax, rcx, rdx, flags
    stack_max 0
    stack_net 0
end

contract now_mono_ms
    inputs    none
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r11, flags
    stack_max 32
    stack_net 0
end

contract ensure_engine_loaded
    inputs    none
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm7, flags
    stack_max 1856
    stack_net 0
end

contract unload_engine
    inputs    none
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 224
    stack_net 0
end

contract check_idle_unload
    inputs    none
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 256
    stack_net 0
end

contract write_status_json
    inputs    rdi
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 128
    stack_net 0
end

contract write_point_json
    inputs    rdi, rsi, edx, ecx, r8
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 352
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

contract run_infer_single
    inputs    rdi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract handle_mcp_jsonrpc
    inputs    rdi, rsi, rdx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract handle_rest_inspect
    inputs    rdi, rsi, rdx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract handle_rest_point
    inputs    rdi, rsi, rdx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract save_png_file
    inputs    rdi, rsi, rdx, rcx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract parse_json_rect
    inputs    rdi, rsi, rdx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_net 0
end

contract parse_json_f64
    inputs    rdi, rsi
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract parse_json_ignore_array
    inputs    rdi, rsi, rdx
    outputs   rax, rdx
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_net 0
end

contract exec_analyze_common
    inputs    rdi, rsi, rdx, rcx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract exec_compare_common
    inputs    rdi, rsi, rdx, rcx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract handle_rest_compare
    inputs    rdi, rsi, rdx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
    stack_net 0
end

contract handle_rest_analyze
    inputs    rdi, rsi, rdx
    outputs   none
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, xmm0..xmm15, flags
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

contract run_mcp_stdio
    inputs    none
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
        cmp dword [rel g_log_stderr], 0
        je .log_fd_ok
        mov edi, sys.STDERR
    .log_fd_ok:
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

cstr_eq:
    xor ecx, ecx
.lp:
    movzx eax, byte [rdi + rcx]
    movzx edx, byte [rsi + rcx]
    cmp eax, edx
    jne .ne
    test eax, eax
    jz .eq
    inc rcx
    jmp .lp
.eq:
    mov eax, 1
    ret
.ne:
    xor eax, eax
    ret

// now_mono_ms() -> rax = CLOCK_MONOTONIC milliseconds
now_mono_ms:
    frame save locals(ts: sys.Timespec), align 16
        mov edi, sys.CLOCK_MONOTONIC
        lea rsi, [rsp + frame.ts]
        call linux.clock_gettime
        mov rax, [rsp + frame.ts + sys.Timespec.tv_nsec]
        xor edx, edx
        mov ecx, 1000000
        div rcx
        mov rcx, [rsp + frame.ts + sys.Timespec.tv_sec]
        imul rcx, 1000
        add rax, rcx
    end
    ret

// ensure_engine_loaded() -> rax=1 ok / 0 fail
// Lazily initializes Molmo3 weights on discrete RX 6700 XT VRAM if unloaded.
ensure_engine_loaded:
    frame save align 16
        cmp dword [rel g_eng_loaded], 0
        jne .already
        lea rdi, [rel msg_loading]
        mov esi, msg_loading_end - msg_loading
        call log_str
        lea rdi, [rel g_eng]
        mov rsi, [rel g_model_path]
        mov rdx, [rel g_dev_path]
        call eng.m3_engine_init_dev
        test rax, rax
        jz .fail

        // Populate Molmo3 image special token IDs from engine header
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
        mov dword [rel g_eng_loaded], 1
    .already:
        call now_mono_ms
        mov [rel g_last_activity_ms], rax
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// unload_engine() — releases all RX 6700 XT VRAM BOs and DRM fd back to 0 bytes
unload_engine:
    frame save align 16
        cmp dword [rel g_eng_loaded], 0
        je .done
        lea rdi, [rel g_eng]
        call eng.m3_engine_destroy
        mov dword [rel g_eng_loaded], 0
    .done:
    end
    ret

// check_idle_unload() — auto-unloads VRAM if idle_timeout_sec > 0 and elapsed >= timeout
check_idle_unload:
    frame save rbx, align 16
        cmp dword [rel g_eng_loaded], 0
        je .done
        mov rbx, [rel g_idle_timeout_sec]
        test rbx, rbx
        jz .done
        cmp rbx, MAX_IDLE_SEC
        jbe .cap_ok
        mov ebx, MAX_IDLE_SEC
    .cap_ok:
        imul rbx, 1000
        call now_mono_ms
        sub rax, [rel g_last_activity_ms]
        cmp rax, rbx
        jb .done
        call unload_engine
    .done:
    end
    ret

// write_status_json(rdi=json.JsonWriter* jw)
// Emits {"status":"ok","engine":"molmo3-sapphire-rdna2","loaded":...,"idle_timeout_sec":...,
//        "render_node":...,"device_id":...,"cu_count":...,"vram_mib":...,
//        "last_ttft_ms":...,"last_decode_ms":...,"last_prompt_tokens":...,"last_completion_tokens":...}
write_status_json:
    frame save rbx, align 16
        mov rbx, rdi
        lea rsi, [rel str_st_pre]
        mov edx, str_st_pre_end - str_st_pre
        call json.writer_raw

        mov rdi, rbx
        mov esi, [rel g_eng_loaded]
        call json.writer_bool

        mov rdi, rbx
        lea rsi, [rel str_st_idle]
        mov edx, str_st_idle_end - str_st_idle
        call json.writer_raw
        mov rdi, rbx
        mov rsi, [rel g_idle_timeout_sec]
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_st_node]
        mov edx, str_st_node_end - str_st_node
        call json.writer_raw
        xor esi, esi
        cmp dword [rel g_eng_loaded], 0
        je .node_w
        mov rsi, [rel g_eng + eng.M3Engine.dev + amdgpu.AmdgpuDevice._pad0]
    .node_w:
        mov rdi, rbx
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_st_devid]
        mov edx, str_st_devid_end - str_st_devid
        call json.writer_raw
        xor esi, esi
        cmp dword [rel g_eng_loaded], 0
        je .devid_w
        mov esi, [rel g_eng + eng.M3Engine.dev + amdgpu.AmdgpuDevice.device_id]
    .devid_w:
        mov rdi, rbx
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_st_cu]
        mov edx, str_st_cu_end - str_st_cu
        call json.writer_raw
        xor esi, esi
        cmp dword [rel g_eng_loaded], 0
        je .cu_w
        mov esi, [rel g_eng + eng.M3Engine.dev + amdgpu.AmdgpuDevice.cu_count]
    .cu_w:
        mov rdi, rbx
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_st_vram]
        mov edx, str_st_vram_end - str_st_vram
        call json.writer_raw
        xor esi, esi
        cmp dword [rel g_eng_loaded], 0
        je .vram_w
        mov rsi, [rel g_eng + eng.M3Engine.dev + amdgpu.AmdgpuDevice.vram_bytes]
        shr rsi, 20
    .vram_w:
        mov rdi, rbx
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_st_ttft]
        mov edx, str_st_ttft_end - str_st_ttft
        call json.writer_raw
        mov rdi, rbx
        mov rsi, [rel g_last_ttft_ms]
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_st_dec]
        mov edx, str_st_dec_end - str_st_dec
        call json.writer_raw
        mov rdi, rbx
        mov rsi, [rel g_last_decode_ms]
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_st_ptok]
        mov edx, str_st_ptok_end - str_st_ptok
        call json.writer_raw
        mov rdi, rbx
        mov esi, [rel g_last_prompt_toks]
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_st_ctok]
        mov edx, str_st_ctok_end - str_st_ctok
        call json.writer_raw
        mov rdi, rbx
        mov esi, [rel g_last_comp_toks]
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_rbrace]
        mov edx, 1
        call json.writer_raw
    end
    ret

// write_point_json(rdi=text_ptr, rsi=text_len, edx=img_w, ecx=img_h, r8=json.JsonWriter* jw)
// Emits {"width":W,"height":H,"points":[...],"count":N,"text":"...","ttft_ms":...,"decode_ms":...}
write_point_json:
    frame save rbx, r12, r13, r14, r15, align 16
        mov r12, rdi                // text
        mov r13, rsi                // text_len
        mov r14d, edx               // img_w
        mov r15d, ecx               // img_h
        mov rbx, r8                 // jw

        mov rdi, rbx
        lea rsi, [rel str_pt_pre]
        mov edx, str_pt_pre_end - str_pt_pre
        call json.writer_raw
        mov rdi, rbx
        mov esi, r14d
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_pt_h]
        mov edx, str_pt_h_end - str_pt_h
        call json.writer_raw
        mov rdi, rbx
        mov esi, r15d
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_pt_arr]
        mov edx, str_pt_arr_end - str_pt_arr
        call json.writer_raw

        mov rdi, r12
        mov rsi, r13
        mov rdx, rbx
        call mcp.mcp_parse_points_json
        mov r14, rax                // point_count

        mov rdi, rbx
        lea rsi, [rel str_pt_cnt]
        mov edx, str_pt_cnt_end - str_pt_cnt
        call json.writer_raw
        mov rdi, rbx
        mov rsi, r14
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_pt_txt]
        mov edx, str_pt_txt_end - str_pt_txt
        call json.writer_raw
        mov rdi, rbx
        mov rsi, r12
        mov rdx, r13
        call json.writer_string

        mov rdi, rbx
        lea rsi, [rel str_pt_ttft]
        mov edx, str_pt_ttft_end - str_pt_ttft
        call json.writer_raw
        mov rdi, rbx
        mov rsi, [rel g_last_ttft_ms]
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_pt_dec]
        mov edx, str_pt_dec_end - str_pt_dec
        call json.writer_raw
        mov rdi, rbx
        mov rsi, [rel g_last_decode_ms]
        call json.writer_u64

        mov rdi, rbx
        lea rsi, [rel str_rbrace]
        mov edx, 1
        call json.writer_raw
    end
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
        mov esi, RESP_BUF_CAP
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
        jb .chk_file_slash
        cmp dword [rbx], 0x61636f6c     // "loca"
        jne .chk_file_slash
        cmp dword [rbx + 4], 0x736f686c // "lhos"
        jne .chk_file_slash
        cmp byte [rbx + 8], 0x74        // 't'
        jne .chk_file_slash
        cmp byte [rbx + 9], 0x2f        // '/'
        jne .chk_file_slash
        add rbx, 9
        sub r12, 9
    .chk_file_slash:
        test r12, r12
        jz .fail_early
        cmp byte [rbx], '/'
        jne .fail_early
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
    frame save rbx, r12, r13, r14, r15, locals(doc: json.JsonDoc, fd: i64, stream: u32, max_toks: u32, n_img_toks: u32, has_sys: u32, sys_len: u64, prev_role: u32, msg_idx: i32, part_idx: i32, img_w: u32, img_h: u32, prep: imgp.M3PrepParams, lay: imgp.M3ImageLayout, utf8_len: u64, gen_cnt: u32, finish_len: u32, in_pt_list: u32, step_done: u32, cur_tok: i64, total_out: u64, t_start_ms: u64, t_pref_ms: u64, jw: json.JsonWriter), align 16
        mov [rsp + frame.fd], rdi
        mov dword [rsp + frame.stream], 0
        mov dword [rsp + frame.max_toks], 512
        mov dword [rsp + frame.n_img_toks], 0
        mov dword [rsp + frame.has_sys], 0
        mov qword [rsp + frame.sys_len], 0
        mov dword [rsp + frame.prev_role], 0    // 0=none, 1=user, 2=assistant
        mov dword [rel g_prompt_len], 0

        // 1. Parse JSON request body BEFORE loading VRAM (bad JSON fails fast at 0 B VRAM)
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
        test eax, eax
        js .err_bad_json
        mov [rsp + frame.msg_idx], eax

        // Request JSON validated -> start timer & ensure discrete GPU engine is loaded (--lazy)
        call now_mono_ms
        mov [rsp + frame.t_start_ms], rax
        call ensure_engine_loaded
        test rax, rax
        jz .err_gpu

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
        mov r9d, IMG_SCR_CAP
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
        test rax, rax
        jz .err_bad_json
        lea rdi, [rel str_tpl_asst]
        mov esi, str_tpl_asst_end - str_tpl_asst
        call append_text_tokens
        test rax, rax
        jz .err_bad_json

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
        call now_mono_ms
        mov [rsp + frame.t_pref_ms], rax
        sub rax, [rsp + frame.t_start_ms]
        mov [rel g_last_ttft_ms], rax
        mov eax, [rel g_prompt_len]
        mov [rel g_last_prompt_toks], eax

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
        lea r8, [r13 + rdx]
        cmp r8, 256
        ja .gen_stop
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
        // Record decode timing & update idle activity timestamp
        call now_mono_ms
        mov [rel g_last_activity_ms], rax
        sub rax, [rsp + frame.t_pref_ms]
        mov [rel g_last_decode_ms], rax
        mov eax, [rsp + frame.gen_cnt]
        mov [rel g_last_comp_toks], eax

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
        mov edx, 1572864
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
        lea rsi, [rel str_cc_usage]
        mov edx, str_cc_usage_end - str_cc_usage
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov esi, [rel g_last_prompt_toks]
        call json.writer_u64
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_cc_ctok]
        mov edx, str_cc_ctok_end - str_cc_ctok
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov esi, [rel g_last_comp_toks]
        call json.writer_u64
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_cc_ttok]
        mov edx, str_cc_ttok_end - str_cc_ttok
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov esi, [rel g_last_prompt_toks]
        add esi, [rel g_last_comp_toks]
        call json.writer_u64
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_cc_tim]
        mov edx, str_cc_tim_end - str_cc_tim
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_last_ttft_ms]
        call json.writer_u64
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_cc_dec]
        mov edx, str_cc_dec_end - str_cc_dec
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_last_decode_ms]
        call json.writer_u64
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_cc_end]
        mov edx, str_cc_end_end - str_cc_end
        call json.writer_raw
        cmp dword [rsp + frame.jw + json.JsonWriter.err], 0
        jne .err_gpu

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

// ============================================================================
// Unified Single-Turn Multimodal Inference (shared by MCP, REST, and CLI)
// run_infer_single(rdi=M3InferReq* req) -> rax=out_text_len in g_out_text, or -1 on error
// ============================================================================
run_infer_single:
    frame save rbx, r12, r13, r14, r15, locals(prep: imgp.M3PrepParams, lay: imgp.M3ImageLayout, t_start_ms: u64, t_pref_ms: u64, cur_tok: i64, total_out: u64, n_img_toks: u32, gen_cnt: u32, in_pt_list: u32, step_done: u32), align 16
        mov rbx, rdi                // req*
        mov dword [rbx + M3InferReq.out_img_w], 0
        mov dword [rbx + M3InferReq.out_img_h], 0
        mov dword [rbx + M3InferReq.out_err], 0
        mov dword [rsp + frame.n_img_toks], 0
        mov dword [rel g_prompt_len], 0

        call now_mono_ms
        mov [rsp + frame.t_start_ms], rax

        // Optional pre-decoded RGBA8 buffer (used by compare composite -> Molmo3 VLM, zero disk I/O!)
        cmp qword [rbx + M3InferReq.rgba_ptr], 0
        je .chk_src_img
        mov eax, [rbx + M3InferReq.rgba_w]
        mov edx, [rbx + M3InferReq.rgba_h]
        test eax, eax
        jz .err_bad_img
        test edx, edx
        jz .err_bad_img
        mov [rbx + M3InferReq.out_img_w], eax
        mov [rbx + M3InferReq.out_img_h], edx
        jmp .load_gpu

    .chk_src_img:
        // Validate & decode optional image on CPU BEFORE loading VRAM (fails fast at 0 B VRAM)
        mov rdi, [rbx + M3InferReq.img_ptr]
        mov rsi, [rbx + M3InferReq.img_len]
        test rdi, rdi
        jz .load_gpu
        test rsi, rsi
        jz .load_gpu

        call load_image_source
        test rax, rax
        jz .err_bad_img

        mov rsi, rax
        mov rdi, [rel g_raw_img]
        mov rdx, [rel g_rgba_buf]
        mov ecx, RGBA_BUF_CAP
        mov r8, [rel g_png_scr]
        mov r9d, IMG_SCR_CAP
        call imgdec.m3_decode_image_rgba
        test rax, rax
        jz .err_unsup_img
        mov [rbx + M3InferReq.out_img_w], eax
        mov [rbx + M3InferReq.out_img_h], edx

    .load_gpu:
        call ensure_engine_loaded
        test rax, rax
        jz .err_gpu

        // Open user turn: "<|im_start|>user\n"
        lea rdi, [rel str_tpl_user]
        mov esi, str_tpl_user_end - str_tpl_user
        call append_text_tokens
        test rax, rax
        jz .err_gpu

        // Optional image (placed FIRST per Molmo3 training template!)
        cmp dword [rbx + M3InferReq.out_img_w], 0
        je .no_img

        cmp dword [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.vit_grid], imgp.M3_GRID
        jne .err_unsup_img

        mov rax, [rbx + M3InferReq.rgba_ptr]
        test rax, rax
        jnz .have_rgba_ptr
        mov rax, [rel g_rgba_buf]
    .have_rgba_ptr:
        mov [rsp + frame.prep + imgp.M3PrepParams.rgba], rax
        mov eax, [rbx + M3InferReq.out_img_w]
        mov [rsp + frame.prep + imgp.M3PrepParams.width], eax
        mov eax, [rbx + M3InferReq.out_img_h]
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

        lea rdi, [rsp + frame.lay]
        lea rsi, [rel g_img_special_ids]
        mov edx, [rel g_prompt_len]
        lea r8, [rel g_prompt_ids]
        lea rdx, [r8 + rdx * 4]
        mov ecx, MAX_PROMPT_TOKS
        sub ecx, [rel g_prompt_len]
        call imgp.m3_emit_image_tokens
        test rax, rax
        js .err_gpu
        add [rel g_prompt_len], eax

    .no_img:
        // Optional system prompt folded before user text
        mov rdi, [rbx + M3InferReq.sys_ptr]
        mov rsi, [rbx + M3InferReq.sys_len]
        test rdi, rdi
        jz .user_txt
        test rsi, rsi
        jz .user_txt
        call append_text_tokens
        test rax, rax
        jz .err_gpu
        lea rdi, [rel str_sys_sep]
        mov esi, 2
        call append_text_tokens
        test rax, rax
        jz .err_gpu

    .user_txt:
        mov rdi, [rbx + M3InferReq.user_ptr]
        mov rsi, [rbx + M3InferReq.user_len]
        test rdi, rdi
        jz .close_turn
        test rsi, rsi
        jz .close_turn
        call append_text_tokens
        test rax, rax
        jz .err_gpu

    .close_turn:
        lea rdi, [rel str_tpl_end]
        mov esi, str_tpl_end_end - str_tpl_end
        call append_text_tokens
        test rax, rax
        jz .err_gpu
        lea rdi, [rel str_tpl_asst]
        mov esi, str_tpl_asst_end - str_tpl_asst
        call append_text_tokens
        test rax, rax
        jz .err_gpu

        // Build hybrid mask & prefill
        lea rdi, [rel g_prompt_ids]
        mov esi, [rel g_prompt_len]
        lea rdx, [rel g_max_kv_buf]
        call build_hybrid_mask

        lea rdi, [rel g_eng]
        lea rsi, [rel g_prompt_ids]
        lea rdx, [rel g_max_kv_buf]
        mov ecx, [rel g_prompt_len]
        mov r8d, [rsp + frame.n_img_toks]
        call eng.m3_engine_prefill
        test rax, rax
        js .err_gpu
        mov [rsp + frame.cur_tok], rax

        call now_mono_ms
        mov [rsp + frame.t_pref_ms], rax
        sub rax, [rsp + frame.t_start_ms]
        mov [rel g_last_ttft_ms], rax
        mov eax, [rel g_prompt_len]
        mov [rel g_last_prompt_toks], eax

        mov qword [rsp + frame.total_out], 0
        mov dword [rsp + frame.gen_cnt], 0
        mov dword [rsp + frame.in_pt_list], 0

        // Clamp max_toks into [1, MAX_GEN_CAP]
        mov r14d, [rbx + M3InferReq.max_toks]
        test r14d, r14d
        jnz .mt_nz
        mov r14d, 256
    .mt_nz:
        cmp r14d, MAX_GEN_CAP
        jbe .gen_lp
        mov r14d, MAX_GEN_CAP

    .gen_lp:
        mov r12, [rsp + frame.cur_tok]
        mov dword [rsp + frame.step_done], 0
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.eos_id]
        je .gen_stop
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.pad_id]
        je .gen_stop

        // Phase 2 grounding token handling
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.pt_patch_id]
        je .gen_next
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.center_patch_id]
        je .gen_next
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.pt_sub_id]
        je .gen_next
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.seg_mask_id]
        je .gen_next
        cmp r12d, [rel g_eng + eng.M3Engine.hdr + m3k.M3kHeader.pt_loc_id]
        jne .gen_normal

        inc dword [rsp + frame.gen_cnt]
        cmp [rsp + frame.gen_cnt], r14d
        jae .gen_stop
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
        mov edx, [rbx + M3InferReq.out_img_w]
        mov ecx, [rbx + M3InferReq.out_img_h]
        mov r8d, [rsp + frame.in_pt_list]
        call format_point_xy
        test rax, rax
        jz .gen_lp
        mov dword [rsp + frame.in_pt_list], 1
        mov rdx, rax
        lea rax, [rel g_pt_fmt]
        jmp .append_out

    .gen_normal:
        lea rdi, [rel g_tok]
        mov esi, r12d
        call tok.tok_decode
        test rdx, rdx
        jz .gen_next
        cmp dword [rsp + frame.in_pt_list], 0
        je .append_out
        movzx ecx, byte [rax]
        cmp cl, 34
        je .clr_pt
        cmp cl, 62
        jne .append_out
    .clr_pt:
        mov dword [rsp + frame.in_pt_list], 0

    .append_out:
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
        cmp [rsp + frame.gen_cnt], r14d
        jae .gen_stop
        lea rdi, [rel g_eng]
        mov esi, r12d
        call eng.m3_engine_decode_step
        test rax, rax
        js .gen_stop
        mov [rsp + frame.cur_tok], rax
        jmp .gen_lp

    .gen_stop:
        call now_mono_ms
        mov [rel g_last_activity_ms], rax
        sub rax, [rsp + frame.t_pref_ms]
        mov [rel g_last_decode_ms], rax
        mov eax, [rsp + frame.gen_cnt]
        mov [rel g_last_comp_toks], eax
        mov rax, [rsp + frame.total_out]
        jmp .done

    .err_bad_img:
        mov dword [rbx + M3InferReq.out_err], 1
        mov rax, -1
        jmp .done
    .err_unsup_img:
        mov dword [rbx + M3InferReq.out_err], 2
        mov rax, -1
        jmp .done
    .err_gpu:
        mov dword [rbx + M3InferReq.out_err], 3
        mov rax, -1
    .done:
    end
    ret

// ============================================================================
// Shared MCP JSON-RPC 2.0 Dispatcher (stdio `--mcp` AND HTTP `POST /mcp`)
// handle_mcp_jsonrpc(rdi=body, rsi=len, rdx=json.JsonWriter* out_jw)
//   -> rax = 1 (response written), 0 (notification, send nothing), -1 (shutdown response written)
// ============================================================================
handle_mcp_jsonrpc:
    frame save rbx, r12, r13, r14, r15, locals(doc: json.JsonDoc, id_buf: u8[128], pver_buf: u8[64], req: M3InferReq, inner_jw: json.JsonWriter, out_jw: u64, id_len: u64, params_tok: i32, args_tok: i32, meth_tok: i32, name_tok: i32, is_shut: u32, _p0: u32), align 16
        mov [rsp + frame.out_jw], rdx
        mov qword [rsp + frame.id_len], 0
        mov dword [rsp + frame.is_shut], 0

        // Parse JSON-RPC envelope
        mov rdx, [rel g_json_toks]
        mov ecx, JSON_TOKS_CAP
        lea r8, [rsp + frame.doc]
        call json.parse
        test rax, rax
        jz .err_parse

        // Extract raw JSON id (0 -> notification, <0 -> invalid/oversized id)
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rsp + frame.id_buf]
        mov ecx, 128
        call mcp.mcp_extract_id
        test rax, rax
        js .err_inv_req
        mov [rsp + frame.id_len], rax

        // Validate JSON-RPC 2.0 version ("jsonrpc": "2.0")
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_jsonrpc]
        call json.object_get
        test rax, rax
        js .err_inv_req
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        lea rdx, [rel str_v_20]
        call json.token_equals
        test rax, rax
        jz .err_inv_req

        // Extract "method"
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_method]
        call json.object_get
        test rax, rax
        js .err_inv_req
        mov [rsp + frame.meth_tok], eax

        // Optional "params" object
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_params]
        call json.object_get
        mov [rsp + frame.params_tok], eax

        // 1. Notifications (absent "id") produce no response per JSON-RPC 2.0
        cmp qword [rsp + frame.id_len], 0
        je .ret_notif

        // 2. initialize
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.meth_tok]
        lea rdx, [rel str_m_init]
        call json.token_equals
        test rax, rax
        jz .chk_ping

        xor r12, r12                // pver_ptr = 0
        xor r13, r13                // pver_len = 0
        mov esi, [rsp + frame.params_tok]
        test esi, esi
        js .do_init
        lea rdi, [rsp + frame.doc]
        lea rdx, [rel str_k_pver]
        call json.object_get
        test rax, rax
        js .do_init
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        lea rdx, [rsp + frame.pver_buf]
        mov ecx, 64
        call json.unescape
        test rax, rax
        jle .do_init
        lea r12, [rsp + frame.pver_buf]
        mov r13, rax
    .do_init:
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov rdx, r12
        mov rcx, r13
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_initialize
        mov eax, 1
        jmp .done

    .chk_ping:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.meth_tok]
        lea rdx, [rel str_m_ping]
        call json.token_equals
        test rax, rax
        jz .chk_shut
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov rdx, [rsp + frame.out_jw]
        call mcp.mcp_build_empty_ok
        mov eax, 1
        jmp .done

    .chk_shut:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.meth_tok]
        lea rdx, [rel str_m_shut]
        call json.token_equals
        test rax, rax
        jz .chk_tlist
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov rdx, [rsp + frame.out_jw]
        call mcp.mcp_build_empty_ok
        mov rax, -1
        jmp .done

    .chk_tlist:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.meth_tok]
        lea rdx, [rel str_m_tlist]
        call json.token_equals
        test rax, rax
        jz .chk_tcall
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov rdx, [rsp + frame.out_jw]
        call mcp.mcp_build_tools_list
        mov eax, 1
        jmp .done

    .chk_tcall:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.meth_tok]
        lea rdx, [rel str_m_tcall]
        call json.token_equals
        test rax, rax
        jz .err_method

        mov esi, [rsp + frame.params_tok]
        test esi, esi
        js .err_params
        lea rdi, [rsp + frame.doc]
        lea rdx, [rel str_k_name]
        call json.object_get
        test rax, rax
        js .err_params
        mov [rsp + frame.name_tok], eax

        // Optional params.arguments
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.params_tok]
        lea rdx, [rel str_k_args]
        call json.object_get
        mov [rsp + frame.args_tok], eax

        // ---- Tool: status ----
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.name_tok]
        lea rdx, [rel str_tool_status]
        call json.token_equals
        test rax, rax
        jz .t_chk_unload

        lea rdi, [rsp + frame.inner_jw]
        mov rsi, [rel g_out_text]
        mov edx, 65536
        call json.writer_init
        lea rdi, [rsp + frame.inner_jw]
        call write_status_json
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov rdx, [rel g_out_text]
        mov rcx, [rsp + frame.inner_jw + json.JsonWriter.len]
        xor r8d, r8d
        mov r9, [rsp + frame.out_jw]
        call mcp.mcp_build_tool_text
        mov eax, 1
        jmp .done

        // ---- Tool: unload ----
    .t_chk_unload:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.name_tok]
        lea rdx, [rel str_tool_unload]
        call json.token_equals
        test rax, rax
        jz .t_chk_infer
        call unload_engine
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        lea rdx, [rel str_unloaded_body]
        mov ecx, str_unloaded_body_end - str_unloaded_body
        xor r8d, r8d
        mov r9, [rsp + frame.out_jw]
        call mcp.mcp_build_tool_text
        mov eax, 1
        jmp .done

    .t_chk_infer:
        // Zero M3InferReq for inspect / ocr / point / ask
        lea rdi, [rsp + frame.req]
        mov esi, M3InferReq.SIZE
        call mem.zero
        mov dword [rsp + frame.req + M3InferReq.max_toks], 256

        // Read optional args.max_tokens
        mov ebx, [rsp + frame.args_tok]
        test ebx, ebx
        js .err_params
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_k_max_tokens]
        call json.object_get
        test rax, rax
        js .arg_img
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .arg_img
        test edx, edx
        jz .arg_img
        mov [rsp + frame.req + M3InferReq.max_toks], edx

    .arg_img:
        // Read optional args.image -> g_str_scr + 0 (up to 8 MiB)
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_k_image]
        call json.object_get
        test rax, rax
        js .dispatch_infer_tool
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        mov rdx, [rel g_str_scr]
        mov ecx, 8388608
        call json.unescape
        test rax, rax
        jle .dispatch_infer_tool
        mov rdx, [rel g_str_scr]
        mov [rsp + frame.req + M3InferReq.img_ptr], rdx
        mov [rsp + frame.req + M3InferReq.img_len], rax

    .dispatch_infer_tool:
        // ---- Tool: inspect ----
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.name_tok]
        lea rdx, [rel str_tool_inspect]
        call json.token_equals
        test rax, rax
        jz .t_chk_ocr

        cmp qword [rsp + frame.req + M3InferReq.img_len], 0
        je .err_missing_img
        lea rax, [rel str_sys_qa]
        mov [rsp + frame.req + M3InferReq.sys_ptr], rax
        mov qword [rsp + frame.req + M3InferReq.sys_len], str_sys_qa_end - str_sys_qa
        // Optional prompt (default UI QA prompt)
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_k_prompt]
        call json.object_get
        test rax, rax
        js .insp_def
        mov r12, [rel g_str_scr]
        add r12, 8388608
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        mov rdx, r12
        mov ecx, 4194304
        call json.unescape
        test rax, rax
        jle .insp_def
        mov [rsp + frame.req + M3InferReq.user_ptr], r12
        mov [rsp + frame.req + M3InferReq.user_len], rax
        jmp .run_text_tool
    .insp_def:
        lea rax, [rel str_def_inspect]
        mov [rsp + frame.req + M3InferReq.user_ptr], rax
        mov qword [rsp + frame.req + M3InferReq.user_len], str_def_inspect_end - str_def_inspect
        jmp .run_text_tool

        // ---- Tool: ocr ----
    .t_chk_ocr:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.name_tok]
        lea rdx, [rel str_tool_ocr]
        call json.token_equals
        test rax, rax
        jz .t_chk_point

        cmp qword [rsp + frame.req + M3InferReq.img_len], 0
        je .err_missing_img
        lea rax, [rel str_sys_ocr]
        mov [rsp + frame.req + M3InferReq.sys_ptr], rax
        mov qword [rsp + frame.req + M3InferReq.sys_len], str_sys_ocr_end - str_sys_ocr
        // Build OCR prompt (base + optional region_hint)
        mov r12, [rel g_str_scr]
        add r12, 8388608
        mov rdi, r12
        lea rsi, [rel str_def_ocr]
        mov edx, str_def_ocr_end - str_def_ocr
        call mem.copy
        mov r13, str_def_ocr_end - str_def_ocr
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_k_region]
        call json.object_get
        test rax, rax
        js .ocr_go
        mov byte [r12 + r13], ' '
        inc r13
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        lea rdx, [r12 + r13]
        mov ecx, 65536
        call json.unescape
        test rax, rax
        jle .ocr_go
        add r13, rax
    .ocr_go:
        mov [rsp + frame.req + M3InferReq.user_ptr], r12
        mov [rsp + frame.req + M3InferReq.user_len], r13
        jmp .run_text_tool

        // ---- Tool: point ----
    .t_chk_point:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.name_tok]
        lea rdx, [rel str_tool_point]
        call json.token_equals
        test rax, rax
        jz .t_chk_ask

        cmp qword [rsp + frame.req + M3InferReq.img_len], 0
        je .err_missing_img
        // Default max_tokens=96 for pointing if caller didn't override
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_k_max_tokens]
        call json.object_get
        test rax, rax
        jns .pt_mt_ok
        mov dword [rsp + frame.req + M3InferReq.max_toks], 96
    .pt_mt_ok:
        // Required args.target
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_k_target]
        call json.object_get
        test rax, rax
        js .err_missing_tgt
        mov r12, [rel g_str_scr]
        add r12, 8388608
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        lea rdx, [r12 + 9]              // leave room to prepend "Point to "
        mov ecx, 65536
        call json.unescape
        test rax, rax
        jle .err_missing_tgt
        // If target already starts with "Point" or "point", pass as-is; else prepend "Point to "
        cmp rax, 5
        jb .pt_prepend
        mov ecx, [r12 + 9]
        or ecx, 0x20202020              // lowercase 4 bytes
        cmp ecx, 0x6e696f70             // "poin"
        jne .pt_prepend
        cmp byte [r12 + 13], 't'
        je .pt_asis
        cmp byte [r12 + 13], 'T'
        je .pt_asis
    .pt_prepend:
        mov r13, rax
        mov rdi, r12
        lea rsi, [rel str_pt_pfx]
        mov edx, 9
        call mem.copy
        lea rax, [r13 + 9]
        mov [rsp + frame.req + M3InferReq.user_ptr], r12
        mov [rsp + frame.req + M3InferReq.user_len], rax
        jmp .pt_run
    .pt_asis:
        lea rdx, [r12 + 9]
        mov [rsp + frame.req + M3InferReq.user_ptr], rdx
        mov [rsp + frame.req + M3InferReq.user_len], rax
    .pt_run:
        // NO system prompt so Molmo3's native pointing head emits <points> tags!
        lea rdi, [rsp + frame.req]
        call run_infer_single
        test rax, rax
        js .tool_infer_err
        mov r14, rax                    // raw output text len in g_out_text

        // Format structured JSON {width, height, points, count, text, ttft_ms, decode_ms} into g_str_scr+13631488
        mov r15, [rel g_str_scr]
        add r15, 13631488
        lea rdi, [rsp + frame.inner_jw]
        mov rsi, r15
        mov edx, 1048576
        call json.writer_init
        mov rdi, [rel g_out_text]
        mov rsi, r14
        mov edx, [rsp + frame.req + M3InferReq.out_img_w]
        mov ecx, [rsp + frame.req + M3InferReq.out_img_h]
        lea r8, [rsp + frame.inner_jw]
        call write_point_json
        cmp dword [rsp + frame.inner_jw + json.JsonWriter.err], 0
        jne .err_internal

        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov rdx, r15
        mov rcx, [rsp + frame.inner_jw + json.JsonWriter.len]
        xor r8d, r8d
        mov r9, [rsp + frame.out_jw]
        call mcp.mcp_build_tool_text
        test rax, rax
        jz .err_internal
        mov eax, 1
        jmp .done

        // ---- Tool: ask ----
    .t_chk_ask:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.name_tok]
        lea rdx, [rel str_tool_ask]
        call json.token_equals
        test rax, rax
        jz .t_chk_compare

        // Required args.prompt
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_k_prompt]
        call json.object_get
        test rax, rax
        js .err_missing_prompt
        mov r12, [rel g_str_scr]
        add r12, 8388608
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        mov rdx, r12
        mov ecx, 4194304
        call json.unescape
        test rax, rax
        jle .err_missing_prompt
        mov [rsp + frame.req + M3InferReq.user_ptr], r12
        mov [rsp + frame.req + M3InferReq.user_len], rax

        // Optional args.system
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        lea rdx, [rel str_r_system]
        call json.object_get
        test rax, rax
        js .run_text_tool
        mov r13, [rel g_str_scr]
        add r13, 12582912
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        mov rdx, r13
        mov ecx, 1048576
        call json.unescape
        test rax, rax
        jle .run_text_tool
        mov [rsp + frame.req + M3InferReq.sys_ptr], r13
        mov [rsp + frame.req + M3InferReq.sys_len], rax
        jmp .run_text_tool

        // ---- Tool: compare ----
    .t_chk_compare:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.name_tok]
        lea rdx, [rel str_tool_compare]
        call json.token_equals
        test rax, rax
        jz .t_chk_analyze
        mov r15, [rel g_str_scr]
        add r15, 13631488
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        mov rdx, r15
        mov ecx, 1048576
        call exec_compare_common
        test rax, rax
        js .cmp_mcp_err
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov rdx, r15
        mov rcx, rax
        xor r8d, r8d
        mov r9, [rsp + frame.out_jw]
        call mcp.mcp_build_tool_text
        test rax, rax
        jz .err_internal
        mov eax, 1
        jmp .done

        // ---- Tool: analyze ----
    .t_chk_analyze:
        lea rdi, [rsp + frame.doc]
        mov esi, [rsp + frame.name_tok]
        lea rdx, [rel str_tool_analyze]
        call json.token_equals
        test rax, rax
        jz .err_unk_tool
        mov r15, [rel g_str_scr]
        add r15, 13631488
        lea rdi, [rsp + frame.doc]
        mov esi, ebx
        mov rdx, r15
        mov ecx, 1048576
        call exec_analyze_common
        test rax, rax
        js .cmp_mcp_err
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov rdx, r15
        mov rcx, rax
        xor r8d, r8d
        mov r9, [rsp + frame.out_jw]
        call mcp.mcp_build_tool_text
        test rax, rax
        jz .err_internal
        mov eax, 1
        jmp .done

    .cmp_mcp_err:
        cmp rax, -1
        je .err_params
        lea rdx, [rel str_err_gpu_txt]
        mov ecx, str_err_gpu_txt_end - str_err_gpu_txt
        cmp rax, -2
        jne .cmp_me3
        lea rdx, [rel str_err_img_txt]
        mov ecx, str_err_img_txt_end - str_err_img_txt
        jmp .emit_terr
    .cmp_me3:
        cmp rax, -3
        jne .cmp_me4
        lea rdx, [rel str_err_fmt_txt]
        mov ecx, str_err_fmt_txt_end - str_err_fmt_txt
        jmp .emit_terr
    .cmp_me4:
        cmp rax, -4
        jne .emit_terr
        lea rdx, [rel str_err_dim_txt]
        mov ecx, str_err_dim_txt_end - str_err_dim_txt
        jmp .emit_terr

    .run_text_tool:
        lea rdi, [rsp + frame.req]
        call run_infer_single
        test rax, rax
        js .tool_infer_err
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov rdx, [rel g_out_text]
        mov rcx, rax
        xor r8d, r8d
        mov r9, [rsp + frame.out_jw]
        call mcp.mcp_build_tool_text
        test rax, rax
        jz .err_internal
        mov eax, 1
        jmp .done

    .tool_infer_err:
        mov eax, [rsp + frame.req + M3InferReq.out_err]
        lea rdx, [rel str_err_gpu_txt]
        mov ecx, str_err_gpu_txt_end - str_err_gpu_txt
        cmp eax, 1
        jne .chk_e2
        lea rdx, [rel str_err_img_txt]
        mov ecx, str_err_img_txt_end - str_err_img_txt
        jmp .emit_terr
    .chk_e2:
        cmp eax, 2
        jne .emit_terr
        lea rdx, [rel str_err_fmt_txt]
        mov ecx, str_err_fmt_txt_end - str_err_fmt_txt
    .emit_terr:
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov r8d, 1                  // isError = true
        mov r9, [rsp + frame.out_jw]
        call mcp.mcp_build_tool_text
        mov eax, 1
        jmp .done

    .err_missing_img:
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov edx, -32602
        lea rcx, [rel str_e_noimg]
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_error
        mov eax, 1
        jmp .done
    .err_missing_tgt:
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov edx, -32602
        lea rcx, [rel str_e_notgt]
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_error
        mov eax, 1
        jmp .done
    .err_missing_prompt:
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov edx, -32602
        lea rcx, [rel str_e_noprm]
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_error
        mov eax, 1
        jmp .done
    .err_unk_tool:
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov edx, -32602
        lea rcx, [rel str_e_unktool]
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_error
        mov eax, 1
        jmp .done
    .err_parse:
        xor edi, edi
        xor esi, esi
        mov edx, -32700
        lea rcx, [rel str_e_parse]
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_error
        mov eax, 1
        jmp .done
    .err_inv_req:
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov edx, -32600
        lea rcx, [rel str_e_invreq]
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_error
        mov eax, 1
        jmp .done
    .err_params:
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov edx, -32602
        lea rcx, [rel str_e_params]
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_error
        mov eax, 1
        jmp .done
    .err_method:
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov edx, -32601
        lea rcx, [rel str_e_method]
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_error
        mov eax, 1
        jmp .done
    .err_internal:
        // Reset out_jw before emitting clean -32603 fallback error
        mov rdi, [rsp + frame.out_jw]
        mov qword [rdi + json.JsonWriter.len], 0
        mov dword [rdi + json.JsonWriter.err], 0
        lea rdi, [rsp + frame.id_buf]
        mov rsi, [rsp + frame.id_len]
        mov edx, -32603
        lea rcx, [rel str_e_internal]
        mov r8, [rsp + frame.out_jw]
        call mcp.mcp_build_error
        mov eax, 1
        jmp .done
    .ret_notif:
        xor eax, eax
    .done:
    end
    ret

// ============================================================================
// REST Convenience Handlers: POST /v1/inspect and POST /v1/point
// ============================================================================
handle_rest_inspect:
    frame save rbx, r12, r13, locals(doc: json.JsonDoc, req: M3InferReq, jw: json.JsonWriter), align 16
        mov rbx, rdi                // client_fd
        mov rdi, rsi
        mov rsi, rdx
        mov rdx, [rel g_json_toks]
        mov ecx, JSON_TOKS_CAP
        lea r8, [rsp + frame.doc]
        call json.parse
        test rax, rax
        jz .bad_json

        lea rdi, [rsp + frame.req]
        mov esi, M3InferReq.SIZE
        call mem.zero
        mov dword [rsp + frame.req + M3InferReq.max_toks], 256
        lea rax, [rel str_sys_qa]
        mov [rsp + frame.req + M3InferReq.sys_ptr], rax
        mov qword [rsp + frame.req + M3InferReq.sys_len], str_sys_qa_end - str_sys_qa

        // Required "image"
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_image]
        call json.object_get
        test rax, rax
        js .bad_img
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        mov rdx, [rel g_str_scr]
        mov ecx, 8388608
        call json.unescape
        test rax, rax
        jle .bad_img
        mov rdx, [rel g_str_scr]
        mov [rsp + frame.req + M3InferReq.img_ptr], rdx
        mov [rsp + frame.req + M3InferReq.img_len], rax

        // Optional "prompt"
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_prompt]
        call json.object_get
        test rax, rax
        js .def_p
        mov r12, [rel g_str_scr]
        add r12, 8388608
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        mov rdx, r12
        mov ecx, 4194304
        call json.unescape
        test rax, rax
        jle .def_p
        mov [rsp + frame.req + M3InferReq.user_ptr], r12
        mov [rsp + frame.req + M3InferReq.user_len], rax
        jmp .opt_mt
    .def_p:
        lea rax, [rel str_def_inspect]
        mov [rsp + frame.req + M3InferReq.user_ptr], rax
        mov qword [rsp + frame.req + M3InferReq.user_len], str_def_inspect_end - str_def_inspect
    .opt_mt:
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_max_tokens]
        call json.object_get
        test rax, rax
        js .do_run
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .do_run
        test edx, edx
        jz .do_run
        mov [rsp + frame.req + M3InferReq.max_toks], edx
    .do_run:
        lea rdi, [rsp + frame.req]
        call run_infer_single
        test rax, rax
        js .infer_err
        mov r13, rax

        mov r12, [rel g_str_scr]
        add r12, 13631488
        lea rdi, [rsp + frame.jw]
        mov rsi, r12
        mov edx, 1048576
        call json.writer_init
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_pt_pre]
        mov edx, str_pt_pre_end - str_pt_pre
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov esi, [rsp + frame.req + M3InferReq.out_img_w]
        call json.writer_u64
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_pt_h]
        mov edx, str_pt_h_end - str_pt_h
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov esi, [rsp + frame.req + M3InferReq.out_img_h]
        call json.writer_u64
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_pt_txt]
        mov edx, str_pt_txt_end - str_pt_txt
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_out_text]
        mov rdx, r13
        call json.writer_string
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_pt_ttft]
        mov edx, str_pt_ttft_end - str_pt_ttft
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_last_ttft_ms]
        call json.writer_u64
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_pt_dec]
        mov edx, str_pt_dec_end - str_pt_dec
        call json.writer_raw
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_last_decode_ms]
        call json.writer_u64
        lea rdi, [rsp + frame.jw]
        lea rsi, [rel str_rbrace]
        mov edx, 1
        call json.writer_raw

        mov rdi, rbx
        mov esi, 200
        mov rdx, r12
        mov rcx, [rsp + frame.jw + json.JsonWriter.len]
        call send_http_json
        jmp .done
    .infer_err:
        mov eax, [rsp + frame.req + M3InferReq.out_err]
        cmp eax, 1
        je .bad_img
        cmp eax, 2
        je .bad_fmt
        mov rdi, rbx
        mov esi, 500
        lea rdx, [rel str_err_gpu]
        mov ecx, str_err_gpu_end - str_err_gpu
        call send_http_json
        jmp .done
    .bad_json:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_json]
        mov ecx, str_err_json_end - str_err_json
        call send_http_json
        jmp .done
    .bad_img:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_img]
        mov ecx, str_err_img_end - str_err_img
        call send_http_json
        jmp .done
    .bad_fmt:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_fmt]
        mov ecx, str_err_fmt_end - str_err_fmt
        call send_http_json
    .done:
    end
    ret

handle_rest_point:
    frame save rbx, r12, r13, locals(doc: json.JsonDoc, req: M3InferReq, jw: json.JsonWriter), align 16
        mov rbx, rdi                // client_fd
        mov rdi, rsi
        mov rsi, rdx
        mov rdx, [rel g_json_toks]
        mov ecx, JSON_TOKS_CAP
        lea r8, [rsp + frame.doc]
        call json.parse
        test rax, rax
        jz .bad_json

        lea rdi, [rsp + frame.req]
        mov esi, M3InferReq.SIZE
        call mem.zero
        mov dword [rsp + frame.req + M3InferReq.max_toks], 96

        // Required "image"
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_image]
        call json.object_get
        test rax, rax
        js .bad_img
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        mov rdx, [rel g_str_scr]
        mov ecx, 8388608
        call json.unescape
        test rax, rax
        jle .bad_img
        mov rdx, [rel g_str_scr]
        mov [rsp + frame.req + M3InferReq.img_ptr], rdx
        mov [rsp + frame.req + M3InferReq.img_len], rax

        // Required "target" (or fallback "prompt")
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_target]
        call json.object_get
        test rax, rax
        jns .got_tgt
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_prompt]
        call json.object_get
        test rax, rax
        js .bad_json
    .got_tgt:
        mov r12, [rel g_str_scr]
        add r12, 8388608
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        lea rdx, [r12 + 9]
        mov ecx, 65536
        call json.unescape
        test rax, rax
        jle .bad_json
        cmp rax, 5
        jb .rp_prep
        mov ecx, [r12 + 9]
        or ecx, 0x20202020
        cmp ecx, 0x6e696f70
        jne .rp_prep
        cmp byte [r12 + 13], 't'
        je .rp_asis
        cmp byte [r12 + 13], 'T'
        je .rp_asis
    .rp_prep:
        mov r13, rax
        mov rdi, r12
        lea rsi, [rel str_pt_pfx]
        mov edx, 9
        call mem.copy
        lea rax, [r13 + 9]
        mov [rsp + frame.req + M3InferReq.user_ptr], r12
        mov [rsp + frame.req + M3InferReq.user_len], rax
        jmp .rp_mt
    .rp_asis:
        lea rdx, [r12 + 9]
        mov [rsp + frame.req + M3InferReq.user_ptr], rdx
        mov [rsp + frame.req + M3InferReq.user_len], rax
    .rp_mt:
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        lea rdx, [rel str_k_max_tokens]
        call json.object_get
        test rax, rax
        js .rp_run
        lea rdi, [rsp + frame.doc]
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .rp_run
        test edx, edx
        jz .rp_run
        mov [rsp + frame.req + M3InferReq.max_toks], edx
    .rp_run:
        lea rdi, [rsp + frame.req]
        call run_infer_single
        test rax, rax
        js .infer_err
        mov r13, rax

        mov r12, [rel g_str_scr]
        add r12, 13631488
        lea rdi, [rsp + frame.jw]
        mov rsi, r12
        mov edx, 1048576
        call json.writer_init
        mov rdi, [rel g_out_text]
        mov rsi, r13
        mov edx, [rsp + frame.req + M3InferReq.out_img_w]
        mov ecx, [rsp + frame.req + M3InferReq.out_img_h]
        lea r8, [rsp + frame.jw]
        call write_point_json

        mov rdi, rbx
        mov esi, 200
        mov rdx, r12
        mov rcx, [rsp + frame.jw + json.JsonWriter.len]
        call send_http_json
        jmp .done
    .infer_err:
        mov eax, [rsp + frame.req + M3InferReq.out_err]
        cmp eax, 1
        je .bad_img
        cmp eax, 2
        je .bad_fmt
        mov rdi, rbx
        mov esi, 500
        lea rdx, [rel str_err_gpu]
        mov ecx, str_err_gpu_end - str_err_gpu
        call send_http_json
        jmp .done
    .bad_json:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_json]
        mov ecx, str_err_json_end - str_err_json
        call send_http_json
        jmp .done
    .bad_img:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_img]
        mov ecx, str_err_img_end - str_err_img
        call send_http_json
        jmp .done
    .bad_fmt:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_fmt]
        mov ecx, str_err_fmt_end - str_err_fmt
        call send_http_json
    .done:
    end
    ret

// ============================================================================
// Comparative Image Analysis Helpers (Pure Sapphire std/image/{metrics,geometry,scale,png})
// ============================================================================

// save_png_file(rdi=const u8* rgba, esi=w, edx=h, rcx=const u8* path_cstr) -> rax=1 ok / 0 fail
save_png_file:
    frame save rbx, r12, r13, r14, r15, locals(pd: cmpb.CmpPngDesc, path: u64, scr_sz: u64, dst_sz: u64, scr_ptr: u64, dst_ptr: u64, ok: u64), align 16
        mov r12, rdi                // rgba
        mov r13d, esi               // w
        mov r14d, edx               // h
        mov [rsp + frame.path], rcx
        mov qword [rsp + frame.scr_ptr], 0
        mov qword [rsp + frame.dst_ptr], 0
        mov qword [rsp + frame.ok], 0

        test r12, r12
        jz .cleanup
        test r13d, r13d
        jz .cleanup
        test r14d, r14d
        jz .cleanup
        test rcx, rcx
        jz .cleanup

        // Query exact PNG encoder scratch & output bound
        mov edi, r13d
        mov esi, r14d
        mov edx, 1                  // it.FMT_RGBA8
        call ipng.encode_scratch_size
        test rax, rax
        jz .cleanup
        mov [rsp + frame.scr_sz], rax
        mov rdi, rax
        call alloc_anon
        test rax, rax
        jz .cleanup
        mov [rsp + frame.scr_ptr], rax

        mov edi, r13d
        mov esi, r14d
        xor edx, edx
        call ipng.encode_bound
        test rax, rax
        jz .cleanup
        mov [rsp + frame.dst_sz], rax
        mov rdi, rax
        call alloc_anon
        test rax, rax
        jz .cleanup
        mov [rsp + frame.dst_ptr], rax

        // Encode RGBA8 -> PNG in memory
        mov [rsp + frame.pd + cmpb.CmpPngDesc.rgba], r12
        mov rax, [rsp + frame.dst_ptr]
        mov [rsp + frame.pd + cmpb.CmpPngDesc.dst], rax
        mov rax, [rsp + frame.dst_sz]
        mov [rsp + frame.pd + cmpb.CmpPngDesc.dst_cap], rax
        mov rax, [rsp + frame.scr_ptr]
        mov [rsp + frame.pd + cmpb.CmpPngDesc.scratch], rax
        mov rax, [rsp + frame.scr_sz]
        mov [rsp + frame.pd + cmpb.CmpPngDesc.scratch_cap], rax
        mov [rsp + frame.pd + cmpb.CmpPngDesc.width], r13d
        mov [rsp + frame.pd + cmpb.CmpPngDesc.height], r14d
        lea rdi, [rsp + frame.pd]
        call cmpb.cmp_encode_png
        test rax, rax
        jle .cleanup
        mov r15, rax                // encoded PNG byte length

        // Open output path safely (O_WRCREAT | O_CLOEXEC | O_NOFOLLOW, mode 0644)
        mov rdi, sys.AT_FDCWD
        mov rsi, [rsp + frame.path]
        mov edx, sys.O_WRCREAT | sys.O_CLOEXEC | sys.O_NOFOLLOW
        mov ecx, 0x1A4              // 0644
        call linux.openat
        test rax, rax
        js .cleanup
        mov rbx, rax                // fd
        mov rdi, rbx
        mov rsi, [rsp + frame.dst_ptr]
        mov rdx, r15
        call linux.write_all
        mov r12, rax                // bytes written
        mov rdi, rbx
        call linux.close
        cmp r12, r15
        jne .cleanup
        mov qword [rsp + frame.ok], 1

    .cleanup:
        mov rdi, [rsp + frame.dst_ptr]
        test rdi, rdi
        jz .free_scr
        mov rsi, [rsp + frame.dst_sz]
        call linux.munmap
    .free_scr:
        mov rdi, [rsp + frame.scr_ptr]
        test rdi, rdi
        jz .ret
        mov rsi, [rsp + frame.scr_sz]
        call linux.munmap
    .ret:
        mov rax, [rsp + frame.ok]
    end
    ret

// parse_json_rect(rdi=json.JsonDoc*, esi=obj_tok, rdx=im.Rect* out) -> rax=1 ok / 0 fail
parse_json_rect:
    frame save rbx, r12, r13, align 16
        mov rbx, rdi                // doc
        mov r12d, esi               // obj_tok
        mov r13, rdx                // out*

        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_x]
        call json.object_get
        test rax, rax
        js .fail
        mov rdi, rbx
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .fail
        mov [r13 + im.Rect.x], edx

        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_y]
        call json.object_get
        test rax, rax
        js .fail
        mov rdi, rbx
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .fail
        mov [r13 + im.Rect.y], edx

        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_w]
        call json.object_get
        test rax, rax
        js .fail
        mov rdi, rbx
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .fail
        mov [r13 + im.Rect.w], edx

        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_h]
        call json.object_get
        test rax, rax
        js .fail
        mov rdi, rbx
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .fail
        mov [r13 + im.Rect.h], edx
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// parse_json_f64(rdi=json.JsonDoc*, esi=tok_idx) -> rax=IEEE-754 f64 bits (0 if non-number)
parse_json_f64:
    frame save align 16
        mov eax, esi
        imul rax, rax, json.JsonToken.SIZE
        mov rcx, [rdi + json.JsonDoc.tokens]
        add rcx, rax
        cmp byte [rcx + json.JsonToken.kind], json.JSON_NUMBER
        jne .ret0
        mov eax, [rcx + json.JsonToken.start]
        mov edx, [rcx + json.JsonToken.end_off]
        cmp rdx, rax
        jbe .ret0
        sub rdx, rax
        mov rsi, [rdi + json.JsonDoc.src]
        lea rdi, [rsi + rax]
        mov rsi, rdx
        call cmpb.cmp_parse_f64
        jmp .done
    .ret0:
        xor eax, eax
    .done:
    end
    ret

// parse_json_ignore_array(rdi=json.JsonDoc*, esi=arr_tok, rdx=u64* out_alloc_bytes)
//   -> (rax=Rect* or 0 if empty or -1 on invalid/OOM, rdx=count)
// Dynamically allocates exact Rect array via mmap_anon (no artificial cap on ignore rectangles!).
parse_json_ignore_array:
    frame save rbx, r12, r13, r14, r15, locals(out_bytes_ptr: u64, arr_ptr: u64), align 16
        mov rbx, rdi                // doc
        mov r12d, esi               // arr_tok
        mov [rsp + frame.out_bytes_ptr], rdx
        mov qword [rdx], 0
        mov qword [rsp + frame.arr_ptr], 0

        // Require JSON_ARRAY token
        mov eax, r12d
        imul rax, rax, json.JsonToken.SIZE
        mov rcx, [rbx + json.JsonDoc.tokens]
        cmp byte [rcx + rax + json.JsonToken.kind], json.JSON_ARRAY
        jne .fail

        // Pass 1: count elements
        mov rdi, rbx
        mov esi, r12d
        call json.first_child
        mov r13d, eax
        xor r14d, r14d              // count = 0
    .cnt_lp:
        test r13d, r13d
        js .cnt_done
        inc r14
        mov rdi, rbx
        mov esi, r13d
        call json.next
        mov r13d, eax
        jmp .cnt_lp
    .cnt_done:
        test r14, r14
        jz .empty

        mov rdi, r14
        shl rdi, 4                  // count * 16 (sizeof(Rect))
        call alloc_anon
        test rax, rax
        jz .fail
        mov [rsp + frame.arr_ptr], rax
        mov rcx, r14
        shl rcx, 4
        mov rdx, [rsp + frame.out_bytes_ptr]
        mov [rdx], rcx

        // Pass 2: parse each {x, y, w, h} strictly
        mov rdi, rbx
        mov esi, r12d
        call json.first_child
        mov r13d, eax
        xor r15d, r15d              // valid count
    .fill_lp:
        test r13d, r13d
        js .done
        mov rdx, r15
        shl rdx, 4
        add rdx, [rsp + frame.arr_ptr]
        mov rdi, rbx
        mov esi, r13d
        call parse_json_rect
        test rax, rax
        jz .fail_free
        inc r15
        mov rdi, rbx
        mov esi, r13d
        call json.next
        mov r13d, eax
        jmp .fill_lp

    .fail_free:
        mov rdi, [rsp + frame.arr_ptr]
        mov rcx, [rsp + frame.out_bytes_ptr]
        mov rsi, [rcx]
        mov qword [rcx], 0
        call linux.munmap
    .fail:
        mov rax, -1
        xor edx, edx
        jmp .ret
    .empty:
        xor eax, eax
        xor edx, edx
        jmp .ret
    .done:
        mov rax, [rsp + frame.arr_ptr]
        mov rdx, r15
    .ret:
    end
    ret

// ============================================================================
// Unified Single-Image Deterministic Analysis (`analyze`, 0 B VRAM)
// exec_analyze_common(rdi=JsonDoc*, esi=obj_tok, rdx=out_buf, rcx=out_cap)
//   -> rax = JSON len, or negative (-1=bad_params, -2=bad_img, -3=unsup_img, -5=internal)
// ============================================================================
exec_analyze_common:
    frame save rbx, r12, r13, r14, r15, locals(gd: ig.GeomCompareDesc, extra: cmpb.CmpJsonExtra, roi: im.Rect, ign_bytes: u64, ign_ptr: u64, scr_bytes: u64, scr_ptr: u64, res: i64, img_h: u32, _p0: u32), align 16
        mov rbx, rdi                // doc
        mov r12d, esi               // obj_tok
        mov r13, rdx                // out_buf
        mov r14, rcx                // out_cap
        mov qword [rsp + frame.ign_ptr], 0
        mov qword [rsp + frame.ign_bytes], 0
        mov qword [rsp + frame.scr_ptr], 0
        mov qword [rsp + frame.scr_bytes], 0
        mov qword [rsp + frame.res], -1

        // Required "image"
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_image]
        call json.object_get
        test rax, rax
        js .cleanup
        mov rdi, rbx
        mov esi, eax
        mov rdx, [rel g_str_scr]
        mov ecx, 8388608
        call json.unescape
        test rax, rax
        jle .cleanup

        mov rdi, [rel g_str_scr]
        mov rsi, rax
        call load_image_source
        test rax, rax
        jnz .dec_img
        mov qword [rsp + frame.res], -2
        jmp .cleanup

    .dec_img:
        mov rsi, rax
        mov rdi, [rel g_raw_img]
        mov rdx, [rel g_rgba_buf]
        mov ecx, RGBA_BUF_CAP
        mov r8, [rel g_png_scr]
        mov r9d, IMG_SCR_CAP
        call imgdec.m3_decode_image_rgba
        test rax, rax
        jnz .dec_ok
        mov qword [rsp + frame.res], -3
        jmp .cleanup

    .dec_ok:
        mov r15d, eax               // w
        mov [rsp + frame.img_h], edx
        lea rdi, [rsp + frame.gd]
        mov esi, ig.GeomCompareDesc.SIZE
        call mem.zero
        mov rax, [rel g_rgba_buf]
        mov [rsp + frame.gd + ig.GeomCompareDesc.ref_rgba], rax
        mov [rsp + frame.gd + ig.GeomCompareDesc.width], r15d
        mov edx, [rsp + frame.img_h]
        mov [rsp + frame.gd + ig.GeomCompareDesc.height], edx

        // Optional "roi"
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_roi]
        call json.object_get
        test rax, rax
        js .chk_ign
        mov rdi, rbx
        mov esi, eax
        lea rdx, [rsp + frame.roi]
        call parse_json_rect
        test rax, rax
        jz .cleanup                 // res == -1
        mov eax, [rsp + frame.roi + im.Rect.x]
        mov [rsp + frame.gd + ig.GeomCompareDesc.roi_x], eax
        mov eax, [rsp + frame.roi + im.Rect.y]
        mov [rsp + frame.gd + ig.GeomCompareDesc.roi_y], eax
        mov eax, [rsp + frame.roi + im.Rect.w]
        mov [rsp + frame.gd + ig.GeomCompareDesc.roi_w], eax
        mov eax, [rsp + frame.roi + im.Rect.h]
        mov [rsp + frame.gd + ig.GeomCompareDesc.roi_h], eax

    .chk_ign:
        // Optional "ignore" array
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_ignore]
        call json.object_get
        test rax, rax
        js .run_an
        mov rdi, rbx
        mov esi, eax
        lea rdx, [rsp + frame.ign_bytes]
        call parse_json_ignore_array
        cmp rax, -1
        je .cleanup                 // res == -1
        mov [rsp + frame.ign_ptr], rax
        mov [rsp + frame.gd + ig.GeomCompareDesc.ignore_rects], rax
        mov [rsp + frame.gd + ig.GeomCompareDesc.ignore_count], edx

    .run_an:
        mov edi, [rsp + frame.gd + ig.GeomCompareDesc.width]
        mov esi, [rsp + frame.gd + ig.GeomCompareDesc.height]
        call ig.edge_scratch_size
        test rax, rax
        jz .err_int
        mov [rsp + frame.scr_bytes], rax
        mov rdi, rax
        call alloc_anon
        test rax, rax
        jz .err_int
        mov [rsp + frame.scr_ptr], rax

        lea rdi, [rsp + frame.extra]
        mov esi, cmpb.CmpJsonExtra.SIZE
        call mem.zero
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.dst_buf], r13
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.dst_cap], r14

        lea rdi, [rsp + frame.gd]
        mov rsi, [rsp + frame.scr_ptr]
        mov rdx, [rsp + frame.scr_bytes]
        lea rcx, [rsp + frame.extra]
        call cmpb.cmp_analyze_json
        cmp rax, cmpb.ERR_INVALID
        je .cleanup                 // invalid ROI -> -1 (HTTP 400)
        test rax, rax
        js .err_int
        mov [rsp + frame.res], rax
        jmp .cleanup

    .err_int:
        mov qword [rsp + frame.res], -5

    .cleanup:
        mov rdi, [rsp + frame.scr_ptr]
        test rdi, rdi
        jz .free_ign
        mov rsi, [rsp + frame.scr_bytes]
        call linux.munmap
    .free_ign:
        mov rdi, [rsp + frame.ign_ptr]
        test rdi, rdi
        jz .ret
        mov rsi, [rsp + frame.ign_bytes]
        call linux.munmap
    .ret:
        mov rax, [rsp + frame.res]
    end
    ret

// ============================================================================
// Unified Comparative Image Analysis (`compare`, 0 B VRAM when vlm=off or auto+pass)
// exec_compare_common(rdi=JsonDoc*, esi=obj_tok, rdx=out_buf, rcx=out_cap)
//   -> rax = JSON len, or negative (-1=bad_params, -2=bad_img, -3=unsup_img, -4=size_mismatch, -5=internal/gpu)
// ============================================================================
exec_compare_common:
    frame save rbx, r12, r13, r14, r15, locals(opts: cmpb.CmpOptions, bufs: cmpb.CmpBuffers, rep: cmpb.CmpReport, extra: cmpb.CmpJsonExtra, infer: M3InferReq, roi: im.Rect, heat_path: u8[1024], comp_path: u8[1024], heat_plen: u64, comp_plen: u64, uprompt_len: u64, ign_bytes: u64, ign_ptr: u64, map_bytes: u64, aligned_bytes: u64, heat_bytes: u64, comp_bytes: u64, reg_bytes: u64, out_buf: u64, out_cap: u64, vlm_mode: u32, max_toks: u32, res: i64), align 16
        mov rbx, rdi                // doc
        mov r12d, esi               // obj_tok
        mov [rsp + frame.out_buf], rdx
        mov [rsp + frame.out_cap], rcx
        mov qword [rsp + frame.heat_plen], 0
        mov qword [rsp + frame.comp_plen], 0
        mov qword [rsp + frame.uprompt_len], 0
        mov qword [rsp + frame.ign_ptr], 0
        mov qword [rsp + frame.ign_bytes], 0
        mov qword [rsp + frame.map_bytes], 0
        mov qword [rsp + frame.aligned_bytes], 0
        mov qword [rsp + frame.heat_bytes], 0
        mov qword [rsp + frame.comp_bytes], 0
        mov qword [rsp + frame.reg_bytes], 0
        mov dword [rsp + frame.vlm_mode], 1    // default "auto"
        mov dword [rsp + frame.max_toks], 256
        mov qword [rsp + frame.res], -1

        lea rdi, [rsp + frame.opts]
        mov esi, cmpb.CmpOptions.SIZE
        call mem.zero
        lea rdi, [rsp + frame.bufs]
        mov esi, cmpb.CmpBuffers.SIZE
        call mem.zero
        lea rdi, [rsp + frame.rep]
        mov esi, cmpb.CmpReport.SIZE
        call mem.zero
        lea rdi, [rsp + frame.extra]
        mov esi, cmpb.CmpJsonExtra.SIZE
        call mem.zero

        // 1. Decode required "ref" into g_rgba_buf
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_ref]
        call json.object_get
        test rax, rax
        js .cleanup
        mov rdi, rbx
        mov esi, eax
        mov rdx, [rel g_str_scr]
        mov ecx, 8388608
        call json.unescape
        test rax, rax
        jle .cleanup
        mov rdi, [rel g_str_scr]
        mov rsi, rax
        call load_image_source
        test rax, rax
        jnz .dec_ref
        mov qword [rsp + frame.res], -2
        jmp .cleanup
    .dec_ref:
        mov rsi, rax
        mov rdi, [rel g_raw_img]
        mov rdx, [rel g_rgba_buf]
        mov ecx, RGBA_BUF_CAP
        mov r8, [rel g_png_scr]
        mov r9d, IMG_SCR_CAP
        call imgdec.m3_decode_image_rgba
        test rax, rax
        jnz .ref_ok
        mov qword [rsp + frame.res], -3
        jmp .cleanup
    .ref_ok:
        mov rcx, [rel g_rgba_buf]
        mov [rsp + frame.opts + cmpb.CmpOptions.ref_rgba], rcx
        mov [rsp + frame.opts + cmpb.CmpOptions.ref_w], eax
        mov [rsp + frame.opts + cmpb.CmpOptions.ref_h], edx

        // 2. Decode required "cand" into g_rgba_buf2
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_cand]
        call json.object_get
        test rax, rax
        js .cleanup
        mov rdi, rbx
        mov esi, eax
        mov rdx, [rel g_str_scr]
        mov ecx, 8388608
        call json.unescape
        test rax, rax
        jle .cleanup
        mov rdi, [rel g_str_scr]
        mov rsi, rax
        call load_image_source
        test rax, rax
        jnz .dec_cand
        mov qword [rsp + frame.res], -2
        jmp .cleanup
    .dec_cand:
        mov rsi, rax
        mov rdi, [rel g_raw_img]
        mov rdx, [rel g_rgba_buf2]
        mov ecx, RGBA_BUF_CAP
        mov r8, [rel g_png_scr]
        mov r9d, IMG_SCR_CAP
        call imgdec.m3_decode_image_rgba
        test rax, rax
        jnz .cand_ok
        mov qword [rsp + frame.res], -3
        jmp .cleanup
    .cand_ok:
        mov rcx, [rel g_rgba_buf2]
        mov [rsp + frame.opts + cmpb.CmpOptions.cand_rgba], rcx
        mov [rsp + frame.opts + cmpb.CmpOptions.cand_w], eax
        mov [rsp + frame.opts + cmpb.CmpOptions.cand_h], edx

        // 3. Parse optional parameters
        // "vlm": "off" | "auto" | "always"
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_vlm]
        call json.object_get
        test rax, rax
        js .opt_ppd
        mov r13d, eax
        mov rdi, rbx
        mov esi, r13d
        lea rdx, [rel str_v_off]
        call json.token_equals
        test rax, rax
        jz .vlm_chk_alw
        mov dword [rsp + frame.vlm_mode], 0
        jmp .opt_ppd
    .vlm_chk_alw:
        mov rdi, rbx
        mov esi, r13d
        lea rdx, [rel str_v_always]
        call json.token_equals
        test rax, rax
        jz .vlm_chk_auto
        mov dword [rsp + frame.vlm_mode], 2
        jmp .opt_ppd
    .vlm_chk_auto:
        mov rdi, rbx
        mov esi, r13d
        lea rdx, [rel str_v_auto]
        call json.token_equals
        test rax, rax
        jz .cleanup                 // invalid vlm value -> -1

    .opt_ppd:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_ppd]
        call json.object_get
        test rax, rax
        js .opt_tol
        mov rdi, rbx
        mov esi, eax
        call parse_json_f64
        mov [rsp + frame.opts + cmpb.CmpOptions.ppd], rax

    .opt_tol:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_tolerance]
        call json.object_get
        test rax, rax
        js .opt_rmode
        mov rdi, rbx
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .opt_rmode
        mov [rsp + frame.opts + cmpb.CmpOptions.tolerance], edx

    .opt_rmode:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_resize_mode]
        call json.object_get
        test rax, rax
        js .opt_maxreg
        mov r13d, eax
        mov rdi, rbx
        mov esi, r13d
        lea rdx, [rel str_v_fail]
        call json.token_equals
        test rax, rax
        jnz .rm_0
        mov rdi, rbx
        mov esi, r13d
        lea rdx, [rel str_v_overlap]
        call json.token_equals
        test rax, rax
        jnz .rm_1
        mov rdi, rbx
        mov esi, r13d
        lea rdx, [rel str_v_pad]
        call json.token_equals
        test rax, rax
        jnz .rm_2
        mov rdi, rbx
        mov esi, r13d
        lea rdx, [rel str_v_scale]
        call json.token_equals
        test rax, rax
        jnz .rm_3
        jmp .cleanup                // invalid resize_mode -> -1
    .rm_0:
        mov dword [rsp + frame.opts + cmpb.CmpOptions.resize_mode], 0
        jmp .opt_maxreg
    .rm_1:
        mov dword [rsp + frame.opts + cmpb.CmpOptions.resize_mode], 1
        jmp .opt_maxreg
    .rm_2:
        mov dword [rsp + frame.opts + cmpb.CmpOptions.resize_mode], 2
        jmp .opt_maxreg
    .rm_3:
        mov dword [rsp + frame.opts + cmpb.CmpOptions.resize_mode], 3

    .opt_maxreg:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_max_regions]
        call json.object_get
        test rax, rax
        js .opt_mpad
        mov rdi, rbx
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .opt_mpad
        mov [rsp + frame.opts + cmpb.CmpOptions.max_regions], edx

    .opt_mpad:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_merge_pad]
        call json.object_get
        test rax, rax
        js .opt_fthr
        mov rdi, rbx
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .opt_fthr
        mov [rsp + frame.opts + cmpb.CmpOptions.merge_pad], edx

    .opt_fthr:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_flip_thresh]
        call json.object_get
        test rax, rax
        js .opt_mt
        mov rdi, rbx
        mov esi, eax
        call parse_json_f64
        movq xmm0, rax
        cvtsd2ss xmm0, xmm0
        movss [rsp + frame.opts + cmpb.CmpOptions.flip_thresh], xmm0

    .opt_mt:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_max_tokens]
        call json.object_get
        test rax, rax
        js .opt_roi
        mov rdi, rbx
        mov esi, eax
        call json.as_u32
        test rax, rax
        jz .opt_roi
        test edx, edx
        jz .opt_roi
        mov [rsp + frame.max_toks], edx

    .opt_roi:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_roi]
        call json.object_get
        test rax, rax
        js .opt_ign
        mov rdi, rbx
        mov esi, eax
        lea rdx, [rsp + frame.roi]
        call parse_json_rect
        test rax, rax
        jz .cleanup
        mov eax, [rsp + frame.roi + im.Rect.x]
        mov [rsp + frame.opts + cmpb.CmpOptions.roi_x], eax
        mov eax, [rsp + frame.roi + im.Rect.y]
        mov [rsp + frame.opts + cmpb.CmpOptions.roi_y], eax
        mov eax, [rsp + frame.roi + im.Rect.w]
        mov [rsp + frame.opts + cmpb.CmpOptions.roi_w], eax
        mov eax, [rsp + frame.roi + im.Rect.h]
        mov [rsp + frame.opts + cmpb.CmpOptions.roi_h], eax

    .opt_ign:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_ignore]
        call json.object_get
        test rax, rax
        js .opt_hpath
        mov rdi, rbx
        mov esi, eax
        lea rdx, [rsp + frame.ign_bytes]
        call parse_json_ignore_array
        cmp rax, -1
        je .cleanup                 // invalid ignore array or rect -> -1
        mov [rsp + frame.ign_ptr], rax
        mov [rsp + frame.opts + cmpb.CmpOptions.ignore_rects], rax
        mov [rsp + frame.opts + cmpb.CmpOptions.ignore_count], edx

    .opt_hpath:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_out_heatmap]
        call json.object_get
        test rax, rax
        js .opt_cpath
        mov rdi, rbx
        mov esi, eax
        lea rdx, [rsp + frame.heat_path]
        mov ecx, 1023
        call json.unescape
        test rax, rax
        jle .cleanup                // reject empty / oversized out_heatmap path -> -1
        // Reject embedded NUL bytes in output path
        xor ecx, ecx
    .hp_nul:
        cmp rcx, rax
        jae .hp_ok
        cmp byte [rsp + frame.heat_path + rcx], 0
        je .cleanup
        inc rcx
        jmp .hp_nul
    .hp_ok:
        mov byte [rsp + frame.heat_path + rax], 0
        mov [rsp + frame.heat_plen], rax
        mov dword [rsp + frame.opts + cmpb.CmpOptions.want_heatmap], 1

    .opt_cpath:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_out_composite]
        call json.object_get
        test rax, rax
        js .opt_uprompt
        mov rdi, rbx
        mov esi, eax
        lea rdx, [rsp + frame.comp_path]
        mov ecx, 1023
        call json.unescape
        test rax, rax
        jle .cleanup                // reject empty / oversized out_composite path -> -1
        xor ecx, ecx
    .cp_nul:
        cmp rcx, rax
        jae .cp_ok
        cmp byte [rsp + frame.comp_path + rcx], 0
        je .cleanup
        inc rcx
        jmp .cp_nul
    .cp_ok:
        mov byte [rsp + frame.comp_path + rax], 0
        mov [rsp + frame.comp_plen], rax
        mov dword [rsp + frame.opts + cmpb.CmpOptions.want_composite], 1

    .opt_uprompt:
        mov rdi, rbx
        mov esi, r12d
        lea rdx, [rel str_k_prompt]
        call json.object_get
        test rax, rax
        js .alloc_work
        mov r13, [rel g_str_scr]
        add r13, 8388608
        mov rdi, rbx
        mov esi, eax
        mov rdx, r13
        mov ecx, 1048576
        call json.unescape
        test rax, rax
        jle .alloc_work
        mov [rsp + frame.uprompt_len], rax

    .alloc_work:
        // If VLM is enabled (auto or always), also render in-memory composite
        cmp dword [rsp + frame.vlm_mode], 0
        je .calc_dims
        mov dword [rsp + frame.opts + cmpb.CmpOptions.want_composite], 1

    .calc_dims:
        // Early fail on size_mismatch when resize_mode == 0 (fail)
        mov eax, [rsp + frame.opts + cmpb.CmpOptions.ref_w]
        mov edx, [rsp + frame.opts + cmpb.CmpOptions.ref_h]
        cmp eax, [rsp + frame.opts + cmpb.CmpOptions.cand_w]
        jne .have_mismatch
        cmp edx, [rsp + frame.opts + cmpb.CmpOptions.cand_h]
        je .dims_eval
    .have_mismatch:
        cmp dword [rsp + frame.opts + cmpb.CmpOptions.resize_mode], 0
        jne .dims_eval
        mov qword [rsp + frame.res], -4
        jmp .cleanup

    .dims_eval:
        // Compute max(ref_w, cand_w) and max(ref_h, cand_h) for safe dynamic buffer sizing
        mov r14d, [rsp + frame.opts + cmpb.CmpOptions.ref_w]
        mov eax, [rsp + frame.opts + cmpb.CmpOptions.cand_w]
        cmp eax, r14d
        cmova r14d, eax             // max_w
        mov r15d, [rsp + frame.opts + cmpb.CmpOptions.ref_h]
        mov eax, [rsp + frame.opts + cmpb.CmpOptions.cand_h]
        cmp eax, r15d
        cmova r15d, eax             // max_h

        // Convert opts.ppd to ppd_milli matching std/image/metrics._sanitize_ppd_milli (+0.5 rounding!)
        movsd xmm0, [rsp + frame.opts + cmpb.CmpOptions.ppd]
        xorpd xmm1, xmm1
        ucomisd xmm0, xmm1
        jbe .ppd_def                // catches NaN (PF=1,ZF=1,CF=1) and <= 0.0
        mov rax, 0x408F400000000000 // 1000.0
        movq xmm1, rax
        mulsd xmm0, xmm1
        mov rax, 0x3FE0000000000000 // 0.5
        movq xmm1, rax
        addsd xmm0, xmm1
        cvttsd2si rdx, xmm0
        // Unsigned compare: +Inf / overflow yields 0x8000000000000000 >u 4096000 -> clamped!
        cmp rdx, 4096000
        jbe .ppd_chk_lo
        mov edx, 4096000
    .ppd_chk_lo:
        cmp rdx, 1000
        jae .ppd_m_ok
        mov edx, 1000
        jmp .ppd_m_ok
    .ppd_def:
        mov edx, 67000
    .ppd_m_ok:
        mov edi, r14d
        mov esi, r15d
        call cmpb.cmp_calc_scratch
        test rax, rax
        jz .err_int
        mov [rsp + frame.bufs + cmpb.CmpBuffers.work_scratch_len], rax
        mov rdi, rax
        call alloc_anon
        test rax, rax
        jz .err_int
        mov [rsp + frame.bufs + cmpb.CmpBuffers.work_scratch], rax

        // Allocate flip_map & ssim_map (max_w * max_h * 4 each)
        mov rax, r14
        imul rax, r15
        shl rax, 2
        mov [rsp + frame.map_bytes], rax
        mov rdi, rax
        call alloc_anon
        test rax, rax
        jz .err_int
        mov [rsp + frame.bufs + cmpb.CmpBuffers.flip_map], rax
        mov rdi, [rsp + frame.map_bytes]
        call alloc_anon
        test rax, rax
        jz .err_int
        mov [rsp + frame.bufs + cmpb.CmpBuffers.ssim_map], rax

        // Allocate aligned_ref & aligned_cand when resize_mode != 0
        cmp dword [rsp + frame.opts + cmpb.CmpOptions.resize_mode], 0
        je .alloc_heat
        mov rax, [rsp + frame.map_bytes]
        mov [rsp + frame.aligned_bytes], rax
        mov [rsp + frame.bufs + cmpb.CmpBuffers.aligned_cap], rax
        mov rdi, rax
        call alloc_anon
        test rax, rax
        jz .err_int
        mov [rsp + frame.bufs + cmpb.CmpBuffers.aligned_ref], rax
        mov rdi, [rsp + frame.aligned_bytes]
        call alloc_anon
        test rax, rax
        jz .err_int
        mov [rsp + frame.bufs + cmpb.CmpBuffers.aligned_cand], rax

    .alloc_heat:
        mov eax, [rsp + frame.opts + cmpb.CmpOptions.want_heatmap]
        or eax, [rsp + frame.opts + cmpb.CmpOptions.want_composite]
        test eax, eax
        jz .alloc_regs
        mov rax, [rsp + frame.map_bytes]
        mov [rsp + frame.heat_bytes], rax
        mov rdi, rax
        call alloc_anon
        test rax, rax
        jz .err_int
        mov [rsp + frame.bufs + cmpb.CmpBuffers.heat_rgba], rax

        cmp dword [rsp + frame.opts + cmpb.CmpOptions.want_composite], 0
        je .alloc_regs
        mov eax, 2457600            // 1280 * 480 * 4
        mov [rsp + frame.comp_bytes], rax
        mov [rsp + frame.bufs + cmpb.CmpBuffers.comp_cap], rax
        mov rdi, rax
        call alloc_anon
        test rax, rax
        jz .err_int
        mov [rsp + frame.bufs + cmpb.CmpBuffers.comp_rgba], rax

    .alloc_regs:
        // Mathematical upper bound on 4-connected regions = (max_w * max_h) / 2 + 1 (prevents DoS mmap!)
        mov rcx, r14
        imul rcx, r15
        shr rcx, 1
        inc rcx
        mov eax, [rsp + frame.opts + cmpb.CmpOptions.max_regions]
        test eax, eax
        jnz .reg_nz
        mov eax, 16
    .reg_nz:
        cmp rax, rcx
        jbe .reg_bounded
        mov rax, rcx
    .reg_bounded:
        mov [rsp + frame.bufs + cmpb.CmpBuffers.regions_cap], eax
        imul rax, rax, ig.DiffRegion.SIZE
        mov [rsp + frame.reg_bytes], rax
        mov rdi, rax
        call alloc_anon
        test rax, rax
        jz .err_int
        mov [rsp + frame.bufs + cmpb.CmpBuffers.regions], rax

        // 4. Execute full deterministic compare pipeline (0 B VRAM!)
        lea rdi, [rsp + frame.opts]
        lea rsi, [rsp + frame.bufs]
        lea rdx, [rsp + frame.rep]
        call cmpb.cmp_run
        cmp rax, cmpb.ERR_MISMATCH
        je .err_dim
        cmp rax, cmpb.ERR_INVALID
        je .cleanup                 // invalid ROI / options -> -1 (HTTP 400)
        test rax, rax
        js .err_int

        // 5. Optional PNG artifact exports (propagate write/encode errors cleanly!)
        cmp qword [rsp + frame.heat_plen], 0
        je .chk_comp_save
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.heat_rgba]
        mov esi, [rsp + frame.bufs + cmpb.CmpBuffers.out_eval_w]
        mov edx, [rsp + frame.bufs + cmpb.CmpBuffers.out_eval_h]
        lea rcx, [rsp + frame.heat_path]
        call save_png_file
        test rax, rax
        jz .err_int
        lea rax, [rsp + frame.heat_path]
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.heat_path_ptr], rax
        mov rax, [rsp + frame.heat_plen]
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.heat_path_len], rax

    .chk_comp_save:
        cmp qword [rsp + frame.comp_plen], 0
        je .chk_vlm
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.comp_rgba]
        mov esi, [rsp + frame.bufs + cmpb.CmpBuffers.out_comp_w]
        mov edx, [rsp + frame.bufs + cmpb.CmpBuffers.out_comp_h]
        lea rcx, [rsp + frame.comp_path]
        call save_png_file
        test rax, rax
        jz .err_int
        lea rax, [rsp + frame.comp_path]
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.comp_path_ptr], rax
        mov rax, [rsp + frame.comp_plen]
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.comp_path_len], rax

    .chk_vlm:
        // 6. Optional Grounded Molmo3-8B VLM Synthesis (skipped cleanly at 0 B VRAM when off or auto+pass!)
        mov eax, [rsp + frame.vlm_mode]
        test eax, eax
        jz .emit_json
        cmp eax, 2
        je .run_vlm
        cmp dword [rsp + frame.opts + cmpb.CmpOptions.out_needs_vlm], 0
        je .emit_json

    .run_vlm:
        // Build grounded prompt into g_str_scr + 9437184 (64 KiB)
        mov r13, [rel g_str_scr]
        add r13, 9437184
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.dst_buf], r13
        mov qword [rsp + frame.extra + cmpb.CmpJsonExtra.dst_cap], 65536
        cmp qword [rsp + frame.uprompt_len], 0
        je .vlm_no_up
        mov rax, [rel g_str_scr]
        add rax, 8388608
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.vlm_ptr], rax
        mov rax, [rsp + frame.uprompt_len]
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.vlm_len], rax
    .vlm_no_up:
        lea rdi, [rsp + frame.opts]
        lea rsi, [rsp + frame.rep]
        lea rdx, [rsp + frame.bufs]
        lea rcx, [rsp + frame.extra]
        call cmpb.cmp_build_vlm_prompt
        mov r14, rax                // prompt_len

        // Clear extra.vlm_* before inference
        mov qword [rsp + frame.extra + cmpb.CmpJsonExtra.vlm_ptr], 0
        mov qword [rsp + frame.extra + cmpb.CmpJsonExtra.vlm_len], 0

        lea rdi, [rsp + frame.infer]
        mov esi, M3InferReq.SIZE
        call mem.zero
        lea rax, [rel str_sys_cmp]
        mov [rsp + frame.infer + M3InferReq.sys_ptr], rax
        mov qword [rsp + frame.infer + M3InferReq.sys_len], str_sys_cmp_end - str_sys_cmp
        mov [rsp + frame.infer + M3InferReq.user_ptr], r13
        mov [rsp + frame.infer + M3InferReq.user_len], r14
        mov eax, [rsp + frame.max_toks]
        mov [rsp + frame.infer + M3InferReq.max_toks], eax
        mov rax, [rsp + frame.bufs + cmpb.CmpBuffers.comp_rgba]
        mov [rsp + frame.infer + M3InferReq.rgba_ptr], rax
        mov eax, [rsp + frame.bufs + cmpb.CmpBuffers.out_comp_w]
        mov [rsp + frame.infer + M3InferReq.rgba_w], eax
        mov eax, [rsp + frame.bufs + cmpb.CmpBuffers.out_comp_h]
        mov [rsp + frame.infer + M3InferReq.rgba_h], eax

        lea rdi, [rsp + frame.infer]
        call run_infer_single
        test rax, rax
        js .err_int
        mov rcx, [rel g_out_text]
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.vlm_ptr], rcx
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.vlm_len], rax

    .emit_json:
        mov rax, [rsp + frame.out_buf]
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.dst_buf], rax
        mov rax, [rsp + frame.out_cap]
        mov [rsp + frame.extra + cmpb.CmpJsonExtra.dst_cap], rax
        lea rdi, [rsp + frame.opts]
        lea rsi, [rsp + frame.rep]
        lea rdx, [rsp + frame.bufs]
        lea rcx, [rsp + frame.extra]
        call cmpb.cmp_write_json
        test rax, rax
        js .err_int
        mov [rsp + frame.res], rax
        jmp .cleanup

    .err_dim:
        mov qword [rsp + frame.res], -4
        jmp .cleanup
    .err_int:
        mov qword [rsp + frame.res], -5

    .cleanup:
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.regions]
        test rdi, rdi
        jz .f_comp
        mov rsi, [rsp + frame.reg_bytes]
        call linux.munmap
    .f_comp:
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.comp_rgba]
        test rdi, rdi
        jz .f_heat
        mov rsi, [rsp + frame.comp_bytes]
        call linux.munmap
    .f_heat:
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.heat_rgba]
        test rdi, rdi
        jz .f_acand
        mov rsi, [rsp + frame.heat_bytes]
        call linux.munmap
    .f_acand:
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.aligned_cand]
        test rdi, rdi
        jz .f_aref
        mov rsi, [rsp + frame.aligned_bytes]
        call linux.munmap
    .f_aref:
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.aligned_ref]
        test rdi, rdi
        jz .f_smap
        mov rsi, [rsp + frame.aligned_bytes]
        call linux.munmap
    .f_smap:
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.ssim_map]
        test rdi, rdi
        jz .f_fmap
        mov rsi, [rsp + frame.map_bytes]
        call linux.munmap
    .f_fmap:
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.flip_map]
        test rdi, rdi
        jz .f_wscr
        mov rsi, [rsp + frame.map_bytes]
        call linux.munmap
    .f_wscr:
        mov rdi, [rsp + frame.bufs + cmpb.CmpBuffers.work_scratch]
        test rdi, rdi
        jz .f_ign
        mov rsi, [rsp + frame.bufs + cmpb.CmpBuffers.work_scratch_len]
        call linux.munmap
    .f_ign:
        mov rdi, [rsp + frame.ign_ptr]
        test rdi, rdi
        jz .ret
        mov rsi, [rsp + frame.ign_bytes]
        call linux.munmap
    .ret:
        mov rax, [rsp + frame.res]
    end
    ret

// ============================================================================
// REST Handlers: POST /v1/compare and POST /v1/analyze
// ============================================================================
handle_rest_compare:
    frame save rbx, r12, locals(doc: json.JsonDoc), align 16
        mov rbx, rdi                // client_fd
        mov rdi, rsi
        mov rsi, rdx
        mov rdx, [rel g_json_toks]
        mov ecx, JSON_TOKS_CAP
        lea r8, [rsp + frame.doc]
        call json.parse
        test rax, rax
        jz .bad_json

        mov r12, [rel g_str_scr]
        add r12, 13631488
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        mov rdx, r12
        mov ecx, 1048576
        call exec_compare_common
        test rax, rax
        js .err
        mov rdi, rbx
        mov esi, 200
        mov rdx, r12
        mov rcx, rax
        call send_http_json
        jmp .done
    .err:
        cmp rax, -1
        je .bad_json
        cmp rax, -2
        je .bad_img
        cmp rax, -3
        je .bad_fmt
        cmp rax, -4
        je .bad_dim
        mov rdi, rbx
        mov esi, 500
        lea rdx, [rel str_err_cmp]
        mov ecx, str_err_cmp_end - str_err_cmp
        call send_http_json
        jmp .done
    .bad_json:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_json]
        mov ecx, str_err_json_end - str_err_json
        call send_http_json
        jmp .done
    .bad_img:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_img]
        mov ecx, str_err_img_end - str_err_img
        call send_http_json
        jmp .done
    .bad_fmt:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_fmt]
        mov ecx, str_err_fmt_end - str_err_fmt
        call send_http_json
        jmp .done
    .bad_dim:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_dim]
        mov ecx, str_err_dim_end - str_err_dim
        call send_http_json
    .done:
    end
    ret

handle_rest_analyze:
    frame save rbx, r12, locals(doc: json.JsonDoc), align 16
        mov rbx, rdi                // client_fd
        mov rdi, rsi
        mov rsi, rdx
        mov rdx, [rel g_json_toks]
        mov ecx, JSON_TOKS_CAP
        lea r8, [rsp + frame.doc]
        call json.parse
        test rax, rax
        jz .bad_json

        mov r12, [rel g_str_scr]
        add r12, 13631488
        lea rdi, [rsp + frame.doc]
        xor esi, esi
        mov rdx, r12
        mov ecx, 1048576
        call exec_analyze_common
        test rax, rax
        js .err
        mov rdi, rbx
        mov esi, 200
        mov rdx, r12
        mov rcx, rax
        call send_http_json
        jmp .done
    .err:
        cmp rax, -1
        je .bad_json
        cmp rax, -2
        je .bad_img
        cmp rax, -3
        je .bad_fmt
        mov rdi, rbx
        mov esi, 500
        lea rdx, [rel str_err_cmp]
        mov ecx, str_err_cmp_end - str_err_cmp
        call send_http_json
        jmp .done
    .bad_json:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_json]
        mov ecx, str_err_json_end - str_err_json
        call send_http_json
        jmp .done
    .bad_img:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_img]
        mov ecx, str_err_img_end - str_err_img
        call send_http_json
        jmp .done
    .bad_fmt:
        mov rdi, rbx
        mov esi, 400
        lea rdx, [rel str_err_fmt]
        mov ecx, str_err_fmt_end - str_err_fmt
        call send_http_json
    .done:
    end
    ret

// ============================================================================
// HTTP Client Handler (GET /health, /v1/status, /v1/models; POST /v1/chat/completions,
//                      /v1/inspect, /v1/point, /v1/compare, /v1/analyze, /v1/unload, /mcp)
// handle_client(rdi=client_fd)
// ============================================================================
handle_client:
    frame save rbx, r12, r13, r14, r15, locals(req: http.HttpRequest, jw: json.JsonWriter), align 16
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

        // Exact full-path + HTTP-method dispatch
        mov eax, [rsp + frame.req + http.HttpRequest.path_off]
        lea r14, [r12 + rax]                // path_ptr
        mov r15d, [rsp + frame.req + http.HttpRequest.path_len]

        // GET /health (7)
        cmp r15d, 7
        jne .chk_status
        mov rdi, r14
        lea rsi, [rel str_p_health]
        mov edx, 7
        call mem.eq
        test rax, rax
        jz .chk_status
    .do_health:
        cmp byte [rsp + frame.req + http.HttpRequest.method_id], http.HTTP_METHOD_GET
        jne .method_not_allowed
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_out_text]
        mov edx, 65536
        call json.writer_init
        lea rdi, [rsp + frame.jw]
        call write_status_json
        mov rdi, rbx
        mov esi, 200
        mov rdx, [rel g_out_text]
        mov rcx, [rsp + frame.jw + json.JsonWriter.len]
        call send_http_json
        jmp .close

    .chk_status:
        // GET /v1/status (10)
        cmp r15d, 10
        jne .chk_models
        mov rdi, r14
        lea rsi, [rel str_p_status]
        mov edx, 10
        call mem.eq
        test rax, rax
        jnz .do_health

    .chk_models:
        // GET /v1/models (10)
        cmp r15d, 10
        jne .chk_unload
        mov rdi, r14
        lea rsi, [rel str_p_models]
        mov edx, 10
        call mem.eq
        test rax, rax
        jz .chk_unload
        cmp byte [rsp + frame.req + http.HttpRequest.method_id], http.HTTP_METHOD_GET
        jne .method_not_allowed
        mov rdi, rbx
        mov esi, 200
        lea rdx, [rel str_models_body]
        mov ecx, str_models_body_end - str_models_body
        call send_http_json
        jmp .close

    .chk_unload:
        // POST /v1/unload (10)
        cmp r15d, 10
        jne .chk_point
        mov rdi, r14
        lea rsi, [rel str_p_unload]
        mov edx, 10
        call mem.eq
        test rax, rax
        jz .chk_point
        cmp byte [rsp + frame.req + http.HttpRequest.method_id], http.HTTP_METHOD_POST
        jne .method_not_allowed
        call unload_engine
        mov rdi, rbx
        mov esi, 200
        lea rdx, [rel str_unloaded_body]
        mov ecx, str_unloaded_body_end - str_unloaded_body
        call send_http_json
        jmp .close

    .chk_point:
        // POST /v1/point (9)
        cmp r15d, 9
        jne .chk_inspect
        mov rdi, r14
        lea rsi, [rel str_p_point]
        mov edx, 9
        call mem.eq
        test rax, rax
        jz .chk_inspect
        cmp byte [rsp + frame.req + http.HttpRequest.method_id], http.HTTP_METHOD_POST
        jne .method_not_allowed
        mov eax, [rsp + frame.req + http.HttpRequest.body_off]
        lea rsi, [r12 + rax]
        mov edx, [rsp + frame.req + http.HttpRequest.body_len]
        mov rdi, rbx
        call handle_rest_point
        jmp .close

    .chk_inspect:
        // POST /v1/inspect (11)
        cmp r15d, 11
        jne .chk_compare
        mov rdi, r14
        lea rsi, [rel str_p_inspect]
        mov edx, 11
        call mem.eq
        test rax, rax
        jz .chk_compare
        cmp byte [rsp + frame.req + http.HttpRequest.method_id], http.HTTP_METHOD_POST
        jne .method_not_allowed
        mov eax, [rsp + frame.req + http.HttpRequest.body_off]
        lea rsi, [r12 + rax]
        mov edx, [rsp + frame.req + http.HttpRequest.body_len]
        mov rdi, rbx
        call handle_rest_inspect
        jmp .close

    .chk_compare:
        // POST /v1/compare (11)
        cmp r15d, 11
        jne .chk_analyze
        mov rdi, r14
        lea rsi, [rel str_p_compare]
        mov edx, 11
        call mem.eq
        test rax, rax
        jz .chk_analyze
        cmp byte [rsp + frame.req + http.HttpRequest.method_id], http.HTTP_METHOD_POST
        jne .method_not_allowed
        mov eax, [rsp + frame.req + http.HttpRequest.body_off]
        lea rsi, [r12 + rax]
        mov edx, [rsp + frame.req + http.HttpRequest.body_len]
        mov rdi, rbx
        call handle_rest_compare
        jmp .close

    .chk_analyze:
        // POST /v1/analyze (11)
        cmp r15d, 11
        jne .chk_mcp
        mov rdi, r14
        lea rsi, [rel str_p_analyze]
        mov edx, 11
        call mem.eq
        test rax, rax
        jz .chk_mcp
        cmp byte [rsp + frame.req + http.HttpRequest.method_id], http.HTTP_METHOD_POST
        jne .method_not_allowed
        mov eax, [rsp + frame.req + http.HttpRequest.body_off]
        lea rsi, [r12 + rax]
        mov edx, [rsp + frame.req + http.HttpRequest.body_len]
        mov rdi, rbx
        call handle_rest_analyze
        jmp .close

    .chk_mcp:
        // POST /mcp (4) — Streamable HTTP MCP JSON-RPC 2.0
        cmp r15d, 4
        jne .chk_chat
        mov rdi, r14
        lea rsi, [rel str_p_mcp]
        mov edx, 4
        call mem.eq
        test rax, rax
        jz .chk_chat
        cmp byte [rsp + frame.req + http.HttpRequest.method_id], http.HTTP_METHOD_POST
        jne .method_not_allowed
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_str_scr]
        add rsi, 14680064                   // dedicated 1 MiB HTTP MCP response slice
        mov edx, 1048576
        call json.writer_init
        mov eax, [rsp + frame.req + http.HttpRequest.body_off]
        lea rdi, [r12 + rax]
        mov esi, [rsp + frame.req + http.HttpRequest.body_len]
        lea rdx, [rsp + frame.jw]
        call handle_mcp_jsonrpc
        test rax, rax
        jz .mcp_http_202
        mov rdi, rbx
        mov esi, 200
        mov rdx, [rel g_str_scr]
        add rdx, 14680064
        mov rcx, [rsp + frame.jw + json.JsonWriter.len]
        call send_http_json
        jmp .close
    .mcp_http_202:
        mov rdi, rbx
        mov esi, 202
        lea rdx, [rel str_empty_obj]
        xor ecx, ecx                        // empty body for 202 Accepted notification
        call send_http_json
        jmp .close

    .chk_chat:
        // POST /v1/chat/completions (20)
        cmp r15d, 20
        jne .not_found
        mov rdi, r14
        lea rsi, [rel str_p_chat]
        mov edx, 20
        call mem.eq
        test rax, rax
        jz .not_found
        cmp byte [rsp + frame.req + http.HttpRequest.method_id], http.HTTP_METHOD_POST
        jne .method_not_allowed
        mov eax, [rsp + frame.req + http.HttpRequest.body_off]
        lea rsi, [r12 + rax]
        mov edx, [rsp + frame.req + http.HttpRequest.body_len]
        mov rdi, rbx
        call handle_chat_completions
        jmp .close

    .method_not_allowed:
        mov rdi, rbx
        mov esi, 405
        lea rdx, [rel str_405]
        mov ecx, str_405_end - str_405
        call send_http_json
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
// Native Bare-Metal Stdio MCP Server Loop (`--mcp`)
// Reads newline-delimited JSON-RPC 2.0 on STDIN, writes responses on STDOUT,
// and auto-unloads RX 6700 XT VRAM after idle timeout via poll().
// ============================================================================
run_mcp_stdio:
    frame save rbx, r12, r13, r14, r15, locals(pfd: sys.PollFd, jw: json.JsonWriter, drop_mode: u32, _dp: u32), align 16
        mov r12, [rel g_req_buf]    // line accumulation buffer (32 MiB)
        xor r13, r13                // buffered byte count
        mov dword [rsp + frame.drop_mode], 0

    .poll_lp:
        call check_idle_unload
        mov dword [rsp + frame.pfd + sys.PollFd.fd], sys.STDIN
        mov word [rsp + frame.pfd + sys.PollFd.events], sys.POLLIN
        mov word [rsp + frame.pfd + sys.PollFd.revents], 0
        // Poll with 5s tick while VRAM is loaded & idle timeout active; else block (-1)
        mov edx, -1
        cmp dword [rel g_eng_loaded], 0
        je .do_poll
        cmp qword [rel g_idle_timeout_sec], 0
        je .do_poll
        mov edx, 5000
    .do_poll:
        lea rdi, [rsp + frame.pfd]
        mov esi, 1
        call linux.poll
        cmp rax, -sys.EINTR
        je .poll_lp
        test rax, rax
        jz .poll_lp                 // timeout -> recheck idle unload
        js .exit_clean

        // Read available bytes from STDIN
        xor edi, edi                // sys.STDIN (0)
        lea rsi, [r12 + r13]
        mov edx, REQ_BUF_CAP
        sub rdx, r13
        jbe .enter_drop
        call linux.read
        cmp rax, -sys.EINTR
        je .poll_lp
        test rax, rax
        jle .exit_clean             // EOF or error -> clean shutdown
        add r13, rax

        // Drain all complete '\n'-terminated lines currently in buffer
    .line_scan:
        xor r14, r14
    .nl_lp:
        cmp r14, r13
        jae .no_nl
        cmp byte [r12 + r14], 10    // '\n'
        je .have_line
        inc r14
        jmp .nl_lp

    .no_nl:
        // If discarding an oversized (>32 MiB) line and no '\n' was in this chunk, wipe and keep discarding
        cmp dword [rsp + frame.drop_mode], 0
        je .poll_lp
        xor r13, r13
        jmp .poll_lp

    .have_line:
        // If discarding an oversized line, swallow everything up to '\n' and resume cleanly on next line
        cmp dword [rsp + frame.drop_mode], 0
        je .line_normal
        mov dword [rsp + frame.drop_mode], 0
        jmp .shift_line

    .line_normal:
        // Trim trailing '\r' and leading whitespace
        mov r15, r14                // line len without '\n'
        test r15, r15
        jz .shift_line
        cmp byte [r12 + r15 - 1], 13
        jne .skip_ws
        dec r15
    .skip_ws:
        xor ebx, ebx
    .ws_lp:
        cmp rbx, r15
        jae .shift_line             // blank line -> ignore
        movzx eax, byte [r12 + rbx]
        cmp al, ' '
        je .ws_inc
        cmp al, 9
        jne .dispatch_line
    .ws_inc:
        inc rbx
        jmp .ws_lp

    .dispatch_line:
        lea rdi, [rsp + frame.jw]
        mov rsi, [rel g_resp_buf]
        mov edx, RESP_BUF_CAP - 4   // reserve room for trailing '\n'
        call json.writer_init

        lea rdi, [r12 + rbx]
        mov rsi, r15
        sub rsi, rbx
        lea rdx, [rsp + frame.jw]
        call handle_mcp_jsonrpc
        mov rbx, rax                // 1=resp, 0=notif, -1=shutdown
        test rbx, rbx
        jz .shift_line

        // Append '\n' and write_all to STDOUT
        mov rcx, [rsp + frame.jw + json.JsonWriter.len]
        mov rdx, [rel g_resp_buf]
        mov byte [rdx + rcx], 10
        inc rcx
        mov edi, sys.STDOUT
        mov rsi, rdx
        mov rdx, rcx
        call linux.write_all

        cmp rbx, -1
        je .exit_clean

    .shift_line:
        // Remove processed line (r14 + 1 bytes) from front of r12[0..r13)
        inc r14
        sub r13, r14
        test r13, r13
        jz .poll_lp
        mov rdi, r12
        lea rsi, [r12 + r14]
        mov rdx, r13
        call mem.move
        jmp .line_scan

    .enter_drop:
        // Line exceeded 32 MiB without '\n': discard until next '\n' so framing never desynchronizes
        mov dword [rsp + frame.drop_mode], 1
        xor r13, r13
        jmp .poll_lp

    .exit_clean:
        call unload_engine
    end
    ret

// ============================================================================
// Entry Point: _start (zero libc, parses Linux argv & flags directly from [rsp])
// ============================================================================
_start:
    mov r12, [rsp]                  // argc
    lea r13, [rsp + 8]              // argv

    // Defaults
    mov dword [rel g_port], 8090
    mov dword [rel g_mcp_mode], 0
    mov dword [rel g_lazy_mode], 0
    mov dword [rel g_log_stderr], 0
    mov dword [rel g_cli_mode], 0   // 0=server, 1=--ask, 2=--point
    mov qword [rel g_idle_timeout_sec], 0
    mov qword [rel g_dev_path], 0
    mov qword [rel g_model_path], 0
    mov qword [rel g_tok_path], 0
    mov qword [rel g_cli_img], 0
    mov qword [rel g_cli_prompt], 0
    mov qword [rel g_cli_ref], 0
    mov qword [rel g_cli_cand], 0
    mov qword [rel g_cli_vlm], 0
    mov qword [rel g_cli_ppd], 0
    mov qword [rel g_cli_tol], 0
    mov qword [rel g_cli_resize], 0
    mov qword [rel g_cli_heat], 0
    mov qword [rel g_cli_comp], 0
    xor r14d, r14d                  // positional arg count (0=model, 1=tok, 2=port)
    xor r15d, r15d                  // idle_timeout explicitly set flag

    mov ebx, 1                      // arg index i = 1..argc-1
.arg_lp:
    cmp rbx, r12
    jae .args_done
    mov rdi, [r13 + rbx * 8]

    // -h / --help
    lea rsi, [rel str_f_help]
    call cstr_eq
    test eax, eax
    jnz .show_help
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_h]
    call cstr_eq
    test eax, eax
    jnz .show_help

    // -V / --version
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_ver]
    call cstr_eq
    test eax, eax
    jnz .show_ver
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_V]
    call cstr_eq
    test eax, eax
    jnz .show_ver

    // --mcp
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_mcp]
    call cstr_eq
    test eax, eax
    jz .chk_lazy
    mov dword [rel g_mcp_mode], 1
    mov dword [rel g_lazy_mode], 1
    mov dword [rel g_log_stderr], 1
    jmp .arg_nx

.chk_lazy:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_lazy]
    call cstr_eq
    test eax, eax
    jz .chk_eager
    mov dword [rel g_lazy_mode], 1
    jmp .arg_nx

.chk_eager:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_eager]
    call cstr_eq
    test eax, eax
    jz .chk_idle
    mov dword [rel g_lazy_mode], 0
    jmp .arg_nx

.chk_idle:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_idle]
    call cstr_eq
    test eax, eax
    jz .chk_port
    inc rbx
    cmp rbx, r12
    jae .usage
    mov rdi, [r13 + rbx * 8]
    call cstr_len
    mov rsi, rax
    mov rdi, [r13 + rbx * 8]
    call fmt.parse_u64
    test rdx, rdx
    jz .usage
    cmp rax, MAX_IDLE_SEC
    ja .usage
    mov [rel g_idle_timeout_sec], rax
    mov r15d, 1
    jmp .arg_nx

.chk_port:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_port]
    call cstr_eq
    test eax, eax
    jz .chk_dev
    inc rbx
    cmp rbx, r12
    jae .usage
    mov rdi, [r13 + rbx * 8]
    call cstr_len
    mov rsi, rax
    mov rdi, [r13 + rbx * 8]
    call fmt.parse_u64
    test rdx, rdx
    jz .usage
    test rax, rax
    jz .usage
    cmp rax, 65535
    ja .usage
    mov [rel g_port], eax
    jmp .arg_nx

.chk_dev:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_dev]
    call cstr_eq
    test eax, eax
    jz .chk_ask
    inc rbx
    cmp rbx, r12
    jae .usage
    mov rax, [r13 + rbx * 8]
    mov [rel g_dev_path], rax
    jmp .arg_nx

.chk_ask:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_ask]
    call cstr_eq
    test eax, eax
    jz .chk_pt
    lea rax, [rbx + 2]
    cmp rax, r12
    jae .usage
    mov dword [rel g_cli_mode], 1
    mov dword [rel g_log_stderr], 1
    mov rax, [r13 + rbx * 8 + 8]
    mov [rel g_cli_img], rax
    mov rax, [r13 + rbx * 8 + 16]
    mov [rel g_cli_prompt], rax
    add rbx, 2
    jmp .arg_nx

.chk_pt:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_point]
    call cstr_eq
    test eax, eax
    jz .chk_cmp
    lea rax, [rbx + 2]
    cmp rax, r12
    jae .usage
    mov dword [rel g_cli_mode], 2
    mov dword [rel g_log_stderr], 1
    mov rax, [r13 + rbx * 8 + 8]
    mov [rel g_cli_img], rax
    mov rax, [r13 + rbx * 8 + 16]
    mov [rel g_cli_prompt], rax
    add rbx, 2
    jmp .arg_nx

.chk_cmp:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_compare]
    call cstr_eq
    test eax, eax
    jz .chk_an
    lea rax, [rbx + 2]
    cmp rax, r12
    jae .usage
    mov dword [rel g_cli_mode], 3
    mov dword [rel g_log_stderr], 1
    mov rax, [r13 + rbx * 8 + 8]
    mov [rel g_cli_ref], rax
    mov rax, [r13 + rbx * 8 + 16]
    mov [rel g_cli_cand], rax
    add rbx, 2
    jmp .arg_nx

.chk_an:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_analyze]
    call cstr_eq
    test eax, eax
    jz .chk_vlm
    inc rbx
    cmp rbx, r12
    jae .usage
    mov dword [rel g_cli_mode], 4
    mov dword [rel g_log_stderr], 1
    mov rax, [r13 + rbx * 8]
    mov [rel g_cli_img], rax
    jmp .arg_nx

.chk_vlm:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_vlm]
    call cstr_eq
    test eax, eax
    jz .chk_ppd
    inc rbx
    cmp rbx, r12
    jae .usage
    mov rax, [r13 + rbx * 8]
    mov [rel g_cli_vlm], rax
    jmp .arg_nx

.chk_ppd:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_ppd]
    call cstr_eq
    test eax, eax
    jz .chk_tol
    inc rbx
    cmp rbx, r12
    jae .usage
    mov rax, [r13 + rbx * 8]
    mov [rel g_cli_ppd], rax
    jmp .arg_nx

.chk_tol:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_tol]
    call cstr_eq
    test eax, eax
    jz .chk_rsz
    inc rbx
    cmp rbx, r12
    jae .usage
    mov rax, [r13 + rbx * 8]
    mov [rel g_cli_tol], rax
    jmp .arg_nx

.chk_rsz:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_resize]
    call cstr_eq
    test eax, eax
    jz .chk_oh
    inc rbx
    cmp rbx, r12
    jae .usage
    mov rax, [r13 + rbx * 8]
    mov [rel g_cli_resize], rax
    jmp .arg_nx

.chk_oh:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_out_heat]
    call cstr_eq
    test eax, eax
    jz .chk_oc
    inc rbx
    cmp rbx, r12
    jae .usage
    mov rax, [r13 + rbx * 8]
    mov [rel g_cli_heat], rax
    jmp .arg_nx

.chk_oc:
    mov rdi, [r13 + rbx * 8]
    lea rsi, [rel str_f_out_comp]
    call cstr_eq
    test eax, eax
    jz .positional
    inc rbx
    cmp rbx, r12
    jae .usage
    mov rax, [r13 + rbx * 8]
    mov [rel g_cli_comp], rax
    jmp .arg_nx

.positional:
    mov rax, [r13 + rbx * 8]
    // Reject unknown flags starting with '-'
    cmp byte [rax], '-'
    je .usage
    test r14d, r14d
    jz .pos0
    cmp r14d, 1
    je .pos1
    cmp r14d, 2
    je .pos2
    jmp .usage
.pos0:
    mov [rel g_model_path], rax
    inc r14d
    jmp .arg_nx
.pos1:
    mov [rel g_tok_path], rax
    inc r14d
    jmp .arg_nx
.pos2:
    mov rdi, rax
    call cstr_len
    mov rsi, rax
    mov rdi, [r13 + rbx * 8]
    call fmt.parse_u64
    test rdx, rdx
    jz .usage
    test rax, rax
    jz .usage
    cmp rax, 65535
    ja .usage
    mov [rel g_port], eax
    inc r14d
.arg_nx:
    inc rbx
    jmp .arg_lp

.args_done:
    // Standalone 0-VRAM CLI modes: --analyze (4) and --compare (3) with no model/tok (defaulting vlm=off)
    cmp dword [rel g_cli_mode], 4
    je .idle_ok
    cmp dword [rel g_cli_mode], 3
    jne .need_model
    // In --compare: if model & tok omitted, require vlm == off (or unset -> default off)
    cmp qword [rel g_model_path], 0
    jne .need_model
    mov rdi, [rel g_cli_vlm]
    test rdi, rdi
    jz .cmp_def_off
    lea rsi, [rel str_v_off]
    call cstr_eq
    test eax, eax
    jz .usage                       // --vlm auto/always requires <model.m3k> <tokenizer.m3t>
    jmp .idle_ok
.cmp_def_off:
    lea rax, [rel str_v_off]
    mov [rel g_cli_vlm], rax
    jmp .idle_ok

.need_model:
    cmp qword [rel g_model_path], 0
    je .usage
    cmp qword [rel g_tok_path], 0
    je .usage

    // Default idle timeout to 300s in --mcp / --lazy mode when not explicitly specified
    test r15d, r15d
    jnz .idle_ok
    cmp dword [rel g_lazy_mode], 0
    je .idle_ok
    mov qword [rel g_idle_timeout_sec], MCP_DEFAULT_IDLE_SEC
.idle_ok:

    // 1. Open & mmap tokenizer.m3t (< 0.1 ms, host RAM only, 0 B VRAM) — skipped in standalone --compare/--analyze
    cmp qword [rel g_tok_path], 0
    je .alloc_host_bufs
    mov rdi, sys.AT_FDCWD
    mov rsi, [rel g_tok_path]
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

.alloc_host_bufs:
    // 2. Allocate host working buffers via demand-paged mmap_anon (0 physical RAM until touched)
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

    mov edi, RGBA_BUF_CAP
    call alloc_anon
    test rax, rax
    jz .fail_oom
    mov [rel g_rgba_buf2], rax

    mov edi, IMG_SCR_CAP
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

    mov edi, RESP_BUF_CAP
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

    // 3. Mode dispatch: --mcp | --ask/--point | HTTP server
    cmp dword [rel g_mcp_mode], 0
    jne .run_mcp
    cmp dword [rel g_cli_mode], 0
    jne .run_cli

    // Eager mode (default for HTTP): load VRAM now before listening; --lazy skips until first request
    cmp dword [rel g_lazy_mode], 0
    jne .start_http
    call ensure_engine_loaded
    test rax, rax
    jz .fail_eng

.start_http:
    mov edi, 0x0100007F             // 127.0.0.1 in network byte order
    mov esi, [rel g_port]
    mov edx, 16
    call net.tcp_listen
    test rax, rax
    js .fail_net
    mov rbx, rax                    // listen_fd

    lea rdi, [rel msg_ready]
    mov esi, msg_ready_end - msg_ready
    call log_str

    // Poll-driven accept loop (supports idle VRAM auto-unload without busy-wait)
.accept_lp:
    call check_idle_unload
    mov [rel g_accept_pfd + sys.PollFd.fd], ebx
    mov word [rel g_accept_pfd + sys.PollFd.events], sys.POLLIN
    mov word [rel g_accept_pfd + sys.PollFd.revents], 0
    mov edx, -1
    cmp dword [rel g_eng_loaded], 0
    je .acc_poll
    cmp qword [rel g_idle_timeout_sec], 0
    je .acc_poll
    mov edx, 5000
.acc_poll:
    lea rdi, [rel g_accept_pfd]
    mov esi, 1
    call linux.poll
    cmp rax, -sys.EINTR
    je .accept_lp
    test rax, rax
    jle .accept_lp
    mov rdi, rbx
    xor esi, esi
    call net.tcp_accept
    test rax, rax
    js .accept_lp
    mov rdi, rax
    call handle_client
    jmp .accept_lp

.run_mcp:
    call run_mcp_stdio
    xor edi, edi
    call linux.exit

.run_cli:
    // Dispatch standalone comparative CLI modes first (--compare=3, --analyze=4)
    cmp dword [rel g_cli_mode], 3
    je .cli_compare
    cmp dword [rel g_cli_mode], 4
    je .cli_analyze

    // One-shot --ask <img_or_none> <prompt> or --point <img_path> <target>
    lea rdi, [rel g_cli_req]
    mov esi, M3InferReq.SIZE
    call mem.zero

    // Image path (allow "-" or "none" for text-only --ask)
    mov rdi, [rel g_cli_img]
    cmp byte [rdi], '-'
    jne .cli_chk_none
    cmp byte [rdi + 1], 0
    je .cli_no_img
.cli_chk_none:
    lea rsi, [rel str_none]
    call cstr_eq
    test eax, eax
    jnz .cli_no_img
    mov rdi, [rel g_cli_img]
    call cstr_len
    mov rdx, [rel g_cli_img]
    mov [rel g_cli_req + M3InferReq.img_ptr], rdx
    mov [rel g_cli_req + M3InferReq.img_len], rax
.cli_no_img:
    mov rdi, [rel g_cli_prompt]
    call cstr_len
    mov r12, rax                    // prompt/target len

    cmp dword [rel g_cli_mode], 2
    je .cli_point

    // --ask mode
    lea rax, [rel str_sys_qa]
    mov [rel g_cli_req + M3InferReq.sys_ptr], rax
    mov qword [rel g_cli_req + M3InferReq.sys_len], str_sys_qa_end - str_sys_qa
    mov rax, [rel g_cli_prompt]
    mov [rel g_cli_req + M3InferReq.user_ptr], rax
    mov [rel g_cli_req + M3InferReq.user_len], r12
    mov dword [rel g_cli_req + M3InferReq.max_toks], 256
    lea rdi, [rel g_cli_req]
    call run_infer_single
    test rax, rax
    js .cli_infer_fail
    mov r13, rax
    mov edi, sys.STDOUT
    mov rsi, [rel g_out_text]
    mov rdx, r13
    call linux.write_all
    mov edi, sys.STDOUT
    lea rsi, [rel str_nl]
    mov edx, 1
    call linux.write_all
    call unload_engine
    xor edi, edi
    call linux.exit

.cli_point:
    // --point mode requires an actual image (reject "-" or "none") and target <= 65536 bytes
    cmp qword [rel g_cli_req + M3InferReq.img_len], 0
    je .usage
    test r12, r12
    jz .usage
    cmp r12, 65536
    ja .usage
    // Prepend "Point to " unless target already starts with "Point"/"point"
    mov r13, [rel g_str_scr]
    add r13, 8388608
    cmp r12, 5
    jb .cli_pt_prep
    mov rsi, [rel g_cli_prompt]
    mov ecx, [rsi]
    or ecx, 0x20202020
    cmp ecx, 0x6e696f70
    jne .cli_pt_prep
    cmp byte [rsi + 4], 't'
    je .cli_pt_asis
    cmp byte [rsi + 4], 'T'
    je .cli_pt_asis
.cli_pt_prep:
    mov rdi, r13
    lea rsi, [rel str_pt_pfx]
    mov edx, 9
    call mem.copy
    lea rdi, [r13 + 9]
    mov rsi, [rel g_cli_prompt]
    mov rdx, r12
    call mem.copy
    lea rax, [r12 + 9]
    mov [rel g_cli_req + M3InferReq.user_ptr], r13
    mov [rel g_cli_req + M3InferReq.user_len], rax
    jmp .cli_pt_run
.cli_pt_asis:
    mov rax, [rel g_cli_prompt]
    mov [rel g_cli_req + M3InferReq.user_ptr], rax
    mov [rel g_cli_req + M3InferReq.user_len], r12
.cli_pt_run:
    mov dword [rel g_cli_req + M3InferReq.max_toks], 96
    lea rdi, [rel g_cli_req]
    call run_infer_single
    test rax, rax
    js .cli_infer_fail
    mov r14, rax

    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_resp_buf]
    mov edx, RESP_BUF_CAP - 4
    call json.writer_init
    mov rdi, [rel g_out_text]
    mov rsi, r14
    mov edx, [rel g_cli_req + M3InferReq.out_img_w]
    mov ecx, [rel g_cli_req + M3InferReq.out_img_h]
    lea r8, [rel g_cli_jw]
    call write_point_json
    mov rcx, [rel g_cli_jw + json.JsonWriter.len]
    mov rsi, [rel g_resp_buf]
    mov byte [rsi + rcx], 10
    inc rcx
    mov edi, sys.STDOUT
    mov rdx, rcx
    call linux.write_all
    call unload_engine
    xor edi, edi
    call linux.exit

.cli_compare:
    // Build a JSON request from CLI args in g_req_buf and reuse exec_compare_common!
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_req_buf]
    mov edx, 65536
    call json.writer_init

    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_j_ref_pre]
    mov edx, str_j_ref_pre_end - str_j_ref_pre
    call json.writer_raw
    mov rdi, [rel g_cli_ref]
    call cstr_len
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_cli_ref]
    mov rdx, rax
    call json.writer_string

    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_j_cand_mid]
    mov edx, str_j_cand_mid_end - str_j_cand_mid
    call json.writer_raw
    mov rdi, [rel g_cli_cand]
    call cstr_len
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_cli_cand]
    mov rdx, rax
    call json.writer_string

    cmp qword [rel g_cli_vlm], 0
    je .cc_ppd
    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_j_vlm_mid]
    mov edx, str_j_vlm_mid_end - str_j_vlm_mid
    call json.writer_raw
    mov rdi, [rel g_cli_vlm]
    call cstr_len
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_cli_vlm]
    mov rdx, rax
    call json.writer_string

.cc_ppd:
    cmp qword [rel g_cli_ppd], 0
    je .cc_tol
    // Validate CLI --ppd contains only JSON number characters [0-9.eE+-] (prevents JSON injection)
    mov rdi, [rel g_cli_ppd]
    call cstr_len
    test rax, rax
    jz .usage
    mov r12, rax
    mov rsi, [rel g_cli_ppd]
    xor ecx, ecx
.cc_ppd_chk:
    cmp rcx, r12
    jae .cc_ppd_ok
    movzx edx, byte [rsi + rcx]
    cmp dl, '0'
    jb .cc_ppd_sym
    cmp dl, '9'
    jbe .cc_ppd_nx
.cc_ppd_sym:
    cmp dl, '.'
    je .cc_ppd_nx
    cmp dl, 'e'
    je .cc_ppd_nx
    cmp dl, 'E'
    je .cc_ppd_nx
    cmp dl, '+'
    je .cc_ppd_nx
    cmp dl, '-'
    jne .usage
.cc_ppd_nx:
    inc rcx
    jmp .cc_ppd_chk
.cc_ppd_ok:
    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_j_ppd_mid]
    mov edx, str_j_ppd_mid_end - str_j_ppd_mid
    call json.writer_raw
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_cli_ppd]
    mov rdx, r12
    call json.writer_raw

.cc_tol:
    cmp qword [rel g_cli_tol], 0
    je .cc_rsz
    // Validate CLI --tolerance as strict u64 and emit via json.writer_u64 (prevents JSON injection)
    mov rdi, [rel g_cli_tol]
    call cstr_len
    mov rsi, rax
    mov rdi, [rel g_cli_tol]
    call fmt.parse_u64
    test rdx, rdx
    jz .usage
    mov r12, rax
    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_j_tol_mid]
    mov edx, str_j_tol_mid_end - str_j_tol_mid
    call json.writer_raw
    lea rdi, [rel g_cli_jw]
    mov rsi, r12
    call json.writer_u64

.cc_rsz:
    cmp qword [rel g_cli_resize], 0
    je .cc_heat
    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_j_rsz_mid]
    mov edx, str_j_rsz_mid_end - str_j_rsz_mid
    call json.writer_raw
    mov rdi, [rel g_cli_resize]
    call cstr_len
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_cli_resize]
    mov rdx, rax
    call json.writer_string

.cc_heat:
    cmp qword [rel g_cli_heat], 0
    je .cc_comp
    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_j_heat_mid]
    mov edx, str_j_heat_mid_end - str_j_heat_mid
    call json.writer_raw
    mov rdi, [rel g_cli_heat]
    call cstr_len
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_cli_heat]
    mov rdx, rax
    call json.writer_string

.cc_comp:
    cmp qword [rel g_cli_comp], 0
    je .cc_close
    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_j_comp_mid]
    mov edx, str_j_comp_mid_end - str_j_comp_mid
    call json.writer_raw
    mov rdi, [rel g_cli_comp]
    call cstr_len
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_cli_comp]
    mov rdx, rax
    call json.writer_string

.cc_close:
    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_rbrace]
    mov edx, 1
    call json.writer_raw

    mov rdi, [rel g_req_buf]
    mov rsi, [rel g_cli_jw + json.JsonWriter.len]
    mov rdx, [rel g_json_toks]
    mov ecx, JSON_TOKS_CAP
    lea r8, [rel g_cli_doc]
    call json.parse
    test rax, rax
    jz .usage

    lea rdi, [rel g_cli_doc]
    xor esi, esi
    mov rdx, [rel g_resp_buf]
    mov ecx, RESP_BUF_CAP - 4
    call exec_compare_common
    test rax, rax
    js .cli_cmp_err
    mov rcx, rax
    mov rsi, [rel g_resp_buf]
    mov byte [rsi + rcx], 10
    inc rcx
    mov edi, sys.STDOUT
    mov rdx, rcx
    call linux.write_all
    call unload_engine
    xor edi, edi
    call linux.exit

.cli_analyze:
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_req_buf]
    mov edx, 65536
    call json.writer_init
    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_j_img_pre]
    mov edx, str_j_img_pre_end - str_j_img_pre
    call json.writer_raw
    mov rdi, [rel g_cli_img]
    call cstr_len
    lea rdi, [rel g_cli_jw]
    mov rsi, [rel g_cli_img]
    mov rdx, rax
    call json.writer_string
    lea rdi, [rel g_cli_jw]
    lea rsi, [rel str_rbrace]
    mov edx, 1
    call json.writer_raw

    mov rdi, [rel g_req_buf]
    mov rsi, [rel g_cli_jw + json.JsonWriter.len]
    mov rdx, [rel g_json_toks]
    mov ecx, JSON_TOKS_CAP
    lea r8, [rel g_cli_doc]
    call json.parse
    test rax, rax
    jz .usage

    lea rdi, [rel g_cli_doc]
    xor esi, esi
    mov rdx, [rel g_resp_buf]
    mov ecx, RESP_BUF_CAP - 4
    call exec_analyze_common
    test rax, rax
    js .cli_cmp_err
    mov rcx, rax
    mov rsi, [rel g_resp_buf]
    mov byte [rsi + rcx], 10
    inc rcx
    mov edi, sys.STDOUT
    mov rdx, rcx
    call linux.write_all
    xor edi, edi
    call linux.exit

.cli_cmp_err:
    cmp rax, -4
    je .cli_dim_err
    cmp rax, -1
    je .usage
    lea rdi, [rel msg_fimg]
    mov esi, msg_fimg_end - msg_fimg
    call log_str
    mov edi, 6
    call linux.exit
.cli_dim_err:
    lea rdi, [rel str_err_dim_txt]
    mov esi, str_err_dim_txt_end - str_err_dim_txt
    call log_str
    mov edi, sys.STDERR
    lea rsi, [rel str_nl]
    mov edx, 1
    call linux.write_all
    mov edi, 7
    call linux.exit

.cli_infer_fail:
    cmp dword [rel g_cli_req + M3InferReq.out_err], 3
    je .fail_eng
    lea rdi, [rel msg_fimg]
    mov esi, msg_fimg_end - msg_fimg
    call log_str
    mov edi, 6
    call linux.exit

.show_help:
    mov edi, sys.STDOUT
    lea rsi, [rel msg_usage]
    mov edx, msg_usage_end - msg_usage
    call linux.write_all
    xor edi, edi
    call linux.exit

.show_ver:
    mov edi, sys.STDOUT
    lea rsi, [rel msg_version]
    mov edx, msg_version_end - msg_version
    call linux.write_all
    xor edi, edi
    call linux.exit

.usage:
    mov edi, sys.STDERR
    lea rsi, [rel msg_usage]
    mov edx, msg_usage_end - msg_usage
    call linux.write_all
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
emit ff.text
emit fb.text
emit prs.text
emit json.text
emit codec.text
emit imgdec.text
emit iscale.text
emit im.text
emit ig.text
emit cmpb.text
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
emit mcp.text

align 256
emit codec.rodata
emit imgdec.rodata
emit imgp.rodata
emit eng.rodata
emit mcp.rodata
emit cmpb.rodata

// ============================================================================
// Strings & Templates
// ============================================================================
msg_usage:
    byte "Usage: molmo3_server [options] <model.m3k> <tokenizer.m3t> [port=8090]\n"
    byte "Options:\n"
    byte "  --mcp                  Run as native stdio MCP server (lazy VRAM, 300s idle unload)\n"
    byte "  --lazy | --eager       Load GPU weights on first request (0 B VRAM idle) or at startup\n"
    byte "  --idle-timeout <sec>   Auto-unload VRAM after <sec> idle (0 disables; default 300 in --mcp/--lazy)\n"
    byte "  --port <N>             TCP listen port on 127.0.0.1 (default 8090)\n"
    byte "  --device <path>        Override discrete DRM render node (e.g. /dev/dri/renderD128)\n"
    byte "  --ask <img|-> <prompt> One-shot multimodal or text query to stdout\n"
    byte "  --point <img> <target> One-shot pixel grounding JSON to stdout\n"
    byte "  --compare <ref> <cand> Comparative analysis (Pixel Diff, SSIM, LDR-FLIP, Edges, optional VLM)\n"
    byte "  --analyze <img>        Standalone 0-VRAM single-image geometry/edge/margin/clipping analysis\n"
    byte "  --vlm <off|auto|always> VLM mode for --compare (default off standalone, auto with model)\n"
    byte "  --ppd <N>              Viewing pixels-per-degree for LDR-FLIP (default 67)\n"
    byte "  --tolerance <N>        Per-channel LSB tolerance for changed_gt_tol (default 0)\n"
    byte "  --resize <fail|overlap|pad|scale> Dimension mismatch handling for --compare\n"
    byte "  --out-heatmap <path>   Write Magma LDR-FLIP heatmap PNG\n"
    byte "  --out-composite <path> Write annotated comparison composite PNG\n"
    byte "  -V, --version          Print version and exit\n"
    byte "  -h, --help             Print this help and exit\n"
msg_usage_end:
msg_version:     byte "molmo3_server 2.0.0 (molmo3-sapphire-rdna2)\n"
msg_version_end:
msg_loading:     byte "MOLMO3_SERVER: loading weights into discrete RX 6700 XT VRAM...\n"
msg_loading_end:
msg_ready:       byte "MOLMO3_SERVER_READY\n"
msg_ready_end:
msg_ftok:        byte "ERR: failed to load .m3t tokenizer\n"
msg_ftok_end:
msg_feng:        byte "ERR: failed to init Molmo3 GPU engine\n"
msg_feng_end:
msg_fimg:        byte "ERR: failed to read or decode image\n"
msg_fimg_end:
msg_fnet:        byte "ERR: failed to bind TCP port\n"
msg_fnet_end:

str_f_help:      byte "--help", 0
str_f_h:         byte "-h", 0
str_f_ver:       byte "--version", 0
str_f_V:         byte "-V", 0
str_f_mcp:       byte "--mcp", 0
str_f_lazy:      byte "--lazy", 0
str_f_eager:     byte "--eager", 0
str_f_idle:      byte "--idle-timeout", 0
str_f_port:      byte "--port", 0
str_f_dev:       byte "--device", 0
str_f_ask:       byte "--ask", 0
str_f_point:     byte "--point", 0
str_f_compare:   byte "--compare", 0
str_f_analyze:   byte "--analyze", 0
str_f_vlm:       byte "--vlm", 0
str_f_ppd:       byte "--ppd", 0
str_f_tol:       byte "--tolerance", 0
str_f_resize:    byte "--resize", 0
str_f_out_heat:  byte "--out-heatmap", 0
str_f_out_comp:  byte "--out-composite", 0
str_none:        byte "none", 0

str_ctype_json:  byte "application/json", 0
str_k_stream:    byte "stream", 0
str_k_max_tokens:byte "max_tokens", 0
str_k_max_comp:  byte "max_completion_tokens", 0
str_k_messages:  byte "messages", 0
str_k_role:      byte "role", 0
str_k_content:   byte "content", 0
str_k_type:      byte "type", 0
str_k_url:       byte "url", 0
str_k_jsonrpc:   byte "jsonrpc", 0
str_v_20:        byte "2.0", 0
str_k_method:    byte "method", 0
str_k_params:    byte "params", 0
str_k_pver:      byte "protocolVersion", 0
str_k_name:      byte "name", 0
str_k_args:      byte "arguments", 0
str_k_image:     byte "image", 0
str_k_prompt:    byte "prompt", 0
str_k_target:    byte "target", 0
str_k_region:    byte "region_hint", 0
str_k_ref:       byte "ref", 0
str_k_cand:      byte "cand", 0
str_k_vlm:       byte "vlm", 0
str_k_ppd:       byte "ppd", 0
str_k_tolerance: byte "tolerance", 0
str_k_resize_mode: byte "resize_mode", 0
str_k_max_regions: byte "max_regions", 0
str_k_merge_pad: byte "merge_pad", 0
str_k_flip_thresh: byte "flip_thresh", 0
str_k_roi:       byte "roi", 0
str_k_ignore:    byte "ignore", 0
str_k_out_heatmap: byte "out_heatmap", 0
str_k_out_composite: byte "out_composite", 0
str_k_x:         byte "x", 0
str_k_y:         byte "y", 0
str_k_w:         byte "w", 0
str_k_h:         byte "h", 0
str_v_off:       byte "off", 0
str_v_auto:      byte "auto", 0
str_v_always:    byte "always", 0
str_v_fail:      byte "fail", 0
str_v_overlap:   byte "overlap", 0
str_v_pad:       byte "pad", 0
str_v_scale:     byte "scale", 0

str_m_init:      byte "initialize", 0
str_m_ping:      byte "ping", 0
str_m_shut:      byte "shutdown", 0
str_m_tlist:     byte "tools/list", 0
str_m_tcall:     byte "tools/call", 0
str_tool_status: byte "status", 0
str_tool_unload: byte "unload", 0
str_tool_inspect:byte "inspect", 0
str_tool_ocr:    byte "ocr", 0
str_tool_point:  byte "point", 0
str_tool_ask:    byte "ask", 0
str_tool_compare:byte "compare", 0
str_tool_analyze:byte "analyze", 0

str_r_user:      byte "user", 0
str_r_assistant: byte "assistant", 0
str_r_system:    byte "system", 0
str_r_developer: byte "developer", 0
str_t_text:      byte "text", 0
str_t_imgurl:    byte "image_url", 0
str_fr_stop:     byte "stop", 0
str_fr_length:   byte "length", 0
str_null:        byte "null"
str_empty_obj:   byte "{}"
str_rbrace:      byte "}"
str_nl:          byte 10
str_sys_sep:     byte 10, 10
str_pt_pfx:      byte "Point to "

str_tpl_user:    byte "<|im_start|>user", 10
str_tpl_user_end:
str_tpl_asst:    byte "<|im_start|>assistant", 10
str_tpl_asst_end:
str_tpl_end:     byte "<|im_end|>", 10
str_tpl_end_end:

str_sys_qa:      byte "You are a precise UI visual verification assistant. Report exact visible text, layout alignment, clipping, colors, and visual defects concisely."
str_sys_qa_end:
str_def_inspect: byte "Describe this UI screenshot accurately. Transcribe all visible headings, banners, and button labels verbatim, and note any clipping, overlap, or visual defects."
str_def_inspect_end:
str_sys_ocr:     byte "Transcribe all visible text verbatim in reading order, preserving exact punctuation and capitalization. Reply in plain text only."
str_sys_ocr_end:
str_sys_cmp:     byte "You are a precise visual regression engineer. Use the deterministic Pixel Diff, SSIM, NVIDIA LDR-FLIP, and Edge/Shift/Clipping measurements together with the annotated comparison image to explain what changed in each numbered region and give concrete, actionable fixes."
str_sys_cmp_end:
str_def_ocr:     byte "Read all visible text in this image verbatim."
str_def_ocr_end:

str_st_pre:      byte "{\"status\":\"ok\",\"engine\":\"molmo3-sapphire-rdna2\",\"loaded\":"
str_st_pre_end:
str_st_idle:     byte ",\"idle_timeout_sec\":"
str_st_idle_end:
str_st_node:     byte ",\"render_node\":"
str_st_node_end:
str_st_devid:    byte ",\"device_id\":"
str_st_devid_end:
str_st_cu:       byte ",\"cu_count\":"
str_st_cu_end:
str_st_vram:     byte ",\"vram_mib\":"
str_st_vram_end:
str_st_ttft:     byte ",\"last_ttft_ms\":"
str_st_ttft_end:
str_st_dec:      byte ",\"last_decode_ms\":"
str_st_dec_end:
str_st_ptok:     byte ",\"last_prompt_tokens\":"
str_st_ptok_end:
str_st_ctok:     byte ",\"last_completion_tokens\":"
str_st_ctok_end:

str_pt_pre:      byte "{\"width\":"
str_pt_pre_end:
str_pt_h:        byte ",\"height\":"
str_pt_h_end:
str_pt_arr:      byte ",\"points\":"
str_pt_arr_end:
str_pt_cnt:      byte ",\"count\":"
str_pt_cnt_end:
str_pt_txt:      byte ",\"text\":"
str_pt_txt_end:
str_pt_ttft:     byte ",\"ttft_ms\":"
str_pt_ttft_end:
str_pt_dec:      byte ",\"decode_ms\":"
str_pt_dec_end:

str_unloaded_body: byte "{\"status\":\"unloaded\",\"loaded\":false}"
str_unloaded_body_end:
str_models_body: byte "{\"object\":\"list\",\"data\":[{\"id\":\"molmo3-8b\",\"object\":\"model\",\"owned_by\":\"local-molmo3\"}]}"
str_models_body_end:
str_p_health:    byte "/health"
str_p_status:    byte "/v1/status"
str_p_models:    byte "/v1/models"
str_p_unload:    byte "/v1/unload"
str_p_point:     byte "/v1/point"
str_p_inspect:   byte "/v1/inspect"
str_p_compare:   byte "/v1/compare"
str_p_analyze:   byte "/v1/analyze"
str_p_mcp:       byte "/mcp"
str_p_chat:      byte "/v1/chat/completions"

str_404:         byte "{\"error\":{\"message\":\"not found\"}}"
str_404_end:
str_405:         byte "{\"error\":{\"message\":\"method not allowed\"}}"
str_405_end:
str_err_json:    byte "{\"error\":{\"message\":\"invalid request JSON\"}}"
str_err_json_end:
str_err_img:     byte "{\"error\":{\"message\":\"invalid image path or base64 payload\"}}"
str_err_img_end:
str_err_fmt:     byte "{\"error\":{\"message\":\"unsupported or corrupt image format (supports PNG/JPEG/WebP/BMP/GIF/QOI/TIFF/PNM/TGA)\"}}"
str_err_fmt_end:
str_err_gpu:     byte "{\"error\":{\"message\":\"GPU inference failed\"}}"
str_err_gpu_end:
str_err_cmp:     byte "{\"error\":{\"message\":\"image comparison/analysis processing failed\"}}"
str_err_cmp_end:
str_err_dim:     byte "{\"error\":{\"message\":\"image dimensions do not match (pass resize_mode: overlap|pad|scale to compare differing sizes)\"}}"
str_err_dim_end:

str_err_img_txt: byte "error: failed to read or base64-decode image source"
str_err_img_txt_end:
str_err_fmt_txt: byte "error: unsupported or corrupt image format (supports PNG/JPEG/WebP/BMP/GIF/QOI/TIFF/PNM/TGA) or mismatched model vit_grid"
str_err_fmt_txt_end:
str_err_dim_txt: byte "error: image dimensions do not match (pass resize_mode: overlap|pad|scale)"
str_err_dim_txt_end:
str_err_gpu_txt: byte "error: GPU inference failed on discrete RX 6700 XT"
str_err_gpu_txt_end:

str_j_ref_pre:   byte "{\"ref\":"
str_j_ref_pre_end:
str_j_cand_mid:  byte ",\"cand\":"
str_j_cand_mid_end:
str_j_vlm_mid:   byte ",\"vlm\":"
str_j_vlm_mid_end:
str_j_ppd_mid:   byte ",\"ppd\":"
str_j_ppd_mid_end:
str_j_tol_mid:   byte ",\"tolerance\":"
str_j_tol_mid_end:
str_j_rsz_mid:   byte ",\"resize_mode\":"
str_j_rsz_mid_end:
str_j_heat_mid:  byte ",\"out_heatmap\":"
str_j_heat_mid_end:
str_j_comp_mid:  byte ",\"out_composite\":"
str_j_comp_mid_end:
str_j_img_pre:   byte "{\"image\":"
str_j_img_pre_end:

str_e_parse:     byte "parse error", 0
str_e_invreq:    byte "invalid request", 0
str_e_method:    byte "method not found", 0
str_e_params:    byte "invalid params", 0
str_e_unktool:   byte "unknown tool", 0
str_e_noimg:     byte "missing required argument: image", 0
str_e_notgt:     byte "missing required argument: target", 0
str_e_noprm:     byte "missing required argument: prompt", 0
str_e_internal:  byte "internal error: response buffer overflow", 0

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
str_cc_usage:    byte "}],\"usage\":{\"prompt_tokens\":"
str_cc_usage_end:
str_cc_ctok:     byte ",\"completion_tokens\":"
str_cc_ctok_end:
str_cc_ttok:     byte ",\"total_tokens\":"
str_cc_ttok_end:
str_cc_tim:      byte "},\"timings\":{\"ttft_ms\":"
str_cc_tim_end:
str_cc_dec:      byte ",\"decode_ms\":"
str_cc_dec_end:
str_cc_end:      byte "}}"
str_cc_end_end:

align 0x1000
file_end:

// ============================================================================
// Zero-Initialized BSS (in-memory only, 0 bytes on disk!)
// ============================================================================
region bss, address=file_end
    g_req_buf:          reserve u64, align=8
    g_raw_img:          reserve u64, align=8
    g_rgba_buf:         reserve u64, align=8
    g_rgba_buf2:        reserve u64, align=8
    g_png_scr:          reserve u64, align=8
    g_prep_pixels:      reserve u64, align=8
    g_prep_scr:         reserve u64, align=8
    g_json_toks:        reserve u64, align=8
    g_str_scr:          reserve u64, align=8
    g_resp_buf:         reserve u64, align=8
    g_out_text:         reserve u64, align=8
    g_sys_buf:          reserve u64, align=8
    g_model_path:       reserve u64, align=8
    g_tok_path:         reserve u64, align=8
    g_dev_path:         reserve u64, align=8
    g_cli_img:          reserve u64, align=8
    g_cli_prompt:       reserve u64, align=8
    g_cli_ref:          reserve u64, align=8
    g_cli_cand:         reserve u64, align=8
    g_cli_vlm:          reserve u64, align=8
    g_cli_ppd:          reserve u64, align=8
    g_cli_tol:          reserve u64, align=8
    g_cli_resize:       reserve u64, align=8
    g_cli_heat:         reserve u64, align=8
    g_cli_comp:         reserve u64, align=8
    g_idle_timeout_sec: reserve u64, align=8
    g_last_activity_ms: reserve u64, align=8
    g_last_ttft_ms:     reserve u64, align=8
    g_last_decode_ms:   reserve u64, align=8
    g_last_prompt_toks: reserve u32, align=4
    g_last_comp_toks:   reserve u32, align=4
    g_port:             reserve u32, align=4
    g_mcp_mode:         reserve u32, align=4
    g_lazy_mode:        reserve u32, align=4
    g_log_stderr:       reserve u32, align=4
    g_cli_mode:         reserve u32, align=4
    g_eng_loaded:       reserve u32, align=4
    g_prompt_len:       reserve u32, align=4
    g_img_special_ids:  reserve u32[6], align=4
    g_accept_pfd:       reserve sys.PollFd, align=8
    g_cli_req:          reserve M3InferReq, align=8
    g_cli_jw:           reserve json.JsonWriter, align=8
    g_cli_doc:          reserve json.JsonDoc, align=8
    g_stat_buf:         reserve u8[144], align=8
    g_utf8_buf:         reserve u8[256], align=16
    g_pt_fmt:           reserve u8[64], align=16
    g_tok:              reserve tok.Tokenizer, align=16
    g_tok_scratch:      reserve u32[4096], align=16
    g_prompt_ids:       reserve u32[MAX_PROMPT_TOKS], align=16
    g_max_kv_buf:       reserve u32[MAX_PROMPT_TOKS], align=16
    g_pooling_buf:      reserve u32[6400], align=16
    g_pos_ids_buf:      reserve u32[19683], align=16
    g_eng:              reserve eng.M3Engine, align=16
    bss_end:
end
