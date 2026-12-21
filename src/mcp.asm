// src/mcp.asm — Bare-Metal Model Context Protocol (JSON-RPC 2.0) Builder & Point Parser
// Pure Sapphire x86-64 library: emits 0 bytes on import.
// Provides 7 contract-verified routines for the molmo3_server MCP stdio/HTTP transport:
//   - mcp_parse_points_json : Molmo3 <points coords="(x,y)#id">label</points> -> JSON array
//   - mcp_extract_id        : JSON-RPC request id extraction from parsed JsonDoc
//   - mcp_build_initialize  : initialize response with protocolVersion/capabilities/instructions
//   - mcp_build_tools_list  : tools/list response with 8 Molmo3 tool schemas
//   - mcp_build_empty_ok    : generic empty {} result response
//   - mcp_build_tool_text   : tools/call text content response (escaped, with isError)
//   - mcp_build_error       : JSON-RPC error response
//
// Dependencies: std/mem.asm, std/fmt.asm, std/json.asm (emitted by the server, not here).

import "std/mem.asm" as mem
import "std/fmt.asm" as fmt
import "std/json.asm" as json

if_arch x86_64

// ============================================================================
// Machine-Checkable Contracts
// ============================================================================

// mcp_parse_points_json(rdi=text, rsi=text_len, rdx=JsonWriter*) -> rax=point_count
contract mcp_parse_points_json
    inputs    rdi, rsi, rdx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 256
    stack_net 0
end

// mcp_extract_id(rdi=const JsonDoc*, esi=root_idx, rdx=out_buf, rcx=out_cap) -> rax=len_or_0
contract mcp_extract_id
    inputs    rdi, rsi, rdx, rcx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 320
    stack_net 0
end

// mcp_build_initialize(rdi=id_raw, rsi=id_len, rdx=pver_or_0, rcx=pver_len, r8=JsonWriter*) -> rax=1/0
contract mcp_build_initialize
    inputs    rdi, rsi, rdx, rcx, r8
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 128
    stack_net 0
end

// mcp_build_tools_list(rdi=id_raw, rsi=id_len, rdx=JsonWriter*) -> rax=1/0
contract mcp_build_tools_list
    inputs    rdi, rsi, rdx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 128
    stack_net 0
end

// mcp_build_empty_ok(rdi=id_raw, rsi=id_len, rdx=JsonWriter*) -> rax=1/0
contract mcp_build_empty_ok
    inputs    rdi, rsi, rdx
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 128
    stack_net 0
end

// mcp_build_tool_text(rdi=id_raw, rsi=id_len, rdx=text, rcx=text_len, r8d=is_error, r9=JsonWriter*) -> rax=1/0
contract mcp_build_tool_text
    inputs    rdi, rsi, rdx, rcx, r8, r9
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 160
    stack_net 0
end

// mcp_build_error(rdi=id_raw, rsi=id_len, edx=code, rcx=msg_cstr, r8=JsonWriter*) -> rax=1/0
contract mcp_build_error
    inputs    rdi, rsi, rdx, rcx, r8
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 160
    stack_net 0
end

// ============================================================================
// Read-Only Constants & JSON Templates
// ============================================================================

region rodata, align=16
mcp_str_id_key:      byte "id", 0
mcp_s_null:          byte "null"
mcp_s_empty_cstr:    byte 0
mcp_s_lbracket:      byte "["
mcp_s_rbracket:      byte "]"
mcp_s_comma:         byte ","
mcp_s_rbrace:        byte "}"
mcp_s_obj_id:        byte "{\"id\":"
mcp_s_obj_x:         byte ",\"x\":"
mcp_s_obj_y:         byte ",\"y\":"
mcp_s_obj_label:     byte ",\"label\":"

mcp_s_rpc_pre:       byte "{\"jsonrpc\":\"2.0\",\"id\":"
mcp_s_rpc_pre_end:
mcp_s_init_mid:      byte ",\"result\":{\"protocolVersion\":"
mcp_s_init_mid_end:
mcp_s_default_pver:  byte "2025-11-25"
mcp_s_init_tail:     byte ",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"molmo3\",\"version\":\"2.0.0\"},\"instructions\":\"Local bare-metal Molmo3-8B vision server on discrete RX 6700 XT (lazy VRAM, 0 bytes when idle). Use tools.molmo3.point({image, target}) to get exact (x,y) pixel coordinates for UI clicks, tools.molmo3.inspect({image, prompt}) for visual QA, tools.molmo3.ocr({image}) for verbatim text, tools.molmo3.compare({ref, cand}) for deterministic Pixel Diff, SSIM, LDR-FLIP, edge/geometry/shift/clipping comparison with optional grounded Molmo3-8B VLM synthesis, tools.molmo3.analyze({image}) for deterministic geometry/edge/margin/line/tonal/clipping analysis (compare and analyze run deterministically at 0 B VRAM), and tools.molmo3.unload({}) when done to release VRAM. Accepts local file paths, file:// URIs, or data: URIs (PNG/JPEG/WebP/BMP/GIF/QOI/TIFF/PNM/TGA).\"}}"
mcp_s_init_tail_end:

mcp_s_empty_ok_tail: byte ",\"result\":{}}"
mcp_s_empty_ok_tail_end:

mcp_s_tools_pre:     byte ",\"result\":{\"tools\":["
mcp_s_tools_pre_end:
mcp_s_tools_list:
    byte "{\"name\":\"inspect\",\"description\":\"Inspect an image with a custom prompt for visual QA, layout analysis, or verification.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"image\":{\"type\":\"string\",\"description\":\"Local file path, file:// URI, or data: URI\"},\"prompt\":{\"type\":\"string\",\"description\":\"Question or instruction for the vision model\"},\"max_tokens\":{\"type\":\"integer\",\"description\":\"Maximum tokens to generate\"}},\"required\":[\"image\"]}}"
    byte ",{\"name\":\"ocr\",\"description\":\"Extract verbatim text from an image or region.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"image\":{\"type\":\"string\",\"description\":\"Local file path, file:// URI, or data: URI\"},\"region_hint\":{\"type\":\"string\",\"description\":\"Optional region hint describing where to read\"},\"max_tokens\":{\"type\":\"integer\",\"description\":\"Maximum tokens to generate\"}},\"required\":[\"image\"]}}"
    byte ",{\"name\":\"point\",\"description\":\"Locate a UI element or object and return exact pixel coordinates.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"image\":{\"type\":\"string\",\"description\":\"Local file path, file:// URI, or data: URI\"},\"target\":{\"type\":\"string\",\"description\":\"Element or object to locate in the image\"},\"max_tokens\":{\"type\":\"integer\",\"description\":\"Maximum tokens to generate\"}},\"required\":[\"image\",\"target\"]}}"
    byte ",{\"name\":\"ask\",\"description\":\"Ask Molmo3 a text question, optionally with an image.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\",\"description\":\"Question or instruction\"},\"image\":{\"type\":\"string\",\"description\":\"Optional local file path, file:// URI, or data: URI\"},\"system\":{\"type\":\"string\",\"description\":\"Optional system prompt\"},\"max_tokens\":{\"type\":\"integer\",\"description\":\"Maximum tokens to generate\"}},\"required\":[\"prompt\"]}}"
    byte ",{\"name\":\"status\",\"description\":\"Report server and GPU engine status.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}"
    byte ",{\"name\":\"unload\",\"description\":\"Release GPU VRAM and unload the model.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}"
    byte ",{\"name\":\"compare\",\"description\":\"Compare reference and candidate images with deterministic Pixel Diff, SSIM, NVIDIA LDR-FLIP, Edge/Geometry/Shift/Clipping analysis, and optional grounded Molmo3-8B VLM feedback (0 B VRAM when vlm is off or images pass).\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"ref\":{\"type\":\"string\",\"description\":\"Reference image path, file:// URI, or data: URI\"},\"cand\":{\"type\":\"string\",\"description\":\"Candidate image path, file:// URI, or data: URI\"},\"vlm\":{\"type\":\"string\",\"description\":\"VLM mode: auto (default, wakes GPU only on regressions), always, or off (0 B VRAM)\"},\"ppd\":{\"type\":\"number\",\"description\":\"Viewing pixels per degree for LDR-FLIP (default 67)\"},\"tolerance\":{\"type\":\"integer\",\"description\":\"Per-channel LSB tolerance for changed_gt_tol (default 0)\"},\"resize_mode\":{\"type\":\"string\",\"description\":\"Dimension mismatch handling: fail (default), overlap, pad, or scale\"},\"roi\":{\"type\":\"object\",\"description\":\"Optional region of interest {x, y, w, h}\"},\"ignore\":{\"type\":\"array\",\"description\":\"Optional array of ignore rectangles [{x, y, w, h}, ...]\"},\"max_regions\":{\"type\":\"integer\",\"description\":\"Maximum clustered diff regions to report (default 16)\"},\"merge_pad\":{\"type\":\"integer\",\"description\":\"Pixel dilation radius for merging nearby diff fragments (default 8)\"},\"flip_thresh\":{\"type\":\"number\",\"description\":\"FLIP threshold for diff region clustering (default 0.12)\"},\"out_heatmap\":{\"type\":\"string\",\"description\":\"Optional output PNG path for Magma FLIP heatmap\"},\"out_composite\":{\"type\":\"string\",\"description\":\"Optional output PNG path for annotated comparison composite\"},\"prompt\":{\"type\":\"string\",\"description\":\"Optional custom VLM question appended to deterministic findings\"},\"max_tokens\":{\"type\":\"integer\",\"description\":\"Maximum VLM tokens to generate (default 256)\"}},\"required\":[\"ref\",\"cand\"]}}"
    byte ",{\"name\":\"analyze\",\"description\":\"Deterministic single-image geometry, edge density, margins, layout lines, tonal contrast, and clipping analysis (0 B VRAM).\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"image\":{\"type\":\"string\",\"description\":\"Local file path, file:// URI, or data: URI\"},\"roi\":{\"type\":\"object\",\"description\":\"Optional region of interest {x, y, w, h}\"},\"ignore\":{\"type\":\"array\",\"description\":\"Optional array of ignore rectangles [{x, y, w, h}, ...]\"}},\"required\":[\"image\"]}}"
    byte "]}}"
mcp_s_tools_list_end:

mcp_s_tool_text_pre:  byte ",\"result\":{\"content\":[{\"type\":\"text\",\"text\":"
mcp_s_tool_text_pre_end:
mcp_s_tool_text_mid:  byte "}],\"isError\":"
mcp_s_tool_text_mid_end:
mcp_s_close2:         byte "}}"

mcp_s_error_pre:      byte ",\"error\":{\"code\":"
mcp_s_error_pre_end:
mcp_s_error_mid:      byte ",\"message\":"
mcp_s_error_mid_end:
end

// ============================================================================
// Implementation
// ============================================================================

region text, align=16

// Parse Molmo3 <points coords="(x,y)#id ...">label</points> tags (and bare tuples)
// into a JSON array [{"id":1,"x":123,"y":298,"label":"..."},...].
mcp_parse_points_json:
    frame save rbx, r12, r13, r14, r15, locals(label_ptr: u64, label_len: u64, scan_ptr: u64, scan_end: u64, single: u64, next_outer: u64, px: u64, py: u64, pid: u64, tuple_end: u64), align 16
        test rdi, rdi
        jz .fail
        test rdx, rdx
        jz .fail
        mov rbx, rdi                    // text base
        mov r12, rsi                    // text_len
        mov r13, rdx                    // jw
        xor r14, r14                    // count = 0
        xor r15, r15                    // outer pos = 0

        // Emit opening '['
        mov rdi, r13
        lea rsi, [rel mcp_s_lbracket]
        mov edx, 1
        call json.writer_raw

    .outer_lp:
        cmp r15, r12
        jae .outer_done
        mov rax, r12
        sub rax, r15
        cmp rax, 7
        jb .try_bare
        lea r10, [rbx + r15]
        cmp dword [r10], 0x696f703c     // "<poi"
        jne .try_bare
        cmp dword [r10 + 3], 0x73746e69 // "ints"
        jne .try_bare

        // Find '>' ending the <points ...> opening tag
        lea r11, [r15 + 7]
    .tag_gt_lp:
        cmp r11, r12
        jae .try_bare
        cmp byte [rbx + r11], 62
        je .tag_gt_found
        inc r11
        jmp .tag_gt_lp

    .tag_gt_found:
        // Label starts right after '>' and ends at </points> (or EOF)
        lea r8, [r11 + 1]               // label_start
        mov r9, r8                      // label_end scan cursor
    .find_close_lp:
        lea rax, [r9 + 9]
        cmp rax, r12
        ja .close_missing
        lea r10, [rbx + r9]
        cmp dword [r10], 0x6f702f3c     // "</po"
        jne .close_next
        cmp dword [r10 + 4], 0x73746e69 // "ints"
        jne .close_next
        cmp byte [r10 + 8], 62
        je .close_found
    .close_next:
        inc r9
        jmp .find_close_lp
    .close_missing:
        mov r9, r12
        mov [rsp + frame.next_outer], r12
        jmp .label_set
    .close_found:
        lea rax, [r9 + 9]
        mov [rsp + frame.next_outer], rax
    .label_set:
        lea r10, [rbx + r8]
        mov [rsp + frame.label_ptr], r10
        mov rax, r9
        sub rax, r8
        mov [rsp + frame.label_len], rax

        // Search for coords= inside opening tag [pos+7, tag_end)
        lea r8, [r15 + 7]
    .find_coords_lp:
        lea rax, [r8 + 7]
        cmp rax, r11
        ja .tag_no_coords
        lea r10, [rbx + r8]
        cmp dword [r10], 0x726f6f63     // "coor"
        jne .coords_next
        cmp word [r10 + 4], 0x7364      // "ds"
        jne .coords_next
        cmp byte [r10 + 6], 61
        je .coords_found
    .coords_next:
        inc r8
        jmp .find_coords_lp

    .tag_no_coords:
        mov r15, [rsp + frame.next_outer]
        jmp .outer_lp

    .coords_found:
        lea r8, [r8 + 7]
    .coords_ws:
        cmp r8, r11
        jae .tag_no_coords
        movzx eax, byte [rbx + r8]
        cmp al, 32
        je .coords_ws_inc
        cmp al, 9
        jb .coords_ws_done
        cmp al, 13
        jbe .coords_ws_inc
        jmp .coords_ws_done
    .coords_ws_inc:
        inc r8
        jmp .coords_ws
    .coords_ws_done:
        cmp al, 34
        je .coords_quoted
        cmp al, 39
        je .coords_quoted
        jmp .tag_no_coords
    .coords_quoted:
        movzx r9d, al                   // quote char
        inc r8
        mov [rsp + frame.scan_ptr], r8
    .find_quote_lp:
        cmp r8, r11
        jae .coords_q_end
        movzx eax, byte [rbx + r8]
        cmp eax, r9d
        je .coords_q_end
        inc r8
        jmp .find_quote_lp
    .coords_q_end:
        mov [rsp + frame.scan_end], r8
        mov qword [rsp + frame.single], 0
        jmp .inner_lp

    .try_bare:
        lea r10, [rbx + r15]
        cmp byte [r10], 40
        jne .outer_next_char
        mov qword [rsp + frame.label_ptr], 0
        mov qword [rsp + frame.label_len], 0
        mov [rsp + frame.scan_ptr], r15
        mov [rsp + frame.scan_end], r12
        mov qword [rsp + frame.single], 1

    // Inner tuple scanner over [scan_ptr, scan_end)
    .inner_lp:
        mov rax, [rsp + frame.scan_ptr]
        mov rcx, [rsp + frame.scan_end]
    .find_paren:
        cmp rax, rcx
        jae .inner_done
        cmp byte [rbx + rax], 40
        je .parse_at
        inc rax
        jmp .find_paren

    // Parse one (x,y)#id tuple at offset rax, bounded by rcx
    .parse_at:
        mov r8, rax                     // paren offset (for failure resume)
        lea r9, [r8 + 1]                // cursor

    .px_ws:
        cmp r9, rcx
        jae .parse_fail
        movzx eax, byte [rbx + r9]
        cmp al, 32
        je .px_ws_inc
        cmp al, 9
        jb .px_digits_start
        cmp al, 13
        jbe .px_ws_inc
        jmp .px_digits_start
    .px_ws_inc:
        inc r9
        jmp .px_ws
    .px_digits_start:
        xor r10, r10                    // x value
        xor r11d, r11d                  // digit count
    .px_digits_lp:
        cmp r9, rcx
        jae .px_digits_done
        movzx eax, byte [rbx + r9]
        sub eax, 48
        cmp eax, 9
        ja .px_digits_done
        cmp r11, 9
        jae .parse_fail
        imul r10, r10, 10
        add r10, rax
        inc r9
        inc r11
        jmp .px_digits_lp
    .px_digits_done:
        test r11, r11
        jz .parse_fail
        mov [rsp + frame.px], r10
    .px_trail_ws:
        cmp r9, rcx
        jae .parse_fail
        movzx eax, byte [rbx + r9]
        cmp al, 32
        je .px_trail_inc
        cmp al, 9
        jb .expect_comma
        cmp al, 13
        jbe .px_trail_inc
        jmp .expect_comma
    .px_trail_inc:
        inc r9
        jmp .px_trail_ws
    .expect_comma:
        cmp al, 44
        jne .parse_fail
        inc r9

    .py_ws:
        cmp r9, rcx
        jae .parse_fail
        movzx eax, byte [rbx + r9]
        cmp al, 32
        je .py_ws_inc
        cmp al, 9
        jb .py_digits_start
        cmp al, 13
        jbe .py_ws_inc
        jmp .py_digits_start
    .py_ws_inc:
        inc r9
        jmp .py_ws
    .py_digits_start:
        xor r10, r10
        xor r11d, r11d
    .py_digits_lp:
        cmp r9, rcx
        jae .py_digits_done
        movzx eax, byte [rbx + r9]
        sub eax, 48
        cmp eax, 9
        ja .py_digits_done
        cmp r11, 9
        jae .parse_fail
        imul r10, r10, 10
        add r10, rax
        inc r9
        inc r11
        jmp .py_digits_lp
    .py_digits_done:
        test r11, r11
        jz .parse_fail
        mov [rsp + frame.py], r10
    .py_trail_ws:
        cmp r9, rcx
        jae .parse_fail
        movzx eax, byte [rbx + r9]
        cmp al, 32
        je .py_trail_inc
        cmp al, 9
        jb .expect_rparen
        cmp al, 13
        jbe .py_trail_inc
        jmp .expect_rparen
    .py_trail_inc:
        inc r9
        jmp .py_trail_ws
    .expect_rparen:
        cmp al, 41
        jne .parse_fail
        inc r9

        // Optional #id
        xor r10, r10                    // id = 0
        cmp r9, rcx
        jae .tuple_ok
        cmp byte [rbx + r9], 35
        jne .tuple_ok
        inc r9
    .pid_ws:
        cmp r9, rcx
        jae .parse_fail
        movzx eax, byte [rbx + r9]
        cmp al, 32
        je .pid_ws_inc
        cmp al, 9
        jb .pid_digits_start
        cmp al, 13
        jbe .pid_ws_inc
        jmp .pid_digits_start
    .pid_ws_inc:
        inc r9
        jmp .pid_ws
    .pid_digits_start:
        xor r10, r10
        xor r11d, r11d
    .pid_digits_lp:
        cmp r9, rcx
        jae .pid_digits_done
        movzx eax, byte [rbx + r9]
        sub eax, 48
        cmp eax, 9
        ja .pid_digits_done
        cmp r11, 9
        jae .parse_fail
        imul r10, r10, 10
        add r10, rax
        inc r9
        inc r11
        jmp .pid_digits_lp
    .pid_digits_done:
        test r11, r11
        jz .parse_fail

    .tuple_ok:
        mov [rsp + frame.pid], r10
        mov [rsp + frame.tuple_end], r9

        // Emit {"id":...,"x":...,"y":...,"label":...}
        test r14, r14
        jz .no_comma
        mov rdi, r13
        lea rsi, [rel mcp_s_comma]
        mov edx, 1
        call json.writer_raw
    .no_comma:
        mov rdi, r13
        lea rsi, [rel mcp_s_obj_id]
        mov edx, 6
        call json.writer_raw
        mov rdi, r13
        mov rsi, [rsp + frame.pid]
        call json.writer_u64
        mov rdi, r13
        lea rsi, [rel mcp_s_obj_x]
        mov edx, 5
        call json.writer_raw
        mov rdi, r13
        mov rsi, [rsp + frame.px]
        call json.writer_u64
        mov rdi, r13
        lea rsi, [rel mcp_s_obj_y]
        mov edx, 5
        call json.writer_raw
        mov rdi, r13
        mov rsi, [rsp + frame.py]
        call json.writer_u64
        mov rdi, r13
        lea rsi, [rel mcp_s_obj_label]
        mov edx, 9
        call json.writer_raw
        mov rdi, r13
        mov rsi, [rsp + frame.label_ptr]
        mov rdx, [rsp + frame.label_len]
        call json.writer_string
        mov rdi, r13
        lea rsi, [rel mcp_s_rbrace]
        mov edx, 1
        call json.writer_raw
        test rax, rax
        jz .outer_done
        inc r14

        mov rax, [rsp + frame.tuple_end]
        mov [rsp + frame.scan_ptr], rax
        cmp qword [rsp + frame.single], 0
        je .inner_lp
        mov r15, rax
        jmp .outer_lp

    .parse_fail:
        cmp qword [rsp + frame.single], 0
        jne .bare_fail
        lea rax, [r8 + 1]
        mov [rsp + frame.scan_ptr], rax
        jmp .inner_lp
    .bare_fail:
        inc r15
        jmp .outer_lp

    .inner_done:
        mov r15, [rsp + frame.next_outer]
        jmp .outer_lp

    .outer_next_char:
        inc r15
        jmp .outer_lp

    .outer_done:
        mov rdi, r13
        lea rsi, [rel mcp_s_rbracket]
        mov edx, 1
        call json.writer_raw
        mov rax, r14
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// Extract the raw JSON "id" token bytes from a parsed request document.
// Returns >0 on success, 0 when "id" is absent (JSON-RPC notification), or -1 on invalid/oversized id.
mcp_extract_id:
    frame save rbx, r12, r13, align 16
        test rdi, rdi
        jz .zero
        mov rbx, rdi                    // doc
        mov r12, rdx                    // out_buf
        mov r13, rcx                    // out_cap
        mov esi, esi                    // zero-extend i32 root_idx
        lea rdx, [rel mcp_str_id_key]
        call json.object_get
        test rax, rax
        js .zero
        imul rax, rax, json.JsonToken.SIZE
        mov rcx, [rbx + json.JsonDoc.tokens]
        add rcx, rax
        // JSON-RPC 2.0 allows String, Number, or Null for "id" (reject Object/Array/Bool)
        movzx r8d, byte [rcx + json.JsonToken.kind]
        cmp r8d, json.JSON_STRING
        je .kind_ok
        cmp r8d, json.JSON_NUMBER
        je .kind_ok
        cmp r8d, json.JSON_NULL
        jne .invalid
    .kind_ok:
        mov eax, [rcx + json.JsonToken.start]
        mov edx, [rcx + json.JsonToken.end_off]
        cmp r8d, json.JSON_STRING
        jne .span_ok
        // JSON_STRING token span is interior without quotes; expand by 1 on each side for verbatim JSON token
        test eax, eax
        jz .invalid
        dec eax
        inc edx
    .span_ok:
        cmp rdx, [rbx + json.JsonDoc.len]
        ja .invalid
        cmp rdx, rax
        jbe .invalid
        sub rdx, rax
        test rdx, rdx
        jz .invalid
        cmp rdx, r13
        ja .invalid
        test r12, r12
        jz .invalid
        mov r13, rdx                    // len
        mov rdi, r12
        mov rsi, [rbx + json.JsonDoc.src]
        add rsi, rax
        call mem.copy
        mov rax, r13
        jmp .done
    .invalid:
        mov rax, -1
        jmp .done
    .zero:
        xor eax, eax
    .done:
    end
    ret

// Emit the MCP initialize response.
mcp_build_initialize:
    frame save rbx, r12, r13, r14, r15, align 16
        test r8, r8
        jz .fail
        mov rbx, rdi                    // id_raw
        mov r12, rsi                    // id_len
        mov r13, rdx                    // pver_ptr
        mov r14, rcx                    // pver_len
        mov r15, r8                     // jw

        mov rdi, r15
        lea rsi, [rel mcp_s_rpc_pre]
        mov edx, mcp_s_rpc_pre_end - mcp_s_rpc_pre
        call json.writer_raw
        test rax, rax
        jz .fail

        test r12, r12
        jz .id_null
        mov rdi, r15
        mov rsi, rbx
        mov rdx, r12
        call json.writer_raw
        test rax, rax
        jz .fail
        jmp .id_done
    .id_null:
        mov rdi, r15
        lea rsi, [rel mcp_s_null]
        mov edx, 4
        call json.writer_raw
        test rax, rax
        jz .fail
    .id_done:
        mov rdi, r15
        lea rsi, [rel mcp_s_init_mid]
        mov edx, mcp_s_init_mid_end - mcp_s_init_mid
        call json.writer_raw
        test rax, rax
        jz .fail

        mov rdi, r15
        test r13, r13
        jz .default_pver
        test r14, r14
        jz .default_pver
        mov rsi, r13
        mov rdx, r14
        call json.writer_string
        test rax, rax
        jz .fail
        jmp .pver_done
    .default_pver:
        lea rsi, [rel mcp_s_default_pver]
        mov edx, 10
        call json.writer_string
        test rax, rax
        jz .fail
    .pver_done:
        mov rdi, r15
        lea rsi, [rel mcp_s_init_tail]
        mov edx, mcp_s_init_tail_end - mcp_s_init_tail
        call json.writer_raw
        test rax, rax
        jz .fail
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// Emit the MCP tools/list response with all 6 Molmo3 tools.
mcp_build_tools_list:
    frame save rbx, r12, r13, align 16
        test rdx, rdx
        jz .fail
        mov rbx, rdi                    // id_raw
        mov r12, rsi                    // id_len
        mov r13, rdx                    // jw

        mov rdi, r13
        lea rsi, [rel mcp_s_rpc_pre]
        mov edx, mcp_s_rpc_pre_end - mcp_s_rpc_pre
        call json.writer_raw
        test rax, rax
        jz .fail

        test r12, r12
        jz .id_null
        mov rdi, r13
        mov rsi, rbx
        mov rdx, r12
        call json.writer_raw
        test rax, rax
        jz .fail
        jmp .id_done
    .id_null:
        mov rdi, r13
        lea rsi, [rel mcp_s_null]
        mov edx, 4
        call json.writer_raw
        test rax, rax
        jz .fail
    .id_done:
        mov rdi, r13
        lea rsi, [rel mcp_s_tools_pre]
        mov edx, mcp_s_tools_pre_end - mcp_s_tools_pre
        call json.writer_raw
        test rax, rax
        jz .fail

        mov rdi, r13
        lea rsi, [rel mcp_s_tools_list]
        mov edx, mcp_s_tools_list_end - mcp_s_tools_list
        call json.writer_raw
        test rax, rax
        jz .fail
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// Emit a generic JSON-RPC success response with an empty result object.
mcp_build_empty_ok:
    frame save rbx, r12, r13, align 16
        test rdx, rdx
        jz .fail
        mov rbx, rdi                    // id_raw
        mov r12, rsi                    // id_len
        mov r13, rdx                    // jw

        mov rdi, r13
        lea rsi, [rel mcp_s_rpc_pre]
        mov edx, mcp_s_rpc_pre_end - mcp_s_rpc_pre
        call json.writer_raw
        test rax, rax
        jz .fail

        test r12, r12
        jz .id_null
        mov rdi, r13
        mov rsi, rbx
        mov rdx, r12
        call json.writer_raw
        test rax, rax
        jz .fail
        jmp .id_done
    .id_null:
        mov rdi, r13
        lea rsi, [rel mcp_s_null]
        mov edx, 4
        call json.writer_raw
        test rax, rax
        jz .fail
    .id_done:
        mov rdi, r13
        lea rsi, [rel mcp_s_empty_ok_tail]
        mov edx, mcp_s_empty_ok_tail_end - mcp_s_empty_ok_tail
        call json.writer_raw
        test rax, rax
        jz .fail
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// Emit a tools/call text content response with JSON-escaped text and isError flag.
mcp_build_tool_text:
    frame save rbx, r12, r13, r14, r15, locals(is_err: u64), align 16
        test r9, r9
        jz .fail
        mov rbx, rdi                    // id_raw
        mov r12, rsi                    // id_len
        mov r13, rdx                    // text
        mov r14, rcx                    // text_len
        mov r15, r9                     // jw
        mov eax, r8d
        and eax, 1
        mov [rsp + frame.is_err], rax
        test r13, r13
        jnz .text_ok
        xor r14, r14
    .text_ok:
        mov rdi, r15
        lea rsi, [rel mcp_s_rpc_pre]
        mov edx, mcp_s_rpc_pre_end - mcp_s_rpc_pre
        call json.writer_raw
        test rax, rax
        jz .fail

        test r12, r12
        jz .id_null
        mov rdi, r15
        mov rsi, rbx
        mov rdx, r12
        call json.writer_raw
        test rax, rax
        jz .fail
        jmp .id_done
    .id_null:
        mov rdi, r15
        lea rsi, [rel mcp_s_null]
        mov edx, 4
        call json.writer_raw
        test rax, rax
        jz .fail
    .id_done:
        mov rdi, r15
        lea rsi, [rel mcp_s_tool_text_pre]
        mov edx, mcp_s_tool_text_pre_end - mcp_s_tool_text_pre
        call json.writer_raw
        test rax, rax
        jz .fail

        mov rdi, r15
        mov rsi, r13
        mov rdx, r14
        call json.writer_string
        test rax, rax
        jz .fail

        mov rdi, r15
        lea rsi, [rel mcp_s_tool_text_mid]
        mov edx, mcp_s_tool_text_mid_end - mcp_s_tool_text_mid
        call json.writer_raw
        test rax, rax
        jz .fail

        mov rdi, r15
        mov rsi, [rsp + frame.is_err]
        call json.writer_bool
        test rax, rax
        jz .fail

        mov rdi, r15
        lea rsi, [rel mcp_s_close2]
        mov edx, 2
        call json.writer_raw
        test rax, rax
        jz .fail
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

// Emit a JSON-RPC error response with raw id (or null) and escaped C-string message.
mcp_build_error:
    frame save rbx, r12, r13, r14, r15, align 16
        test r8, r8
        jz .fail
        mov rbx, rdi                    // id_raw
        mov r12, rsi                    // id_len
        movsxd r15, edx                 // code (i64)
        mov r13, rcx                    // msg_cstr
        mov r14, r8                     // jw
        test r13, r13
        jnz .msg_ok
        lea r13, [rel mcp_s_empty_cstr] // safe empty message
    .msg_ok:
        mov rdi, r14
        lea rsi, [rel mcp_s_rpc_pre]
        mov edx, mcp_s_rpc_pre_end - mcp_s_rpc_pre
        call json.writer_raw
        test rax, rax
        jz .fail

        test r12, r12
        jz .id_null
        mov rdi, r14
        mov rsi, rbx
        mov rdx, r12
        call json.writer_raw
        test rax, rax
        jz .fail
        jmp .id_done
    .id_null:
        mov rdi, r14
        lea rsi, [rel mcp_s_null]
        mov edx, 4
        call json.writer_raw
        test rax, rax
        jz .fail
    .id_done:
        mov rdi, r14
        lea rsi, [rel mcp_s_error_pre]
        mov edx, mcp_s_error_pre_end - mcp_s_error_pre
        call json.writer_raw
        test rax, rax
        jz .fail

        mov rdi, r14
        mov rsi, r15
        call json.writer_i64
        test rax, rax
        jz .fail

        mov rdi, r14
        lea rsi, [rel mcp_s_error_mid]
        mov edx, mcp_s_error_mid_end - mcp_s_error_mid
        call json.writer_raw
        test rax, rax
        jz .fail

        // Compute C-string length
        xor eax, eax
    .strlen_lp:
        cmp byte [r13 + rax], 0
        je .strlen_done
        inc rax
        jmp .strlen_lp
    .strlen_done:
        mov rdx, rax
        mov rdi, r14
        mov rsi, r13
        call json.writer_string
        test rax, rax
        jz .fail

        mov rdi, r14
        lea rsi, [rel mcp_s_close2]
        mov edx, 2
        call json.writer_raw
        test rax, rax
        jz .fail
        mov eax, 1
        jmp .done
    .fail:
        xor eax, eax
    .done:
    end
    ret

end
end
