// src/tokenizer.asm — Bare-Metal Zero-Libc Qwen2 / Molmo3 BPE Tokenizer (x86-64)
// Loads .m3t directly via mmap (<0.1 ms, zero heap allocation).
// Implements special-token greedy matching, Qwen2 pre-tokenization, hash-table BPE merges,
// and O(1) token-ID -> raw UTF-8 byte decoding.
// All routines contract-verified by `kyogre check --target sysv_x64 --contracts`.

import "molmo3/m3k_format.asm" as m3k

if_arch x86
    bits 64
end

// Caller-owned tokenizer handle (80 bytes, populated from mmap'd .m3t base)
struct Tokenizer, layout=c
    base:            u64        // +0   mmap'd .m3t base pointer
    total_bytes:     u64        // +8   file size
    byte_token_ids:  u64        // +16  const u32[256]
    vocab_entries:   u64        // +24  const M3tTokenEntry[vocab_size]
    vocab_blob:      u64        // +32  const u8*
    special_entries: u64        // +40  const M3tSpecialEntry[num_special]
    merge_table:     u64        // +48  const M3tMergeSlot[merge_mask + 1]
    vocab_size:      u32        // +56
    num_special:     u32        // +60
    merge_mask:      u32        // +64
    _pad:            u32        // +68
end
assert Tokenizer.SIZE == 72

if_arch x86_64

// ============================================================================
// Machine-Checkable Contracts
// ============================================================================

// tok_init(rdi=Tokenizer*, rsi=const void* m3t_buf, rdx=m3t_len) -> rax=1 ok / 0 fail
contract tok_init
    inputs    rdi, rsi, rdx
    outputs   rax
    clobbers  rax, rcx, r8, r9, flags
    stack_max 0
    stack_net 0
end

// tok_decode(rdi=const Tokenizer*, esi=token_id) -> (rax=const u8* ptr, rdx=u64 len)
contract tok_decode
    inputs    rdi, rsi
    outputs   rax, rdx
    clobbers  rax, rdx, rcx, flags
    stack_max 0
    stack_net 0
end

// tok_lookup_merge(rdi=const Tokenizer*, esi=left_id, edx=right_id) -> (rax=rank or 0xFFFFFFFF, rdx=merged_id)
contract tok_lookup_merge
    inputs    rdi, rsi, rdx
    outputs   rax, rdx
    clobbers  rax, rdx, rcx, r8, r9, r10, r11, flags
    stack_max 0
    stack_net 0
end

// tok_bpe_chunk(rdi=const Tokenizer*, rsi=const u8* chunk, rdx=chunk_len, rcx=u32* out, r8=out_cap, r9=u32* scratch) -> rax=n_tokens or -1
// Note: scratch must hold at least chunk_len u32s.
contract tok_bpe_chunk
    inputs    rdi, rsi, rdx, rcx, r8, r9
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 112
    stack_net 0
end

// tok_encode(rdi=const Tokenizer*, rsi=const u8* text, rdx=text_len, rcx=u32* out, r8=out_cap, r9=u32* scratch_4k) -> rax=n_tokens or -1
contract tok_encode
    inputs    rdi, rsi, rdx, rcx, r8, r9
    outputs   rax
    clobbers  rax, rcx, rdx, rsi, rdi, r8..r11, flags
    stack_max 224
    stack_net 0
end

// Internal helpers
contract _tok_match_special
    inputs    rdi, rsi, rdx
    outputs   rax, rdx
    clobbers  rax, rdx, rcx, r8..r11, flags
    stack_max 16
    stack_net 0
end

contract _tok_next_chunk
    inputs    rdi, rsi
    outputs   rax
    clobbers  rax, rcx, rdx, r8..r11, flags
    stack_max 16
    stack_net 0
end

// ============================================================================
// Implementation
// ============================================================================

region text, align=16

tok_init:
    test rdi, rdi
    jz .fail
    test rsi, rsi
    jz .fail
    cmp rdx, m3k.M3tHeader.SIZE
    jb .fail
    cmp dword [rsi + m3k.M3tHeader.magic], m3k.M3T_MAGIC
    jne .fail
    cmp dword [rsi + m3k.M3tHeader.version], m3k.M3T_VERSION
    jne .fail
    mov r8, [rsi + m3k.M3tHeader.total_bytes]
    cmp rdx, r8
    jb .fail

    mov [rdi + Tokenizer.base], rsi
    mov [rdi + Tokenizer.total_bytes], r8
    mov eax, [rsi + m3k.M3tHeader.vocab_size]
    mov [rdi + Tokenizer.vocab_size], eax
    mov eax, [rsi + m3k.M3tHeader.num_special]
    mov [rdi + Tokenizer.num_special], eax
    mov eax, [rsi + m3k.M3tHeader.merge_mask]
    mov [rdi + Tokenizer.merge_mask], eax

    mov eax, [rsi + m3k.M3tHeader.byte_token_ids_off]
    lea r9, [rsi + rax]
    mov [rdi + Tokenizer.byte_token_ids], r9

    mov eax, [rsi + m3k.M3tHeader.vocab_entries_off]
    lea r9, [rsi + rax]
    mov [rdi + Tokenizer.vocab_entries], r9

    mov eax, [rsi + m3k.M3tHeader.vocab_blob_off]
    lea r9, [rsi + rax]
    mov [rdi + Tokenizer.vocab_blob], r9

    mov eax, [rsi + m3k.M3tHeader.special_entries_off]
    lea r9, [rsi + rax]
    mov [rdi + Tokenizer.special_entries], r9

    mov eax, [rsi + m3k.M3tHeader.merge_table_off]
    lea r9, [rsi + rax]
    mov [rdi + Tokenizer.merge_table], r9

    mov eax, 1
    ret
.fail:
    xor eax, eax
    ret

// O(1) decode token_id -> (rax=ptr, rdx=len)
tok_decode:
    mov ecx, [rdi + Tokenizer.vocab_size]
    cmp esi, ecx
    jae .bad
    mov rcx, [rdi + Tokenizer.vocab_entries]
    mov eax, [rcx + rsi * 8 + m3k.M3tTokenEntry.byte_off]
    movzx edx, word [rcx + rsi * 8 + m3k.M3tTokenEntry.byte_len]
    add rax, [rdi + Tokenizer.vocab_blob]
    ret
.bad:
    xor eax, eax
    xor edx, edx
    ret

// Open-addressed hash table lookup using exact Murmur/SplitMix64 finalizer (matches export_tokenizer.py)
tok_lookup_merge:
    // pair_key in r8 = (left << 32) | right
    mov r8d, esi
    shl r8, 32
    mov eax, edx
    or r8, rax

    // fnv_mix64(r8)
    mov rax, r8
    mov rcx, rax
    shr rcx, 33
    xor rax, rcx
    mov r9, 0xFF51AFD7ED558CCD
    imul rax, r9
    mov rcx, rax
    shr rcx, 33
    xor rax, rcx
    mov r9, 0xC4CEB9FE1A85EC53
    imul rax, r9
    mov rcx, rax
    shr rcx, 33
    xor rax, rcx

    mov r9d, [rdi + Tokenizer.merge_mask]
    and rax, r9                     // slot index
    mov r10, [rdi + Tokenizer.merge_table]

.probe:
    mov rcx, rax
    shl rcx, 4                      // * 16 bytes/slot
    mov r11d, [r10 + rcx + m3k.M3tMergeSlot.rank]
    cmp r11d, 0xFFFFFFFF
    je .miss
    cmp [r10 + rcx + m3k.M3tMergeSlot.pair_key], r8
    je .hit
    inc rax
    and rax, r9
    jmp .probe
.hit:
    mov eax, r11d
    mov edx, [r10 + rcx + m3k.M3tMergeSlot.merged_id]
    ret
.miss:
    mov eax, 0xFFFFFFFF
    xor edx, edx
    ret

// BPE merge loop on one pre-tokenized byte chunk
tok_bpe_chunk:
    frame save rbx, r12, r13, r14, r15, locals(tok: u64, out_p: u64, out_cap: u64, best_rank: u32, best_id: u32, best_pos: u32, _p: u32), align 16
        test rdx, rdx
        jz .ret_zero
        mov [rsp + frame.tok], rdi
        mov [rsp + frame.out_p], rcx
        mov [rsp + frame.out_cap], r8
        mov r12, r9                 // scratch u32[]
        mov r13, rdx                // cur_len

        // 1. Initialize work[0..len-1] from byte_token_ids[chunk[i]]
        mov r10, [rdi + Tokenizer.byte_token_ids]
        xor rcx, rcx
    .init_lp:
        cmp rcx, r13
        jae .bpe_loop
        movzx eax, byte [rsi + rcx]
        mov eax, [r10 + rax * 4]
        mov [r12 + rcx * 4], eax
        inc rcx
        jmp .init_lp

    .bpe_loop:
        cmp r13, 2
        jb .emit_out
        mov dword [rsp + frame.best_rank], 0xFFFFFFFF
        mov dword [rsp + frame.best_id], 0
        mov dword [rsp + frame.best_pos], 0

        // Scan adjacent pairs i = 0 .. cur_len - 2
        xor rbx, rbx
        lea r14, [r13 - 1]
    .scan_lp:
        cmp rbx, r14
        jae .scan_done
        mov rdi, [rsp + frame.tok]
        mov esi, [r12 + rbx * 4]
        mov edx, [r12 + rbx * 4 + 4]
        call tok_lookup_merge
        cmp eax, [rsp + frame.best_rank]
        jae .scan_next
        mov [rsp + frame.best_rank], eax
        mov [rsp + frame.best_id], edx
        mov [rsp + frame.best_pos], ebx
    .scan_next:
        inc rbx
        jmp .scan_lp

    .scan_done:
        cmp dword [rsp + frame.best_rank], 0xFFFFFFFF
        je .emit_out

        // Merge ALL non-overlapping occurrences of (left, right) matching best pair (exact HF BPE semantics!)
        mov eax, [rsp + frame.best_pos]
        mov r14d, [r12 + rax * 4]       // left_id
        mov r15d, [r12 + rax * 4 + 4]   // right_id
        mov ebx, [rsp + frame.best_id]  // merged_id
        xor rcx, rcx                    // read idx
        xor r8, r8                      // write idx
    .merge_lp:
        cmp rcx, r13
        jae .merge_done
        lea r9, [rcx + 1]
        cmp r9, r13
        jae .copy_one
        cmp [r12 + rcx * 4], r14d
        jne .copy_one
        cmp [r12 + rcx * 4 + 4], r15d
        jne .copy_one
        mov [r12 + r8 * 4], ebx
        inc r8
        add rcx, 2
        jmp .merge_lp
    .copy_one:
        mov eax, [r12 + rcx * 4]
        mov [r12 + r8 * 4], eax
        inc r8
        inc rcx
        jmp .merge_lp
    .merge_done:
        mov r13, r8
        jmp .bpe_loop

    .emit_out:
        cmp r13, [rsp + frame.out_cap]
        ja .fail_cap
        mov rdi, [rsp + frame.out_p]
        xor rcx, rcx
    .cp_out:
        cmp rcx, r13
        jae .ok
        mov eax, [r12 + rcx * 4]
        mov [rdi + rcx * 4], eax
        inc rcx
        jmp .cp_out
    .ok:
        mov rax, r13
        jmp .done
    .ret_zero:
        xor eax, eax
        jmp .done
    .fail_cap:
        mov rax, -1
    .done:
    end
    ret

// _tok_match_special(rdi=tok, rsi=ptr, rdx=rem_len) -> (rax=matched_len or 0, rdx=token_id)
// Fast-rejects if first byte is not '<' or '|' (all 421 Molmo3 special tokens start with '<' or '|').
_tok_match_special:
    frame save rbx, align 16
        test rdx, rdx
        jz .no
        movzx eax, byte [rsi]
        cmp al, '<'
        je .check
        cmp al, '|'
        jne .no
    .check:
        mov r8, [rdi + Tokenizer.special_entries]
        mov r9, [rdi + Tokenizer.vocab_blob]
        mov r10d, [rdi + Tokenizer.num_special]
        xor r11, r11
    .sp_lp:
        cmp r11d, r10d
        jae .no
        // SpecialEntry is 12 bytes: r11 * 12
        lea rcx, [r11 + r11 * 2]
        shl rcx, 2
        movzx ebx, word [r8 + rcx + m3k.M3tSpecialEntry.byte_len]
        cmp rbx, rdx
        ja .sp_next
        mov eax, [r8 + rcx + m3k.M3tSpecialEntry.byte_off]
        add rax, r9
        // Compare rbx bytes: [rsi..rsi+rbx) vs [rax..rax+rbx)
        push rcx
        xor rcx, rcx
    .cmp_lp:
        cmp rcx, rbx
        jae .cmp_hit
        mov r10b, [rsi + rcx]
        cmp r10b, [rax + rcx]
        jne .cmp_miss
        inc rcx
        jmp .cmp_lp
    .cmp_miss:
        pop rcx
        mov r10d, [rdi + Tokenizer.num_special]
    .sp_next:
        inc r11
        jmp .sp_lp
    .cmp_hit:
        pop rcx
        mov edx, [r8 + rcx + m3k.M3tSpecialEntry.token_id]
        mov rax, rbx
        jmp .done
    .no:
        xor eax, eax
        xor edx, edx
    .done:
    end
    ret

// _tok_next_chunk(rdi=const u8* s, rsi=rem_len) -> rax=chunk_len (>= 1 when rem_len >= 1)
// Implements Qwen2 regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
// | [^\r\n\p{L}\p{N}]?\p{L}+
// | \p{N}
// |  ?[^\s\p{L}\p{N}]+[\r\n]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
// Byte classification helper convention:
//   letter: A-Z, a-z, or UTF-8 lead/cont byte >= 0x80 (simplified BMP letter/emoji handling)
//   digit:  0-9
//   space:  0x20, \t(9), \n(10), \v(11), \f(12), \r(13)
_tok_next_chunk:
    frame save rbx, align 16
        test rsi, rsi
        jz .ret0

        movzx eax, byte [rdi]

        // Branch 1: Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        cmp al, 0x27                // '\''
        jne .try_b2
        cmp rsi, 2
        jb .try_b2
        movzx ecx, byte [rdi + 1]
        or cl, 0x20                 // ascii tolower
        cmp cl, 's'
        je .ret2
        cmp cl, 't'
        je .ret2
        cmp cl, 'm'
        je .ret2
        cmp cl, 'd'
        je .ret2
        cmp rsi, 3
        jb .try_b2
        movzx edx, byte [rdi + 2]
        or dl, 0x20
        cmp cl, 'r'
        jne .chk_ve
        cmp dl, 'e'
        je .ret3
    .chk_ve:
        cmp cl, 'v'
        jne .chk_ll
        cmp dl, 'e'
        je .ret3
    .chk_ll:
        cmp cl, 'l'
        jne .try_b2
        cmp dl, 'l'
        je .ret3

    .try_b2:
        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        // Case 2a: starts with letter -> consume all letters
        movzx eax, byte [rdi]
        // Check if al is letter (A-Z, a-z, or >= 0xC0)
        mov ecx, eax
        or cl, 0x20
        sub cl, 'a'
        cmp cl, 26
        jb .b2_from0
        cmp al, 0xC0
        jae .b2_from0
        // Case 2b: starts with non-[\r\n\p{L}\p{N}] AND next byte is letter
        cmp al, 10
        je .try_b3
        cmp al, 13
        je .try_b3
        mov ecx, eax
        sub cl, '0'
        cmp cl, 10
        jb .try_b3                  // digit -> branch 3
        cmp rsi, 2
        jb .try_b3
        movzx edx, byte [rdi + 1]
        mov ecx, edx
        or cl, 0x20
        sub cl, 'a'
        cmp cl, 26
        jb .b2_from1
        cmp dl, 0xC0
        jb .try_b3
    .b2_from1:
        mov r8d, 2
        jmp .b2_loop
    .b2_from0:
        mov r8d, 1
    .b2_loop:
        cmp r8, rsi
        jae .ret_r8
        movzx eax, byte [rdi + r8]
        mov ecx, eax
        or cl, 0x20
        sub cl, 'a'
        cmp cl, 26
        jb .b2_inc
        cmp al, 0x80                // UTF-8 continuation or multi-byte letter
        jae .b2_inc
        jmp .ret_r8
    .b2_inc:
        inc r8
        jmp .b2_loop

    .try_b3:
        // Branch 3: single digit \p{N}
        movzx eax, byte [rdi]
        sub al, '0'
        cmp al, 10
        jb .ret1

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        xor r8, r8
        movzx eax, byte [rdi]
        cmp al, ' '
        jne .b4_chk_first
        cmp rsi, 2
        jb .try_b5
        mov r8d, 1
        movzx eax, byte [rdi + 1]
    .b4_chk_first:
        // Must be NOT space, NOT letter, NOT digit
        cmp al, ' '
        je .try_b5
        cmp al, 9
        jb .b4_ok
        cmp al, 13
        jbe .try_b5
    .b4_ok:
        mov ecx, eax
        or cl, 0x20
        sub cl, 'a'
        cmp cl, 26
        jb .try_b5
        cmp al, 0xC0
        jae .try_b5
        mov ecx, eax
        sub cl, '0'
        cmp cl, 10
        jb .try_b5
        inc r8
    .b4_loop:
        cmp r8, rsi
        jae .ret_r8
        movzx eax, byte [rdi + r8]
        cmp al, ' '
        je .b4_nl
        cmp al, 9
        jb .b4_chk_ln
        cmp al, 13
        jbe .b4_nl
    .b4_chk_ln:
        mov ecx, eax
        or cl, 0x20
        sub cl, 'a'
        cmp cl, 26
        jb .b4_nl
        cmp al, 0xC0
        jae .b4_nl
        mov ecx, eax
        sub cl, '0'
        cmp cl, 10
        jb .b4_nl
        inc r8
        jmp .b4_loop
    .b4_nl:
        // Consume trailing [\r\n]*
        cmp r8, rsi
        jae .ret_r8
        movzx eax, byte [rdi + r8]
        cmp al, 10
        je .b4_nl_inc
        cmp al, 13
        jne .ret_r8
    .b4_nl_inc:
        inc r8
        jmp .b4_nl

    .try_b5:
        // Branches 5, 6, 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
        // Scan maximal run of whitespace [0..r8), tracking last newline pos + 1 in r9
        xor r8, r8
        xor r9, r9
    .ws_lp:
        cmp r8, rsi
        jae .ws_done
        movzx eax, byte [rdi + r8]
        cmp al, ' '
        je .ws_inc
        cmp al, 9
        jb .ws_done
        cmp al, 13
        ja .ws_done
        cmp al, 10
        je .ws_mark_nl
        cmp al, 13
        jne .ws_inc
    .ws_mark_nl:
        lea r9, [r8 + 1]
    .ws_inc:
        inc r8
        jmp .ws_lp
    .ws_done:
        test r8, r8
        jz .ret1
        // Branch 5: if any \r or \n seen, return up through last \r/\n (r9)
        test r9, r9
        jnz .ret_r9
        // Branch 6: \s+(?!\S) -> if run reached EOF, return all r8; if run >= 2 before non-ws, return r8 - 1!
        cmp r8, rsi
        jae .ret_r8
        cmp r8, 1
        jbe .ret_r8
        dec r8
        jmp .ret_r8

    .ret0:
        xor eax, eax
        jmp .done
    .ret1:
        mov eax, 1
        jmp .done
    .ret2:
        mov eax, 2
        jmp .done
    .ret3:
        mov eax, 3
        jmp .done
    .ret_r9:
        mov rax, r9
        jmp .done
    .ret_r8:
        mov rax, r8
    .done:
    end
    ret

// Full encoder: special-token greedy match -> Qwen2 pre-tokenizer -> BPE chunk merge
tok_encode:
    frame save rbx, r12, r13, r14, r15, locals(tok: u64, out_p: u64, out_cap: u64, scratch: u64, n_out: u64), align 16
        mov [rsp + frame.tok], rdi
        mov [rsp + frame.out_p], rcx
        mov [rsp + frame.out_cap], r8
        mov [rsp + frame.scratch], r9
        mov qword [rsp + frame.n_out], 0

        mov r12, rsi                // cur text ptr
        mov r13, rdx                // remaining bytes

    .main_lp:
        test r13, r13
        jz .ok

        // 1. Check for special token at current position
        mov rdi, [rsp + frame.tok]
        mov rsi, r12
        mov rdx, r13
        call _tok_match_special
        test rax, rax
        jz .do_chunk

        // Emit special token ID in edx
        mov r8, [rsp + frame.n_out]
        cmp r8, [rsp + frame.out_cap]
        jae .fail
        mov r9, [rsp + frame.out_p]
        mov [r9 + r8 * 4], edx
        inc r8
        mov [rsp + frame.n_out], r8
        add r12, rax
        sub r13, rax
        jmp .main_lp

    .do_chunk:
        // Find distance to next special token (or end) so pre-tokenizer never crosses a special token!
        xor r14, r14
    .span_lp:
        cmp r14, r13
        jae .span_done
        movzx eax, byte [r12 + r14]
        cmp al, '<'
        je .span_chk
        cmp al, '|'
        jne .span_inc
    .span_chk:
        test r14, r14
        jz .span_inc                // already checked pos 0 above
        mov rdi, [rsp + frame.tok]
        lea rsi, [r12 + r14]
        mov rdx, r13
        sub rdx, r14
        call _tok_match_special
        test rax, rax
        jnz .span_done
    .span_inc:
        inc r14
        jmp .span_lp
    .span_done:

        // Run Qwen2 pre-tokenizer + BPE over [r12 .. r12 + r14)
        xor r15, r15
    .chunk_lp:
        cmp r15, r14
        jae .span_advance
        lea rdi, [r12 + r15]
        mov rsi, r14
        sub rsi, r15
        call _tok_next_chunk
        mov rbx, rax                // chunk_len
        // Clamp chunk_len to 1024 to stay safely inside scratch_4k
        cmp rbx, 1024
        jbe .len_ok
        mov ebx, 1024
    .len_ok:
        mov rdi, [rsp + frame.tok]
        lea rsi, [r12 + r15]
        mov rdx, rbx
        mov r8, [rsp + frame.n_out]
        mov rcx, [rsp + frame.out_p]
        lea rcx, [rcx + r8 * 4]
        mov r9, [rsp + frame.out_cap]
        sub r9, r8
        mov r8, r9                  // remaining out cap
        mov r9, [rsp + frame.scratch]
        call tok_bpe_chunk
        test rax, rax
        js .fail
        add [rsp + frame.n_out], rax
        add r15, rbx
        jmp .chunk_lp

    .span_advance:
        add r12, r14
        sub r13, r14
        jmp .main_lp

    .ok:
        mov rax, [rsp + frame.n_out]
        jmp .done
    .fail:
        mov rax, -1
    .done:
    end
    ret

end
end
