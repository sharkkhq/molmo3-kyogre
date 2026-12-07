// tests/tok_test_rt.asm — ELF64 Object Bridge to Test Bare-Metal src/tokenizer.asm
bits 64

import "molmo3/tokenizer.asm" as tok

export k_tok_init, function
export k_tok_decode, function
export k_tok_encode, function

region text, alloc, exec, align=16
k_tok_init:   jmp tok.tok_init
k_tok_decode: jmp tok.tok_decode
k_tok_encode: jmp tok.tok_encode

emit tok.text
end
