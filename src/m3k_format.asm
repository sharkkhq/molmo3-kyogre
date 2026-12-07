// src/m3k_format.asm — Layer 0: Shared Binary Struct Layouts for .m3k Weights & .m3t Tokenizer
// 0 bytes emitted on import. Must match tools/m3k_format.h byte-for-byte.

M3K_MAGIC   = 0x314B334D            // "M3K1"
M3K_VERSION = 1

M3T_MAGIC   = 0x3154334D            // "M3T1"
M3T_VERSION = 1

// Tensor data formats
M3K_FMT_F32    = 0
M3K_FMT_F16W32 = 1                  // [N/32][K/2][32] packed f16x2 + optional f32[N] bias @ aux_rel_off32
M3K_FMT_Q4W32  = 2                  // [N/32][K/32][4][32] u4x8 + [N/32][K/32][32] pack_f16(s,m) @ aux_rel_off32
M3K_FMT_Q8W32  = 3                  // [N/32][K/32][8][32] u8x4 + [N/32][K/32][32] f32 scale @ aux_rel_off32
M3K_FMT_Q8ROW  = 4                  // Host RAM wte: [V, D] i8 + [V] f32 scale @ aux_rel_off32

// Weight BO indices
M3K_BO_VISION = 0                   // VRAM: ViT + Connector + Grounding
M3K_BO_LLM_A  = 1                   // VRAM: LLM layers [0 .. llm_split_layer)
M3K_BO_LLM_B  = 2                   // VRAM: LLM layers [llm_split_layer .. llm_layers)
M3K_BO_LMHEAD = 3                   // VRAM: lm_head + ln_f
M3K_BO_WTE    = 4                   // Host RAM: wte (embedding + new_embedding)

// Deterministic Tensor ID allocation (max 1024 IDs -> direct O(1) table lookup!)
// Global / Vision / Connector fixed IDs: 0..63
TID_VIT_PATCH_EMB   = 0             // F16W32 [vit_hidden, vit_patch_dim_pad] + bias
TID_VIT_POS_EMB     = 1             // F32    [vit_grid*vit_grid, vit_hidden]
TID_SUBPATCH_POS    = 2             // F16W32 [2*vit_hidden, 1536] + bias
TID_CONN_POS_BIAS   = 3             // F32    [conn_num_pool_pos, 2*vit_hidden]
TID_CONN_WQ         = 4             // F16W32 [conn_heads*conn_head_dim, 2*vit_hidden] + bias
TID_CONN_WK         = 5             // F16W32 [conn_heads*conn_head_dim, 2*vit_hidden] + bias
TID_CONN_WV         = 6             // F16W32 [conn_heads*conn_head_dim, 2*vit_hidden] + bias
TID_CONN_W1         = 7             // F16W32 [conn_inter, conn_heads*conn_head_dim]
TID_CONN_W2         = 8             // F16W32 [llm_hidden, conn_inter]
TID_CONN_W3         = 9             // F16W32 [conn_inter, conn_heads*conn_head_dim]
TID_LLM_LNF         = 10            // F32    [llm_hidden]
TID_LM_HEAD         = 11            // Q8W32  [vocab_size, llm_hidden]
TID_WTE             = 12            // Q8ROW  [vocab_size, llm_hidden]
// Phase 2 Grounding fixed IDs: 16..31
TID_GRD_XNORM       = 16            // F32    [llm_hidden]
TID_GRD_PATCH_K     = 17            // F16W32 [512, llm_hidden] + bias
TID_GRD_PATCH_Q     = 18            // F16W32 [512, llm_hidden] + bias
TID_GRD_SUB_HID     = 19            // F16W32 [512, 2*vit_hidden] + bias
TID_GRD_SUB_Q       = 20            // F16W32 [512, llm_hidden] + bias
TID_GRD_LOC_Q       = 21            // F16W32 [64, llm_hidden] + bias (padded 16->64)
TID_GRD_BLD_SUB     = 22            // F16W32 [llm_hidden, 512] + bias
TID_GRD_BLD_LOC     = 23            // F32    [16, llm_hidden]
TID_GRD_SLK_IN1     = 24            // F16W32 [2048, 512]  (2*sub*2 = [x, gate])
TID_GRD_SLK_IN2     = 25            // F16W32 [2048, llm_hidden]
TID_GRD_SLK_OUT     = 26            // F16W32 [1024, 1024] + bias (first 512 = subpatch_k)
TID_GRD_CONV_PROJ   = 27            // F16W32 [512, 2*vit_hidden] + bias (1x1 conv)
TID_GRD_CONV_W      = 28            // F16W32 [512, 4608] + bias (3x3 conv transposed to [out, kh*kw*in])

// Per-ViT-layer IDs: 64 + layer * 8 + slot (25 layers -> 64..263)
TID_VIT_BASE        = 64
TID_VIT_STRIDE      = 8
VIT_SLOT_ATTN_LN    = 0             // F32    [2 * vit_hidden] (weight || bias)
VIT_SLOT_WQ         = 1             // F16W32 [vit_hidden, vit_hidden] + bias
VIT_SLOT_WK         = 2             // F16W32 [vit_hidden, vit_hidden] + bias
VIT_SLOT_WV         = 3             // F16W32 [vit_hidden, vit_hidden] + bias
VIT_SLOT_WO         = 4             // F16W32 [vit_hidden, vit_hidden] + bias
VIT_SLOT_FFN_LN     = 5             // F32    [2 * vit_hidden] (weight || bias)
VIT_SLOT_W1         = 6             // F16W32 [vit_inter_pad, vit_hidden] + bias
VIT_SLOT_W2         = 7             // F16W32 [vit_hidden, vit_inter_pad] + bias

// Per-LLM-layer IDs: 320 + layer * 8 + slot (36 layers -> 320..607)
TID_LLM_BASE        = 320
TID_LLM_STRIDE      = 8
LLM_SLOT_ATTN_NORM  = 0             // F32    [llm_hidden]
LLM_SLOT_ATT_PROJ   = 1             // Q4W32  [(nq+2*nkv)*hd, llm_hidden]
LLM_SLOT_QK_NORM    = 2             // F32    [2 * head_dim] (q_norm || k_norm)
LLM_SLOT_ATTN_OUT   = 3             // Q4W32  [llm_hidden, nq*hd]
LLM_SLOT_FF_NORM    = 4             // F32    [llm_hidden]
LLM_SLOT_FF_PROJ    = 5             // Q4W32  [2*llm_inter, llm_hidden]
LLM_SLOT_FF_OUT     = 6             // Q4W32  [llm_hidden, llm_inter]

TID_MAX             = 1024

// Fixed 4096-byte .m3k header
struct M3kHeader, layout=c
    magic:              u32         // +0
    version:            u32         // +4
    vit_layers:         u32         // +8
    vit_hidden:         u32         // +12
    vit_heads:          u32         // +16
    vit_head_dim:       u32         // +20
    vit_inter:          u32         // +24
    vit_inter_pad:      u32         // +28
    vit_patch_size:     u32         // +32
    vit_grid:           u32         // +36
    vit_patch_dim_pad:  u32         // +40
    vit_feat_layer0:    u32         // +44
    vit_feat_layer1:    u32         // +48
    conn_heads:         u32         // +52
    conn_head_dim:      u32         // +56
    conn_inter:         u32         // +60
    conn_num_pool_pos:  u32         // +64
    llm_layers:         u32         // +68
    llm_hidden:         u32         // +72
    llm_inter:          u32         // +76
    llm_nq:             u32         // +80
    llm_nkv:            u32         // +84
    llm_head_dim:       u32         // +88
    vocab_size:         u32         // +92
    max_pos:            u32         // +96
    rope_theta_bits:    u32         // +100 (f32)
    rms_eps_bits:       u32         // +104 (f32)
    ln_eps_bits:        u32         // +108 (f32)
    ptr_rope_bits:      u32         // +112 (f32)
    eos_id:             u32         // +116
    pad_id:             u32         // +120
    img_patch_id:       u32         // +124
    img_low_id:         u32         // +128
    img_col_id:         u32         // +132
    img_start_id:       u32         // +136
    low_start_id:       u32         // +140
    img_end_id:         u32         // +144
    frame_start_id:     u32         // +148
    frame_end_id:       u32         // +152
    pt_patch_id:        u32         // +156
    pt_sub_id:          u32         // +160
    pt_loc_id:          u32         // +164
    seg_mask_id:        u32         // +168
    center_patch_id:    u32         // +172
    corr_patch_id:      u32         // +176
    llm_split_layer:    u32         // +180
    num_tensors:        u32         // +184
    has_grounding:      u32         // +188
    tensor_table_off:   u64         // +192
    bo_file_off:        u64[5]      // +200..239
    bo_byte_len:        u64[5]      // +240..279
    _reserved:          u8[3816]    // +280..4095
end
assert M3kHeader.SIZE == 4096
assert M3kHeader.tensor_table_off == 192
assert M3kHeader.bo_file_off == 200
assert M3kHeader.bo_byte_len == 240

// 48-byte tensor table entry
struct M3kTensorEntry, layout=c
    tensor_id:     u32              // +0
    bo_idx:        u32              // +4
    off64:         u64              // +8
    aux_rel_off32: u32              // +16
    fmt:           u32              // +20
    rows:          u32              // +24
    cols:          u32              // +28
    byte_len:      u64              // +32
    _pad:          u64              // +40
end
assert M3kTensorEntry.SIZE == 48

// 64-byte .m3t binary tokenizer header
struct M3tHeader, layout=c
    magic:               u32        // +0
    version:             u32        // +4
    vocab_size:          u32        // +8
    num_special:         u32        // +12
    merge_mask:          u32        // +16
    byte_token_ids_off:  u32        // +20
    vocab_entries_off:   u32        // +24
    vocab_blob_off:      u32        // +28
    special_entries_off: u32        // +32
    merge_table_off:     u32        // +36
    total_bytes:         u64        // +40
    _pad:                u8[16]     // +48..63
end
assert M3tHeader.SIZE == 64

struct M3tTokenEntry, layout=c
    byte_off: u32                   // +0
    byte_len: u16                   // +4
    flags:    u16                   // +6  (bit0 = special)
end
assert M3tTokenEntry.SIZE == 8

struct M3tSpecialEntry, layout=c
    byte_off: u32                   // +0
    byte_len: u16                   // +4
    _pad:     u16                   // +6
    token_id: u32                   // +8
end
assert M3tSpecialEntry.SIZE == 12

struct M3tMergeSlot, layout=c
    pair_key:  u64                  // +0  ((left_id << 32) | right_id)
    rank:      u32                  // +8  (0xFFFFFFFF = empty)
    merged_id: u32                  // +12
end
assert M3tMergeSlot.SIZE == 16
