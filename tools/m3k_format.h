// tools/m3k_format.h — Exact C mirror of src/m3k_format.asm (compile-time asserted)
#ifndef M3K_FORMAT_H
#define M3K_FORMAT_H

#include <stdint.h>

#define M3K_MAGIC   0x314B334Du
#define M3K_VERSION 1u

#define M3T_MAGIC   0x3154334Du
#define M3T_VERSION 1u

enum {
    M3K_FMT_F32    = 0,
    M3K_FMT_F16W32 = 1,
    M3K_FMT_Q4W32  = 2,
    M3K_FMT_Q8W32  = 3,
    M3K_FMT_Q8ROW  = 4,
};

enum {
    M3K_BO_VISION = 0,
    M3K_BO_LLM_A  = 1,
    M3K_BO_LLM_B  = 2,
    M3K_BO_LMHEAD = 3,
    M3K_BO_WTE    = 4,
};

enum {
    TID_VIT_PATCH_EMB = 0,
    TID_VIT_POS_EMB   = 1,
    TID_SUBPATCH_POS  = 2,
    TID_CONN_POS_BIAS = 3,
    TID_CONN_WQ       = 4,
    TID_CONN_WK       = 5,
    TID_CONN_WV       = 6,
    TID_CONN_W1       = 7,
    TID_CONN_W2       = 8,
    TID_CONN_W3       = 9,
    TID_LLM_LNF       = 10,
    TID_LM_HEAD       = 11,
    TID_WTE           = 12,

    TID_GRD_XNORM     = 16,
    TID_GRD_PATCH_K   = 17,
    TID_GRD_PATCH_Q   = 18,
    TID_GRD_SUB_HID   = 19,
    TID_GRD_SUB_Q     = 20,
    TID_GRD_LOC_Q     = 21,
    TID_GRD_BLD_SUB   = 22,
    TID_GRD_BLD_LOC   = 23,
    TID_GRD_SLK_IN1   = 24,
    TID_GRD_SLK_IN2   = 25,
    TID_GRD_SLK_OUT   = 26,
    TID_GRD_CONV_PROJ = 27,
    TID_GRD_CONV_W    = 28,

    TID_VIT_BASE      = 64,
    TID_VIT_STRIDE    = 8,
    VIT_SLOT_ATTN_LN  = 0,
    VIT_SLOT_WQ       = 1,
    VIT_SLOT_WK       = 2,
    VIT_SLOT_WV       = 3,
    VIT_SLOT_WO       = 4,
    VIT_SLOT_FFN_LN   = 5,
    VIT_SLOT_W1       = 6,
    VIT_SLOT_W2       = 7,

    TID_LLM_BASE      = 320,
    TID_LLM_STRIDE    = 8,
    LLM_SLOT_ATTN_NORM = 0,
    LLM_SLOT_ATT_PROJ  = 1,
    LLM_SLOT_QK_NORM   = 2,
    LLM_SLOT_ATTN_OUT  = 3,
    LLM_SLOT_FF_NORM   = 4,
    LLM_SLOT_FF_PROJ   = 5,
    LLM_SLOT_FF_OUT    = 6,

    TID_MAX           = 1024,
};

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t vit_layers;
    uint32_t vit_hidden;
    uint32_t vit_heads;
    uint32_t vit_head_dim;
    uint32_t vit_inter;
    uint32_t vit_inter_pad;
    uint32_t vit_patch_size;
    uint32_t vit_grid;
    uint32_t vit_patch_dim_pad;
    uint32_t vit_feat_layer0;
    uint32_t vit_feat_layer1;
    uint32_t conn_heads;
    uint32_t conn_head_dim;
    uint32_t conn_inter;
    uint32_t conn_num_pool_pos;
    uint32_t llm_layers;
    uint32_t llm_hidden;
    uint32_t llm_inter;
    uint32_t llm_nq;
    uint32_t llm_nkv;
    uint32_t llm_head_dim;
    uint32_t vocab_size;
    uint32_t max_pos;
    uint32_t rope_theta_bits;
    uint32_t rms_eps_bits;
    uint32_t ln_eps_bits;
    uint32_t ptr_rope_bits;
    uint32_t eos_id;
    uint32_t pad_id;
    uint32_t img_patch_id;
    uint32_t img_low_id;
    uint32_t img_col_id;
    uint32_t img_start_id;
    uint32_t low_start_id;
    uint32_t img_end_id;
    uint32_t frame_start_id;
    uint32_t frame_end_id;
    uint32_t pt_patch_id;
    uint32_t pt_sub_id;
    uint32_t pt_loc_id;
    uint32_t seg_mask_id;
    uint32_t center_patch_id;
    uint32_t corr_patch_id;
    uint32_t llm_split_layer;
    uint32_t num_tensors;
    uint32_t has_grounding;
    uint64_t tensor_table_off;
    uint64_t bo_file_off[5];
    uint64_t bo_byte_len[5];
    uint8_t  _reserved[3816];
} M3kHeader;

typedef struct {
    uint32_t tensor_id;
    uint32_t bo_idx;
    uint64_t off64;
    uint32_t aux_rel_off32;
    uint32_t fmt;
    uint32_t rows;
    uint32_t cols;
    uint64_t byte_len;
    uint64_t _pad;
} M3kTensorEntry;

_Static_assert(sizeof(M3kHeader) == 4096, "M3kHeader size mismatch");
_Static_assert(sizeof(M3kTensorEntry) == 48, "M3kTensorEntry size mismatch");

#endif
