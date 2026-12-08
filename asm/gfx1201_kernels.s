; Hand-assembled AMD RDNA 4 (gfx1201) Wave32 decode kernels for radeon-forge.
; Zero LDS memory, zero s_barrier instructions: full Wave32 register reduction
; via DPP quad_perm + ds_swizzle_b32 + v_readlane_b32.
;
; Multi-row Wave32 kernels reuse activations x[] in VGPRs across:
;   - 2 output rows per Wave32 for FP16 (`global_load_b128` + `v_fma_mix_f32`)
;   - 4 output rows per Wave32 for Q4_0 (`global_load_b32` nibbles + shared x[])

.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
.text

; ============================================================================
; Kernel 1: matvec_fp16_asm(float* out, const half* weights, const float* x, int cols)
;   2 output rows per Wave32 -> reuses x[0..7] across 2 rows!
;   Launch: local_size = 32, global_size = (rows / 2) * 32
;   Requirement: (rows % 2) == 0 && cols > 0 && (cols % 256) == 0
; ============================================================================
.globl matvec_fp16_asm
.p2align 8
.type matvec_fp16_asm,@function
matvec_fp16_asm:
    s_load_b128 s[4:7], s[0:1], 0x0           ; s[4:5]=out, s[6:7]=weights
    s_load_b96  s[8:10], s[0:1], 0x10         ; s[8:9]=x, s10=cols
    s_mov_b32   s2, ttmp9                     ; workgroup_id_x = pair_id (row0 = pair_id * 2)
    v_dual_mov_b32 v4, 0 :: v_dual_mov_b32 v5, 0
    v_dual_mov_b32 v6, 0 :: v_dual_mov_b32 v7, 0
    v_dual_mov_b32 v8, 0 :: v_dual_mov_b32 v9, 0
    v_dual_mov_b32 v10, 0 :: v_dual_mov_b32 v11, 0
    s_wait_kmcnt 0x0

    s_lshl_b32 s2, s2, 1                      ; s2 = row0 = pair_id * 2
    s_mov_b32 s3, 0
    s_mov_b32 s11, 0
    s_mul_u64 s[12:13], s[2:3], s[10:11]
    s_lshl_b64 s[12:13], s[12:13], 1          ; row0_bytes = row0 * cols * 2
    s_add_nc_u64 s[6:7], s[6:7], s[12:13]     ; s[6:7] = &weights[row0 * cols]

    s_lshl_b64 s[12:13], s[10:11], 1
    s_add_nc_u64 s[16:17], s[6:7], s[12:13]   ; s[16:17] = &weights[(row0 + 1) * cols]

    s_lshr_b32 s15, s10, 8                    ; iters = cols / 256
    v_lshlrev_b32_e32 v1, 4, v0               ; lane * 16 (8 halfs)
    v_lshlrev_b32_e32 v2, 5, v0               ; lane * 32 (8 floats)

    s_cmp_eq_u32 s15, 0
    s_cbranch_scc1 .Lfp16_reduce

.Lfp16_loop:
    s_clause 0x3
    global_load_b128 v[12:15], v1, s[6:7]
    global_load_b128 v[24:27], v1, s[16:17]
    global_load_b128 v[16:19], v2, s[8:9]
    global_load_b128 v[20:23], v2, s[8:9] offset:16

    s_add_nc_u64 s[6:7],   s[6:7],   512
    s_add_nc_u64 s[16:17], s[16:17], 512
    s_add_nc_u64 s[8:9],   s[8:9],   1024
    s_sub_co_u32 s15, s15, 1

    s_wait_loadcnt 0x1
    v_fma_mix_f32 v4,  v12, v16, v4  op_sel_hi:[1,0,0]
    v_fma_mix_f32 v5,  v12, v17, v5  op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32 v6,  v13, v18, v6  op_sel_hi:[1,0,0]
    v_fma_mix_f32 v7,  v13, v19, v7  op_sel:[1,0,0] op_sel_hi:[1,0,0]

    v_fma_mix_f32 v8,  v24, v16, v8  op_sel_hi:[1,0,0]
    v_fma_mix_f32 v9,  v24, v17, v9  op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32 v10, v25, v18, v10 op_sel_hi:[1,0,0]
    v_fma_mix_f32 v11, v25, v19, v11 op_sel:[1,0,0] op_sel_hi:[1,0,0]

    s_wait_loadcnt 0x0
    v_fma_mix_f32 v4,  v14, v20, v4  op_sel_hi:[1,0,0]
    v_fma_mix_f32 v5,  v14, v21, v5  op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32 v6,  v15, v22, v6  op_sel_hi:[1,0,0]
    v_fma_mix_f32 v7,  v15, v23, v7  op_sel:[1,0,0] op_sel_hi:[1,0,0]

    v_fma_mix_f32 v8,  v26, v20, v8  op_sel_hi:[1,0,0]
    v_fma_mix_f32 v9,  v26, v21, v9  op_sel:[1,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32 v10, v27, v22, v10 op_sel_hi:[1,0,0]
    v_fma_mix_f32 v11, v27, v23, v11 op_sel:[1,0,0] op_sel_hi:[1,0,0]

    s_cmp_gt_u32 s15, 0
    s_cbranch_scc1 .Lfp16_loop

.Lfp16_reduce:
    v_dual_add_f32 v4, v4, v6  :: v_dual_add_f32 v5, v5, v7
    v_dual_add_f32 v8, v8, v10 :: v_dual_add_f32 v9, v9, v11
    v_add_f32_e32 v4, v4, v5
    v_add_f32_e32 v8, v8, v9

    v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,4)
    ds_swizzle_b32 v9, v8 offset:swizzle(SWAP,4)
    s_wait_dscnt 0x0
    v_add_f32_e32 v4, v4, v5
    v_add_f32_e32 v8, v8, v9
    ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,8)
    ds_swizzle_b32 v9, v8 offset:swizzle(SWAP,8)
    s_wait_dscnt 0x0
    v_add_f32_e32 v4, v4, v5
    v_add_f32_e32 v8, v8, v9
    v_readlane_b32 s12, v4, 16
    v_readlane_b32 s13, v8, 16
    v_add_f32_e32 v4, s12, v4
    v_add_f32_e32 v5, s13, v8

    v_cmpx_eq_u32_e32 0, v0
    s_lshl_b64 s[2:3], s[2:3], 2
    s_add_nc_u64 s[4:5], s[4:5], s[2:3]
    v_mov_b32_e32 v1, 0
    global_store_b64 v1, v[4:5], s[4:5]
    s_endpgm
.Lfp16_end:
    .size matvec_fp16_asm, .Lfp16_end - matvec_fp16_asm

; ============================================================================
; Macro: accumulate one nibble position across 4 rows (v16..v19) against xreg
; ============================================================================
.macro Q4_STEP_4ROWS xreg, shift_after
    v_and_b32_e32 v24, 15, v16
    v_and_b32_e32 v25, 15, v17
    v_and_b32_e32 v26, 15, v18
    v_and_b32_e32 v27, 15, v19
    v_cvt_f32_u32_e32 v24, v24
    v_cvt_f32_u32_e32 v25, v25
    v_cvt_f32_u32_e32 v26, v26
    v_cvt_f32_u32_e32 v27, v27
    v_fma_f32 v28, v24, \xreg, v28
    v_fma_f32 v29, v25, \xreg, v29
    v_fma_f32 v30, v26, \xreg, v30
    v_fma_f32 v31, v27, \xreg, v31
    .if \shift_after
        v_lshrrev_b32_e32 v16, 4, v16
        v_lshrrev_b32_e32 v17, 4, v17
        v_lshrrev_b32_e32 v18, 4, v18
        v_lshrrev_b32_e32 v19, 4, v19
    .endif
.endm

; ============================================================================
; Kernel 2: matvec_q4_asm(float* out, const uint32* nibbles, const uint16* scales,
;                         const float* x, int cols)
;   4 output rows per Wave32 -> loads x[0..7] ONCE and reuses across 4 rows!
;   Launch: local_size = 32, global_size = (rows / 4) * 32
;   Requirement: (rows % 4) == 0 && cols > 0 && (cols % 256) == 0
; ============================================================================
.globl matvec_q4_asm
.p2align 8
.type matvec_q4_asm,@function
matvec_q4_asm:
    s_load_b128 s[4:7], s[0:1], 0x0           ; s[4:5]=out, s[6:7]=nibbles
    s_load_b128 s[8:11], s[0:1], 0x10         ; s[8:9]=scales, s[10:11]=x
    s_load_b32  s12, s[0:1], 0x20             ; s12=cols
    s_mov_b32   s2, ttmp9                     ; group_id = row0 / 4
    v_dual_mov_b32 v4, 0 :: v_dual_mov_b32 v5, 0
    v_dual_mov_b32 v6, 0 :: v_dual_mov_b32 v7, 0
    s_wait_kmcnt 0x0

    s_lshl_b32 s2, s2, 2                      ; s2 = row0 = group_id * 4
    s_mov_b32 s3, 0
    s_mov_b32 s13, 0
    s_mul_u64 s[14:15], s[2:3], s[12:13]      ; row0 * cols

    s_lshr_b64 s[20:21], s[12:13], 1          ; nib_row_stride = cols / 2
    s_lshr_b64 s[22:23], s[12:13], 4          ; sc_row_stride  = cols / 16

    s_lshr_b64 s[16:17], s[14:15], 1
    s_add_nc_u64 s[6:7], s[6:7], s[16:17]     ; nib row 0
    s_lshr_b64 s[16:17], s[14:15], 4
    s_add_nc_u64 s[8:9], s[8:9], s[16:17]     ; sc  row 0

    s_add_nc_u64 s[24:25], s[6:7],   s[20:21] ; nib row 1
    s_add_nc_u64 s[26:27], s[24:25], s[20:21] ; nib row 2
    s_add_nc_u64 s[28:29], s[26:27], s[20:21] ; nib row 3

    s_add_nc_u64 s[30:31], s[8:9],   s[22:23] ; sc  row 1
    s_add_nc_u64 s[32:33], s[30:31], s[22:23] ; sc  row 2
    s_add_nc_u64 s[34:35], s[32:33], s[22:23] ; sc  row 3

    s_lshr_b32 s18, s12, 8                    ; iters = cols / 256

    v_lshlrev_b32_e32 v1, 2, v0               ; lane * 4 (nibbles)
    v_lshrrev_b32_e32 v2, 2, v0
    v_lshlrev_b32_e32 v2, 1, v2               ; (lane >> 2) * 2 (scales)
    v_lshlrev_b32_e32 v3, 5, v0               ; lane * 32 (8 floats of x)

    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lq4_reduce

.Lq4_loop:
    s_clause 0x1
    global_load_b128 v[8:11],  v3, s[10:11]
    global_load_b128 v[12:15], v3, s[10:11] offset:16

    s_clause 0x3
    global_load_b32  v16, v1, s[6:7]
    global_load_b32  v17, v1, s[24:25]
    global_load_b32  v18, v1, s[26:27]
    global_load_b32  v19, v1, s[28:29]

    s_clause 0x3
    global_load_u16  v20, v2, s[8:9]
    global_load_u16  v21, v2, s[30:31]
    global_load_u16  v22, v2, s[32:33]
    global_load_u16  v23, v2, s[34:35]

    s_add_nc_u64 s[10:11], s[10:11], 1024
    s_add_nc_u64 s[6:7],   s[6:7],   128
    s_add_nc_u64 s[24:25], s[24:25], 128
    s_add_nc_u64 s[26:27], s[26:27], 128
    s_add_nc_u64 s[28:29], s[28:29], 128
    s_add_nc_u64 s[8:9],   s[8:9],   16
    s_add_nc_u64 s[30:31], s[30:31], 16
    s_add_nc_u64 s[32:33], s[32:33], 16
    s_add_nc_u64 s[34:35], s[34:35], 16
    s_sub_co_u32 s18, s18, 1

    ; Wait for x[0..7] while nibbles/scales finish
    s_wait_loadcnt 0x8
    v_dual_add_f32 v24, v8,  v9  :: v_dual_add_f32 v25, v10, v11
    v_dual_add_f32 v26, v12, v13 :: v_dual_add_f32 v27, v14, v15
    v_dual_add_f32 v24, v24, v25 :: v_dual_add_f32 v27, v26, v27
    v_add_f32_e32 v24, v24, v27
    v_mul_f32_e32 v24, -8.0, v24              ; -8.0 * sum(x) shared across all 4 rows!
    v_dual_mov_b32 v28, v24 :: v_dual_mov_b32 v29, v24
    v_dual_mov_b32 v30, v24 :: v_dual_mov_b32 v31, v24

    ; Wait for all nibbles & scales
    s_wait_loadcnt 0x0
    v_cvt_f32_f16_e32 v20, v20
    v_cvt_f32_f16_e32 v21, v21
    v_cvt_f32_f16_e32 v22, v22
    v_cvt_f32_f16_e32 v23, v23

    Q4_STEP_4ROWS v8,  1
    Q4_STEP_4ROWS v9,  1
    Q4_STEP_4ROWS v10, 1
    Q4_STEP_4ROWS v11, 1
    Q4_STEP_4ROWS v12, 1
    Q4_STEP_4ROWS v13, 1
    Q4_STEP_4ROWS v14, 1
    Q4_STEP_4ROWS v15, 0

    ; Scale & accumulate all 4 rows
    v_fma_f32 v4, v28, v20, v4
    v_fma_f32 v5, v29, v21, v5
    v_fma_f32 v6, v30, v22, v6
    v_fma_f32 v7, v31, v23, v7

    s_cmp_gt_u32 s18, 0
    s_cbranch_scc1 .Lq4_loop

.Lq4_reduce:
    ; Barrier-free Wave32 register reduction across all 4 rows
    v_add_f32_dpp v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v5, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v6, v6, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf

    v_add_f32_dpp v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v5, v5, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v6, v6, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf

    ds_swizzle_b32 v8,  v4 offset:swizzle(SWAP,4)
    ds_swizzle_b32 v9,  v5 offset:swizzle(SWAP,4)
    ds_swizzle_b32 v10, v6 offset:swizzle(SWAP,4)
    ds_swizzle_b32 v11, v7 offset:swizzle(SWAP,4)
    s_wait_dscnt 0x0
    v_dual_add_f32 v4, v4, v8  :: v_dual_add_f32 v5, v5, v9
    v_dual_add_f32 v6, v6, v10 :: v_dual_add_f32 v7, v7, v11

    ds_swizzle_b32 v8,  v4 offset:swizzle(SWAP,8)
    ds_swizzle_b32 v9,  v5 offset:swizzle(SWAP,8)
    ds_swizzle_b32 v10, v6 offset:swizzle(SWAP,8)
    ds_swizzle_b32 v11, v7 offset:swizzle(SWAP,8)
    s_wait_dscnt 0x0
    v_dual_add_f32 v4, v4, v8  :: v_dual_add_f32 v5, v5, v9
    v_dual_add_f32 v6, v6, v10 :: v_dual_add_f32 v7, v7, v11

    v_readlane_b32 s14, v4, 16
    v_readlane_b32 s15, v5, 16
    v_readlane_b32 s16, v6, 16
    v_readlane_b32 s17, v7, 16
    v_add_f32_e32 v4, s14, v4
    v_add_f32_e32 v5, s15, v5
    v_add_f32_e32 v6, s16, v6
    v_add_f32_e32 v7, s17, v7

    ; Lane 0 writes out[row0..row0+3] in ONE 128-bit store!
    v_cmpx_eq_u32_e32 0, v0
    s_lshl_b64 s[2:3], s[2:3], 2
    s_add_nc_u64 s[4:5], s[4:5], s[2:3]
    v_mov_b32_e32 v1, 0
    global_store_b128 v1, v[4:7], s[4:5]
    s_endpgm
.Lq4_end:
    .size matvec_q4_asm, .Lq4_end - matvec_q4_asm

; ============================================================================
; AMDHSA Kernel Descriptors (.rodata)
; ============================================================================
.rodata
.p2align 6
.amdhsa_kernel matvec_fp16_asm
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 288
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 28
    .amdhsa_next_free_sgpr 20
    .amdhsa_wavefront_size32 1
    .amdhsa_workgroup_processor_mode 1
.end_amdhsa_kernel

.p2align 6
.amdhsa_kernel matvec_q4_asm
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 296
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 32
    .amdhsa_next_free_sgpr 36
    .amdhsa_wavefront_size32 1
    .amdhsa_workgroup_processor_mode 1
.end_amdhsa_kernel

; ============================================================================
; AMDHSA Code Object v5 Metadata (OpenCL PAL,LC compatible)
; ============================================================================
.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .name:           out
        .offset:         0
        .size:           8
        .type_name:      'float*'
        .value_kind:     global_buffer
      - .address_space:  global
        .is_const:       true
        .name:           weights
        .offset:         8
        .size:           8
        .type_name:      'half*'
        .value_kind:     global_buffer
      - .address_space:  global
        .is_const:       true
        .name:           input
        .offset:         16
        .size:           8
        .type_name:      'float*'
        .value_kind:     global_buffer
      - .name:           cols
        .offset:         24
        .size:           4
        .type_name:      int
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 1
      - 2
    .max_flat_workgroup_size: 32
    .name:           matvec_fp16_asm
    .private_segment_fixed_size: 0
    .sgpr_count:     20
    .sgpr_spill_count: 0
    .symbol:         matvec_fp16_asm.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     28
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .name:           out
        .offset:         0
        .size:           8
        .type_name:      'float*'
        .value_kind:     global_buffer
      - .address_space:  global
        .is_const:       true
        .name:           nibbles
        .offset:         8
        .size:           8
        .type_name:      'uint*'
        .value_kind:     global_buffer
      - .address_space:  global
        .is_const:       true
        .name:           scales
        .offset:         16
        .size:           8
        .type_name:      'ushort*'
        .value_kind:     global_buffer
      - .address_space:  global
        .is_const:       true
        .name:           input
        .offset:         24
        .size:           8
        .type_name:      'float*'
        .value_kind:     global_buffer
      - .name:           cols
        .offset:         32
        .size:           4
        .type_name:      int
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 296
    .language:       OpenCL C
    .language_version:
      - 1
      - 2
    .max_flat_workgroup_size: 32
    .name:           matvec_q4_asm
    .private_segment_fixed_size: 0
    .sgpr_count:     36
    .sgpr_spill_count: 0
    .symbol:         matvec_q4_asm.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     32
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa--gfx1201
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
