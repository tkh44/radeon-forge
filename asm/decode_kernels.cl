#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Supporting RDNA 4 (gfx1201) OpenCL decode kernels paired with the
// hand-assembled matvec_q4_asm and matvec_fp16_asm binaries.
// Uses Wave32/WG128 reductions and supports live Multi-Layer LoRA deltas!

#define WG_NORM 128

inline float wg_reduce_sum(float val, __local float *scratch) {
    const int lane = get_local_id(0);
    scratch[lane] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = WG_NORM / 2; s > 0; s >>= 1) {
        if (lane < s) scratch[lane] += scratch[lane + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return scratch[0];
}

__kernel void embed_fp16(__global float *x, __global const half *table, int token, int dim) {
    const int i = get_global_id(0);
    if (i < dim) x[i] = vload_half((size_t)token * dim + i, table);
}

__kernel void rmsnorm_fp16(__global float *out, __global const float *in,
                           __global const half *w, int dim, int offset, float eps) {
    const int lane = get_local_id(0);
    __local float scratch[WG_NORM];
    float sum = 0.0f;
    for (int i = lane; i < dim; i += WG_NORM) sum = fma(in[i], in[i], sum);
    const float scale = rsqrt(wg_reduce_sum(sum, scratch) / (float)dim + eps);
    for (int i = lane; i < dim; i += WG_NORM) {
        out[i] = vload_half((size_t)offset + i, w) * (in[i] * scale);
    }
}

// Per-head RMSNorm in-place for Qwen3 q_norm / k_norm (1 WG of 64 lanes per head)
__kernel void head_rmsnorm_fp16(__global float *buf, int base_offset,
                                __global const half *w, int head_dim, float eps) {
    const int head = get_group_id(0);
    const int lane = get_local_id(0);
    const int off = base_offset + head * head_dim;
    __local float scratch[64];
    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 64) {
        float v = buf[off + d];
        sum = fma(v, v, sum);
    }
    scratch[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lane < s) scratch[lane] += scratch[lane + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv_rms = rsqrt(scratch[0] / (float)head_dim + eps);
    for (int d = lane; d < head_dim; d += 64) {
        buf[off + d] = vload_half(d, w) * (buf[off + d] * inv_rms);
    }
}

// Adjacent-pair RoPE (works on pre-paired HF split-half Q/K rows) + FP16 KV cache write!
// Storing KV cache in FP16 cuts KV bandwidth in half at long context.
__kernel void rope_and_cache_f16(__global float *qkv, __global half *k_cache, __global half *v_cache,
                                 int q_dim, int kv_dim, int head_dim, int layer, int pos, int seq_len, float theta) {
    const int i = get_global_id(0) * 2;
    if (i >= q_dim) return;
    const size_t off = ((size_t)layer * seq_len + pos) * kv_dim;
    const float angle = (float)pos * pow(theta, -(float)(i % head_dim) / (float)head_dim);
    float c;
    const float s = sincos(angle, &c);
    const float q0 = qkv[i];
    const float q1 = qkv[i + 1];
    qkv[i]     = q0 * c - q1 * s;
    qkv[i + 1] = q0 * s + q1 * c;
    if (i < kv_dim) {
        const float k0 = qkv[q_dim + i];
        const float k1 = qkv[q_dim + i + 1];
        vstore_half(k0 * c - k1 * s, off + i,     k_cache);
        vstore_half(k0 * s + k1 * c, off + i + 1, k_cache);
        vstore_half(qkv[q_dim + kv_dim + i],     off + i,     v_cache);
        vstore_half(qkv[q_dim + kv_dim + i + 1], off + i + 1, v_cache);
    }
}

// Single-token fused multi-head attention (1 workgroup of 128 lanes per head!)
// Computes scores, online/exact softmax, and V weighted sum in ONE kernel launch!
__kernel void attention_fused_f16(__global float *out, __global const float *qkv,
                                  __global const half *k_cache, __global const half *v_cache,
                                  __global float *scores,
                                  int head_dim, int kv_dim, int kv_repeat, int layer, int count, int seq_len) {
    const int head = get_group_id(0);
    const int lane = get_local_id(0);
    const int kv_head = head / kv_repeat;
    const size_t k_layer_base = (size_t)layer * seq_len * kv_dim + kv_head * head_dim;
    const size_t s_base = (size_t)head * seq_len;
    const float inv_sqrt_d = rsqrt((float)head_dim);
    __local float scratch[WG_NORM];
    __local float q_loc[128]; // supports head_dim <= 128

    if (lane < head_dim) q_loc[lane] = qkv[head * head_dim + lane];
    barrier(CLK_LOCAL_MEM_FENCE);

    // 1. Score all positions t in [0, count)
    float local_max = -INFINITY;
    for (int t = lane; t < count; t += WG_NORM) {
        const size_t koff = k_layer_base + (size_t)t * kv_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot = fma(q_loc[d], vload_half(koff + d, k_cache), dot);
        }
        float sc = dot * inv_sqrt_d;
        scores[s_base + t] = sc;
        local_max = fmax(local_max, sc);
    }

    // 2. Max reduction
    scratch[lane] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = WG_NORM / 2; s > 0; s >>= 1) {
        if (lane < s) scratch[lane] = fmax(scratch[lane], scratch[lane + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float max_val = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. Exp & sum reduction
    float local_sum = 0.0f;
    for (int t = lane; t < count; t += WG_NORM) {
        float e = exp(scores[s_base + t] - max_val);
        scores[s_base + t] = e;
        local_sum += e;
    }
    const float inv_sum = 1.0f / wg_reduce_sum(local_sum, scratch);
    for (int t = lane; t < count; t += WG_NORM) {
        scores[s_base + t] *= inv_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4. Weighted V sum (one lane per head_dim dimension when head_dim <= WG_NORM)
    if (lane < head_dim) {
        float acc = 0.0f;
        const size_t v_base = k_layer_base + lane;
        for (int t = 0; t < count; ++t) {
            acc = fma(scores[s_base + t], vload_half(v_base + (size_t)t * kv_dim, v_cache), acc);
        }
        out[head * head_dim + lane] = acc;
    }
}

__kernel void add_residual(__global float *x, __global const float *upd, int n) {
    const int i = get_global_id(0);
    if (i < n) x[i] += upd[i];
}

__kernel void add_bias(__global float *y, __global const float *b, int n) {
    const int i = get_global_id(0);
    if (i < n) y[i] += b[i];
}

__kernel void swiglu(__global float *gate_up, int hidden_dim) {
    const int i = get_global_id(0);
    if (i < hidden_dim) {
        const float g = gate_up[i];
        gate_up[i] = (g / (1.0f + exp(-g))) * gate_up[hidden_dim + i];
    }
}

// Live Multi-Layer LoRA projection:
//   Step 1: tmp[r] = sum_k A[r, k] * x[k]   (launch global = rank)
//   Step 2: y[out_off + o] += scale * sum_r B[o, r] * tmp[r]  (launch global = out_dim)
__kernel void lora_down(__global float *tmp, __global const float *A, __global const float *x,
                        int in_dim, int rank) {
    const int r = get_global_id(0);
    if (r >= rank) return;
    float s = 0.0f;
    const size_t off = (size_t)r * in_dim;
    for (int k = 0; k < in_dim; ++k) s = fma(A[off + k], x[k], s);
    tmp[r] = s;
}

__kernel void lora_up_add(__global float *y, __global const float *B, __global const float *tmp,
                          int out_dim, int out_offset, int rank, float scale) {
    const int o = get_global_id(0);
    if (o >= out_dim) return;
    float s = 0.0f;
    const size_t off = (size_t)o * rank;
    for (int r = 0; r < rank; ++r) s = fma(B[off + r], tmp[r], s);
    y[out_offset + o] += scale * s;
}

// GPU argmax so greedy decode only reads back 4 bytes instead of 196 KB!
__kernel void argmax_f32(__global const float *logits, __global int *out_id, int vocab) {
    const int lane = get_local_id(0);
    __local float s_val[WG_NORM];
    __local int   s_idx[WG_NORM];
    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = lane; i < vocab; i += WG_NORM) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[lane] = best_v;
    s_idx[lane] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = WG_NORM / 2; s > 0; s >>= 1) {
        if (lane < s) {
            if (s_val[lane + s] > s_val[lane] || (s_val[lane + s] == s_val[lane] && s_idx[lane + s] < s_idx[lane])) {
                s_val[lane] = s_val[lane + s];
                s_idx[lane] = s_idx[lane + s];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) out_id[0] = s_idx[0];
}
