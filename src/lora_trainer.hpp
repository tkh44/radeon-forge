#pragma once

#include "engine.hpp"
#include <random>

namespace rforge {

// Full 24-Layer Multi-Layer LoRA GPU Trainer using Vulkan 1.4 RDNA 4 WMMA Matrix Cores!
// Trains low-rank adapters ΔW = (alpha/r) * B @ A across ALL 24 transformer layers
// (configurable target mask over q, k, v, o, gate, up, down) with:
//   - Exact Vulkan WMMA forward + backward through all 24 layers
//   - Exact GPU backward for Cross-Entropy (assistant-only masked SFT), RMSNorm,
//     Split-Half RoPE (via R(-theta)), Causal Multi-Head Attention, SwiGLU
//   - FP32 AdamW optimizer on GPU with cosine learning-rate schedule
//   - Built-in numerical finite-difference gradient verifier on real GPU silicon!

struct TrainExample {
    std::vector<int32_t> tokens; // length L >= 2 (input = tokens[0..L-2], target = tokens[1..L-1])
    size_t prompt_len = 1;       // targets before prompt_len are masked (-1)
};

struct TrainConfig {
    uint32_t rank = 8;
    float alpha = 16.0f;
    uint32_t target_mask = 0x7Fu; // all 7 projections across all 24 layers!
    uint32_t epochs = 6;
    float lr = 3e-4f;
    float weight_decay = 0.01f;
    uint32_t max_seq = 256;
    uint32_t seed = 42;
};

class LoraTrainer {
public:
    ForgeEngine& eng;
    VulkanBackend& vk;
    ModelConfig cfg;
    TrainConfig tcfg;

    // Training-specific backward pipelines
    VkPipe p_bwd_ce{}, p_bwd_rms{}, p_bwd_swiglu{}, p_bwd_attn{}, p_adamw{};

    // Per-layer saved forward activations for exact 24-layer backprop
    struct LayerActs {
        VkBuf x_in{}, norm_att{}, inv_rms_att{};
        VkBuf q_rot{}, k_rot{}, v{}, attn_probs{}, attn_out{};
        VkBuf x_mid{}, norm_ffn{}, inv_rms_ffn{};
        VkBuf gate{}, up{}, ffn_act{};
    };
    std::vector<LayerActs> acts;
    VkBuf x_final{}, norm_final{}, inv_rms_final{};

    // Training LoRA weights + gradients + AdamW state (all FP32 in VRAM!)
    struct LoraParamGpu {
        VkBuf A{}, B{};
        VkBuf gA{}, gB{};
        VkBuf mA{}, vA{}, mB{}, vB{};
        uint32_t in_d = 0, out_d = 0;
        bool active = false;
    };
    std::vector<std::array<LoraParamGpu, 7>> lora;

    // Shared forward/backward scratch buffers (sized for tcfg.max_seq)
    VkBuf d_toks{}, d_targets{}, d_losses{}, d_logits{}, d_dlogits{};
    VkBuf d_dx{}, d_dnorm{}, d_dq{}, d_dk{}, d_dv{}, d_dattn{}, d_ds{};
    VkBuf d_dgate{}, d_dup{}, d_dffn{}, d_lora_h{}, d_lora_dh{}, d_dummy_kv{};

    uint32_t adam_step = 0;

    LoraTrainer(ForgeEngine& engine, const TrainConfig& tc)
        : eng(engine), vk(*engine.vk), cfg(engine.cfg), tcfg(tc)
    {
        if (!eng.vk) throw std::runtime_error("LoraTrainer requires Vulkan backend");
        if (eng.has_qk_norm || cfg.q_dim != cfg.dim) {
            throw std::runtime_error("LoraTrainer currently supports Llama/SmolLM2 and Qwen2 architectures (Qwen3 QK-norm backward not yet implemented).");
        }
        fs::path b = eng.root_dir / "build";
        p_bwd_ce     = vk.create_pipeline(b / "bwd_cross_entropy.spv", 4, 12);
        p_bwd_rms    = vk.create_pipeline(b / "bwd_rmsnorm.spv", 5, 16);
        p_bwd_swiglu = vk.create_pipeline(b / "bwd_swiglu.spv", 5, 4);
        p_bwd_attn   = vk.create_pipeline(b / "bwd_attn.spv", 9, 24);
        p_adamw      = vk.create_pipeline(b / "adamw.spv", 4, 32);

        allocate_buffers();
        init_lora_params();
    }

    ~LoraTrainer() {
        auto fb = [&](VkBuf& b) { vk.destroy_buffer(b); };
        for (auto& a : acts) {
            fb(a.x_in); fb(a.norm_att); fb(a.inv_rms_att);
            fb(a.q_rot); fb(a.k_rot); fb(a.v); fb(a.attn_probs); fb(a.attn_out);
            fb(a.x_mid); fb(a.norm_ffn); fb(a.inv_rms_ffn);
            fb(a.gate); fb(a.up); fb(a.ffn_act);
        }
        fb(x_final); fb(norm_final); fb(inv_rms_final);
        for (auto& ly : lora) {
            for (auto& p : ly) {
                fb(p.A); fb(p.B); fb(p.gA); fb(p.gB);
                fb(p.mA); fb(p.vA); fb(p.mB); fb(p.vB);
            }
        }
        fb(d_toks); fb(d_targets); fb(d_losses); fb(d_logits); fb(d_dlogits);
        fb(d_dx); fb(d_dnorm); fb(d_dq); fb(d_dk); fb(d_dv); fb(d_dattn); fb(d_ds);
        fb(d_dgate); fb(d_dup); fb(d_dffn); fb(d_lora_h); fb(d_lora_dh); fb(d_dummy_kv);
        vk.destroy_pipeline(p_bwd_ce);
        vk.destroy_pipeline(p_bwd_rms);
        vk.destroy_pipeline(p_bwd_swiglu);
        vk.destroy_pipeline(p_bwd_attn);
        vk.destroy_pipeline(p_adamw);
    }

    size_t total_trainable_params() const {
        size_t total = 0;
        for (const auto& ly : lora)
            for (const auto& p : ly)
                if (p.active) total += size_t(tcfg.rank) * (p.in_d + p.out_d);
        return total;
    }

    // Forward + optional exact 24-layer backward on one training example.
    // Returns (sum_nll, scored_token_count).
    std::pair<double, uint32_t> run_example(const TrainExample& ex, bool do_backward, bool zero_grads_first = true) {
        if (ex.tokens.size() < 2) throw std::runtime_error("Example needs >= 2 tokens");
        uint32_t S = uint32_t(ex.tokens.size() - 1);
        if (S > tcfg.max_seq) throw std::runtime_error("Example exceeds trainer max_seq (" + std::to_string(tcfg.max_seq) + ")");

        std::vector<int32_t> inp(S), tgt(S);
        uint32_t valid = 0;
        for (uint32_t t = 0; t < S; ++t) {
            inp[t] = ex.tokens[t];
            if (t + 1 < ex.prompt_len) {
                tgt[t] = -1;
            } else {
                tgt[t] = ex.tokens[t + 1];
                valid++;
            }
        }
        if (valid == 0) return {0.0, 0};

        vk.upload(d_toks, inp.data(), S * 4);
        vk.upload(d_targets, tgt.data(), S * 4);

        const float lora_scale = tcfg.alpha / float(tcfg.rank);
        const float loss_scale = 4.0f; // Gentle loss scale: avoids both FP16 underflow and Layer-0 overflow
        const uint32_t kv_rep = cfg.n_heads / cfg.n_kv_heads;

        vk.reset_descriptors();
        vk.begin_cmd();

        if (do_backward && zero_grads_first) {
            for (auto& ly : lora) {
                for (auto& p : ly) {
                    if (!p.active) continue;
                    vk.pfnCmdFillBuffer(vk.cmd, p.gA.buffer, 0, VK_WHOLE_SIZE, 0);
                    vk.pfnCmdFillBuffer(vk.cmd, p.gB.buffer, 0, VK_WHOLE_SIZE, 0);
                }
            }
            vk.cmd_barrier();
        }

        auto wmma_nt = [&](const VkBuf& A, const VkBuf& B, const VkBuf& C, uint32_t M, uint32_t N, uint32_t K, float beta = 0.0f) {
            struct PC { uint32_t M, N, K; float alpha, beta; } pc{M, N, K, 1.0f, beta};
            auto ds = vk.make_set(eng.p_wmma_nt, {A.buffer, B.buffer, C.buffer});
            vk.cmd_dispatch(eng.p_wmma_nt, ds, &pc, (N + 63) / 64, (M + 63) / 64, 1);
            vk.cmd_barrier();
        };
        auto wmma_nn = [&](const VkBuf& A, const VkBuf& B, const VkBuf& C, uint32_t M, uint32_t N, uint32_t K, float beta = 0.0f) {
            struct PC { uint32_t M, N, K; float alpha, beta; } pc{M, N, K, 1.0f, beta};
            auto ds = vk.make_set(eng.p_wmma_nn, {A.buffer, B.buffer, C.buffer});
            vk.cmd_dispatch(eng.p_wmma_nn, ds, &pc, (N + 63) / 64, (M + 63) / 64, 1);
            vk.cmd_barrier();
        };
        auto small_gemm = [&](const VkBuf& A, const VkBuf& B, const VkBuf& C,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t mode, float alpha, float beta) {
            struct PC { uint32_t M, N, K, mode; float alpha, beta; } pc{M, N, K, mode, alpha, beta};
            auto ds = vk.make_set(eng.p_lora_gemm, {A.buffer, B.buffer, C.buffer});
            vk.cmd_dispatch(eng.p_lora_gemm, ds, &pc, (N + 15) / 16, (M + 15) / 16, 1);
            vk.cmd_barrier();
        };

        auto fwd_linear = [&](uint32_t l, int p_idx, const VkBuf& X, const VkBuf& W, const VkBuf& Y, uint32_t out_d, uint32_t in_d) {
            wmma_nt(X, W, Y, S, out_d, in_d, 0.0f);
            if (lora[l][p_idx].active) {
                small_gemm(X, lora[l][p_idx].A, d_lora_h, S, tcfg.rank, in_d, 0u, 1.0f, 0.0f);
                small_gemm(d_lora_h, lora[l][p_idx].B, Y, S, out_d, tcfg.rank, 0u, lora_scale, 1.0f);
            }
        };

        auto bwd_linear = [&](uint32_t l, int p_idx, const VkBuf& dY, const VkBuf& X, const VkBuf& W,
                              const VkBuf& dX, uint32_t out_d, uint32_t in_d, float dx_beta) {
            // 1) Base frozen weight backprop on RDNA 4 WMMA cores: dX = dx_beta * dX + dY @ W
            wmma_nn(dY, W, dX, S, in_d, out_d, dx_beta);
            // 2) Exact FP32 LoRA gradients + LoRA dX contribution:
            if (lora[l][p_idx].active) {
                auto& lp = lora[l][p_idx];
                // Recompute tiny rank-r H = X @ A^T [S, r]
                small_gemm(X, lp.A, d_lora_h, S, tcfg.rank, in_d, 0u, 1.0f, 0.0f);
                // gB[out_d, r] += (scale / loss_scale) * dY[S, out_d]^T @ H[S, r]
                small_gemm(dY, d_lora_h, lp.gB, out_d, tcfg.rank, S, 2u, lora_scale / loss_scale, 1.0f);
                // dH[S, r] = scale * dY[S, out_d] @ B[out_d, r]
                small_gemm(dY, lp.B, d_lora_dh, S, tcfg.rank, out_d, 1u, lora_scale, 0.0f);
                // gA[r, in_d] += (1 / loss_scale) * dH[S, r]^T @ X[S, in_d]
                small_gemm(d_lora_dh, X, lp.gA, tcfg.rank, in_d, S, 2u, 1.0f / loss_scale, 1.0f);
                // dX[S, in_d] += dH[S, r] @ A[r, in_d]
                small_gemm(d_lora_dh, lp.A, dX, S, in_d, tcfg.rank, 1u, 1.0f, 1.0f);
            }
        };

        // =================== FORWARD PASS (ALL 24 LAYERS) ===================
        {
            struct PC { uint32_t seq, dim; } pc{S, cfg.dim};
            auto ds = vk.make_set(eng.p_embed, {d_toks.buffer, eng.vk_embed.buffer, acts[0].x_in.buffer});
            vk.cmd_dispatch(eng.p_embed, ds, &pc, (S * cfg.dim + 255) / 256);
            vk.cmd_barrier();
        }

        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            auto& a = acts[l];
            auto& w = eng.vk_layers[l];
            VkBuf& next_x = (l + 1 < cfg.n_layers) ? acts[l + 1].x_in : x_final;

            // 1. Attention RMSNorm
            {
                struct PC { uint32_t seq, dim, w_off; float eps; } pc{S, cfg.dim, l * cfg.dim, cfg.rms_eps};
                auto ds = vk.make_set(eng.p_rmsnorm, {a.x_in.buffer, eng.vk_rms_att.buffer, a.norm_att.buffer, a.inv_rms_att.buffer});
                vk.cmd_dispatch(eng.p_rmsnorm, ds, &pc, S);
                vk.cmd_barrier();
            }
            // 2. Q, K, V (+ optional Qwen2 QKV bias)
            fwd_linear(l, 0, a.norm_att, w.w_q, a.q_rot, cfg.dim, cfg.dim);
            if (eng.has_qkv_bias) {
                struct PC { uint32_t seq, dim; } pc{S, cfg.dim};
                auto ds = vk.make_set(eng.p_add_bias, {a.q_rot.buffer, w.b_q.buffer});
                vk.cmd_dispatch(eng.p_add_bias, ds, &pc, (S * cfg.dim + 255) / 256);
                vk.cmd_barrier();
            }
            fwd_linear(l, 1, a.norm_att, w.w_k, a.k_rot, cfg.kv_dim, cfg.dim);
            if (eng.has_qkv_bias) {
                struct PC { uint32_t seq, dim; } pc{S, cfg.kv_dim};
                auto ds = vk.make_set(eng.p_add_bias, {a.k_rot.buffer, w.b_k.buffer});
                vk.cmd_dispatch(eng.p_add_bias, ds, &pc, (S * cfg.kv_dim + 255) / 256);
                vk.cmd_barrier();
            }
            fwd_linear(l, 2, a.norm_att, w.w_v, a.v, cfg.kv_dim, cfg.dim);
            if (eng.has_qkv_bias) {
                struct PC { uint32_t seq, dim; } pc{S, cfg.kv_dim};
                auto ds = vk.make_set(eng.p_add_bias, {a.v.buffer, w.b_v.buffer});
                vk.cmd_dispatch(eng.p_add_bias, ds, &pc, (S * cfg.kv_dim + 255) / 256);
                vk.cmd_barrier();
            }

            // 3. Split-Half RoPE (forward, dir = +1.0, write_cache = 0)
            {
                struct PC {
                    uint32_t seq, pos_off, dim, kv_dim, head_dim, layer, max_s;
                    float theta, dir; uint32_t write_c;
                } pc{S, 0u, cfg.dim, cfg.kv_dim, cfg.head_dim, l, S, cfg.rope_theta, 1.0f, 0u};
                auto ds = vk.make_set(eng.p_rope_kv, {a.q_rot.buffer, a.k_rot.buffer, a.v.buffer, d_dummy_kv.buffer, d_dummy_kv.buffer});
                vk.cmd_dispatch(eng.p_rope_kv, ds, &pc, (S * (cfg.dim / 2) + 127) / 128);
                vk.cmd_barrier();
            }

            // 4. Causal Multi-Head Attention (use_cache = 0, save_probs = 1)
            {
                struct PC {
                    uint32_t seq, pos_off, dim, kv_dim, head_dim, kv_rep, layer, max_s, use_c, save_p;
                } pc{S, 0u, cfg.dim, cfg.kv_dim, cfg.head_dim, kv_rep, l, S, 0u, do_backward ? 1u : 0u};
                auto ds = vk.make_set(eng.p_attn, {a.q_rot.buffer, a.k_rot.buffer, a.v.buffer, d_dummy_kv.buffer, d_dummy_kv.buffer, a.attn_out.buffer, a.attn_probs.buffer});
                vk.cmd_dispatch(eng.p_attn, ds, &pc, S, cfg.n_heads, 1);
                vk.cmd_barrier();
            }

            // 5. O projection + residual -> x_mid
            fwd_linear(l, 3, a.attn_out, w.w_o, a.x_mid, cfg.dim, cfg.dim);
            {
                struct PC { uint32_t count; } pc{S * cfg.dim};
                auto ds = vk.make_set(eng.p_add, {a.x_mid.buffer, a.x_in.buffer});
                vk.cmd_dispatch(eng.p_add, ds, &pc, (S * cfg.dim + 255) / 256);
                vk.cmd_barrier();
            }

            // 6. FFN RMSNorm
            {
                struct PC { uint32_t seq, dim, w_off; float eps; } pc{S, cfg.dim, l * cfg.dim, cfg.rms_eps};
                auto ds = vk.make_set(eng.p_rmsnorm, {a.x_mid.buffer, eng.vk_rms_ffn.buffer, a.norm_ffn.buffer, a.inv_rms_ffn.buffer});
                vk.cmd_dispatch(eng.p_rmsnorm, ds, &pc, S);
                vk.cmd_barrier();
            }

            // 7. Gate + Up + SwiGLU
            fwd_linear(l, 4, a.norm_ffn, w.w_gate, a.gate, cfg.hidden_dim, cfg.dim);
            fwd_linear(l, 5, a.norm_ffn, w.w_up, a.up, cfg.hidden_dim, cfg.dim);
            {
                struct PC { uint32_t count; } pc{S * cfg.hidden_dim};
                auto ds = vk.make_set(eng.p_swiglu, {a.gate.buffer, a.up.buffer, a.ffn_act.buffer});
                vk.cmd_dispatch(eng.p_swiglu, ds, &pc, (S * cfg.hidden_dim + 255) / 256);
                vk.cmd_barrier();
            }

            // 8. Down projection + residual -> next_x
            fwd_linear(l, 6, a.ffn_act, w.w_down, next_x, cfg.dim, cfg.hidden_dim);
            {
                struct PC { uint32_t count; } pc{S * cfg.dim};
                auto ds = vk.make_set(eng.p_add, {next_x.buffer, a.x_mid.buffer});
                vk.cmd_dispatch(eng.p_add, ds, &pc, (S * cfg.dim + 255) / 256);
                vk.cmd_barrier();
            }
        }

        // Final RMSNorm + LM Head Logits + Masked Cross-Entropy
        {
            struct PC { uint32_t seq, dim, w_off; float eps; } pc{S, cfg.dim, 0u, cfg.rms_eps};
            auto ds = vk.make_set(eng.p_rmsnorm, {x_final.buffer, eng.vk_rms_final.buffer, norm_final.buffer, inv_rms_final.buffer});
            vk.cmd_dispatch(eng.p_rmsnorm, ds, &pc, S);
            vk.cmd_barrier();
        }
        wmma_nt(norm_final, eng.vk_lm_head, d_logits, S, cfg.vocab_size, cfg.dim, 0.0f);
        {
            struct PC { uint32_t seq, vocab; float inv_valid; } pc{S, cfg.vocab_size, loss_scale / float(valid)};
            auto ds = vk.make_set(p_bwd_ce, {d_logits.buffer, d_targets.buffer, d_losses.buffer, d_dlogits.buffer});
            vk.cmd_dispatch(p_bwd_ce, ds, &pc, S);
            vk.cmd_barrier();
        }

        // =================== EXACT 24-LAYER BACKWARD PASS ===================
        if (do_backward) {
            // Backprop LM Head -> d_dnorm -> Final RMSNorm -> d_dx
            wmma_nn(d_dlogits, eng.vk_lm_head, d_dnorm, S, cfg.dim, cfg.vocab_size, 0.0f);
            {
                struct PC { uint32_t seq, dim, w_off; float beta; } pc{S, cfg.dim, 0u, 0.0f};
                auto ds = vk.make_set(p_bwd_rms, {d_dnorm.buffer, x_final.buffer, eng.vk_rms_final.buffer, inv_rms_final.buffer, d_dx.buffer});
                vk.cmd_dispatch(p_bwd_rms, ds, &pc, S);
                vk.cmd_barrier();
            }

            for (int li = int(cfg.n_layers) - 1; li >= 0; --li) {
                uint32_t l = uint32_t(li);
                auto& a = acts[l];
                auto& w = eng.vk_layers[l];

                // FFN Down backward -> d_dffn
                bwd_linear(l, 6, d_dx, a.ffn_act, w.w_down, d_dffn, cfg.dim, cfg.hidden_dim, 0.0f);

                // SwiGLU backward -> (d_dgate, d_dup)
                {
                    struct PC { uint32_t count; } pc{S * cfg.hidden_dim};
                    auto ds = vk.make_set(p_bwd_swiglu, {d_dffn.buffer, a.gate.buffer, a.up.buffer, d_dgate.buffer, d_dup.buffer});
                    vk.cmd_dispatch(p_bwd_swiglu, ds, &pc, (S * cfg.hidden_dim + 255) / 256);
                    vk.cmd_barrier();
                }

                // Gate + Up backward -> d_dnorm
                bwd_linear(l, 4, d_dgate, a.norm_ffn, w.w_gate, d_dnorm, cfg.hidden_dim, cfg.dim, 0.0f);
                bwd_linear(l, 5, d_dup,   a.norm_ffn, w.w_up,   d_dnorm, cfg.hidden_dim, cfg.dim, 1.0f);

                // FFN RMSNorm backward -> accumulate into residual d_dx (beta = 1.0)!
                {
                    struct PC { uint32_t seq, dim, w_off; float beta; } pc{S, cfg.dim, l * cfg.dim, 1.0f};
                    auto ds = vk.make_set(p_bwd_rms, {d_dnorm.buffer, a.x_mid.buffer, eng.vk_rms_ffn.buffer, a.inv_rms_ffn.buffer, d_dx.buffer});
                    vk.cmd_dispatch(p_bwd_rms, ds, &pc, S);
                    vk.cmd_barrier();
                }

                // O projection backward -> d_dattn
                bwd_linear(l, 3, d_dx, a.attn_out, w.w_o, d_dattn, cfg.dim, cfg.dim, 0.0f);

                // Attention backward (Pass 0: dS & dQ; Pass 1: dK & dV)
                {
                    struct PC { uint32_t seq, dim, kv_dim, head_dim, kv_rep, pass_id; };
                    auto ds = vk.make_set(p_bwd_attn, {
                        d_dattn.buffer, a.q_rot.buffer, a.k_rot.buffer, a.v.buffer,
                        a.attn_probs.buffer, d_ds.buffer, d_dq.buffer, d_dk.buffer, d_dv.buffer
                    });
                    PC pc0{S, cfg.dim, cfg.kv_dim, cfg.head_dim, kv_rep, 0u};
                    vk.cmd_dispatch(p_bwd_attn, ds, &pc0, S, cfg.n_heads, 1);
                    vk.cmd_barrier();
                    PC pc1{S, cfg.dim, cfg.kv_dim, cfg.head_dim, kv_rep, 1u};
                    vk.cmd_dispatch(p_bwd_attn, ds, &pc1, S, cfg.n_kv_heads, 1);
                    vk.cmd_barrier();
                }

                // Inverse RoPE backward (dir = -1.0 -> exact R(theta)^T = R(-theta)!)
                {
                    struct PC {
                        uint32_t seq, pos_off, dim, kv_dim, head_dim, layer, max_s;
                        float theta, dir; uint32_t write_c;
                    } pc{S, 0u, cfg.dim, cfg.kv_dim, cfg.head_dim, l, S, cfg.rope_theta, -1.0f, 0u};
                    auto ds = vk.make_set(eng.p_rope_kv, {d_dq.buffer, d_dk.buffer, d_dv.buffer, d_dummy_kv.buffer, d_dummy_kv.buffer});
                    vk.cmd_dispatch(eng.p_rope_kv, ds, &pc, (S * (cfg.dim / 2) + 127) / 128);
                    vk.cmd_barrier();
                }

                // Q, K, V backward -> d_dnorm
                bwd_linear(l, 0, d_dq, a.norm_att, w.w_q, d_dnorm, cfg.dim, cfg.dim, 0.0f);
                bwd_linear(l, 1, d_dk, a.norm_att, w.w_k, d_dnorm, cfg.kv_dim, cfg.dim, 1.0f);
                bwd_linear(l, 2, d_dv, a.norm_att, w.w_v, d_dnorm, cfg.kv_dim, cfg.dim, 1.0f);

                // Attention RMSNorm backward -> accumulate into residual d_dx (beta = 1.0)!
                if (l > 0) {
                    struct PC { uint32_t seq, dim, w_off; float beta; } pc{S, cfg.dim, l * cfg.dim, 1.0f};
                    auto ds = vk.make_set(p_bwd_rms, {d_dnorm.buffer, a.x_in.buffer, eng.vk_rms_att.buffer, a.inv_rms_att.buffer, d_dx.buffer});
                    vk.cmd_dispatch(p_bwd_rms, ds, &pc, S);
                    vk.cmd_barrier();
                }
            }
        }

        vk.submit_and_wait();

        std::vector<float> h_losses(S);
        vk.download(d_losses, h_losses.data(), S * 4);
        double sum_nll = 0.0;
        for (uint32_t t = 0; t < S; ++t) {
            if (!std::isfinite(h_losses[t])) throw std::runtime_error("Non-finite training loss! Lower --lr.");
            sum_nll += double(h_losses[t]);
        }
        return {sum_nll, valid};
    }

    void optimizer_step(float lr) {
        adam_step++;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float inv_bc1 = 1.0f / (1.0f - std::pow(b1, float(adam_step)));
        const float inv_bc2 = 1.0f / (1.0f - std::pow(b2, float(adam_step)));

        vk.reset_descriptors();
        vk.begin_cmd();
        for (auto& ly : lora) {
            for (auto& p : ly) {
                if (!p.active) continue;
                uint32_t nA = tcfg.rank * p.in_d;
                uint32_t nB = p.out_d * tcfg.rank;
                struct PC { uint32_t count; float lr, b1, b2, ibc1, ibc2, wd, eps; };
                PC pcA{nA, lr, b1, b2, inv_bc1, inv_bc2, tcfg.weight_decay, eps};
                auto dsA = vk.make_set(p_adamw, {p.A.buffer, p.mA.buffer, p.vA.buffer, p.gA.buffer});
                vk.cmd_dispatch(p_adamw, dsA, &pcA, (nA + 255) / 256);

                PC pcB{nB, lr, b1, b2, inv_bc1, inv_bc2, tcfg.weight_decay, eps};
                auto dsB = vk.make_set(p_adamw, {p.B.buffer, p.mB.buffer, p.vB.buffer, p.gB.buffer});
                vk.cmd_dispatch(p_adamw, dsB, &pcB, (nB + 255) / 256);
            }
        }
        vk.submit_and_wait();
    }

    double eval_ppl(const std::vector<TrainExample>& examples) {
        double nll = 0.0;
        uint64_t toks = 0;
        for (const auto& ex : examples) {
            auto [l, c] = run_example(ex, /*do_backward=*/false);
            nll += l;
            toks += c;
        }
        return (toks > 0) ? std::exp(nll / double(toks)) : 0.0;
    }

    LoraWeightsHost export_weights() {
        LoraWeightsHost out;
        out.n_layers = cfg.n_layers;
        out.dim = cfg.dim;
        out.hidden_dim = cfg.hidden_dim;
        out.kv_dim = cfg.kv_dim;
        out.rank = tcfg.rank;
        out.alpha = tcfg.alpha;
        out.target_mask = tcfg.target_mask;
        out.layers.resize(cfg.n_layers);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            for (int p = 0; p < 7; ++p) {
                if (!lora[l][p].active) continue;
                out.layers[l].active[p] = true;
                out.layers[l].A[p].resize(size_t(tcfg.rank) * lora[l][p].in_d);
                out.layers[l].B[p].resize(size_t(lora[l][p].out_d) * tcfg.rank);
                vk.download(lora[l][p].A, out.layers[l].A[p].data(), out.layers[l].A[p].size() * 4);
                vk.download(lora[l][p].B, out.layers[l].B[p].data(), out.layers[l].B[p].size() * 4);
            }
        }
        return out;
    }

    // Independent full-matrix directional derivative finite-difference verification across ALL 24 layers!
    // Perturbs each tested LoRA tensor along a unit-norm direction U (dL/dt = dot(G, U)),
    // verifying ALL elements of the tensor simultaneously well above FP16 rounding noise.
    bool verify_gradients(const TrainExample& ex) {
        std::mt19937 rng(99);
        std::normal_distribution<float> d(0.0f, 0.01f);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            for (int p = 0; p < 7; ++p) {
                if (!lora[l][p].active) continue;
                std::vector<float> binit(size_t(lora[l][p].out_d) * tcfg.rank);
                for (auto& x : binit) x = d(rng);
                vk.upload(lora[l][p].B, binit.data(), binit.size() * 4);
            }
        }
        auto [base_nll, valid] = run_example(ex, /*do_backward=*/true, /*zero_grads_first=*/true);
        double base_loss = base_nll / double(valid);

        struct Probe { uint32_t layer; int proj; bool is_A; std::string name; };
        uint32_t last_l = cfg.n_layers - 1;
        uint32_t mid_l  = cfg.n_layers / 2;
        std::string s_last = "L" + std::to_string(last_l);
        std::string s_mid  = "L" + std::to_string(mid_l);
        std::vector<Probe> probes = {
            {last_l, 6, false, s_last + ".down.B"},
            {last_l, 4, true,  s_last + ".gate.A"},
            {last_l, 3, false, s_last + ".o.B"},
            {last_l, 0, true,  s_last + ".q.A"},
            {last_l, 1, false, s_last + ".k.B"},
            {last_l, 2, false, s_last + ".v.B"},
            {mid_l,  0, true,  s_mid  + ".q.A"},
            {mid_l,  2, false, s_mid  + ".v.B"},
            { 0,     5, true,  "L0.up.A"},
            { 0,     0, false, "L0.q.B"},
        };

        bool all_ok = true;
        std::cout << cfg.n_layers << "-Layer WMMA LoRA Directional Finite-Difference Check (base loss=" << base_loss << "):\n";
        for (const auto& pr : probes) {
            if (!lora[pr.layer][pr.proj].active) continue;
            auto& lp = lora[pr.layer][pr.proj];
            VkBuf& wbuf = pr.is_A ? lp.A : lp.B;
            VkBuf& gbuf = pr.is_A ? lp.gA : lp.gB;
            size_t n = pr.is_A ? (size_t(tcfg.rank) * lp.in_d) : (size_t(lp.out_d) * tcfg.rank);

            std::vector<float> orig(n), grad(n), dir(n), wp(n), wm(n);
            vk.download(wbuf, orig.data(), n * 4);
            vk.download(gbuf, grad.data(), n * 4);

            double gnorm = 0.0;
            for (float g : grad) gnorm += double(g) * double(g);
            gnorm = std::sqrt(gnorm);
            double anal_dir = gnorm;
            for (size_t i = 0; i < n; ++i) {
                dir[i] = (gnorm > 1e-12) ? float(grad[i] / gnorm) : 0.0f;
            }
            // Average two central-difference radii to suppress FP16 WMMA quantization jitter across 24-36 layers
            const float radii[2] = {0.020f, 0.030f};
            double num_dir = 0.0;
            for (float eps : radii) {
                for (size_t i = 0; i < n; ++i) {
                    wp[i] = orig[i] + eps * dir[i];
                    wm[i] = orig[i] - eps * dir[i];
                }
                vk.upload(wbuf, wp.data(), n * 4);
                auto [lp_nll, v1] = run_example(ex, false);
                vk.upload(wbuf, wm.data(), n * 4);
                auto [lm_nll, v2] = run_example(ex, false);
                num_dir += 0.5 * (((lp_nll / double(v1)) - (lm_nll / double(v2))) / (2.0 * eps));
            }
            vk.upload(wbuf, orig.data(), n * 4);

            double abs_err = std::fabs(anal_dir - num_dir);
            double rel_err = abs_err / std::max(1e-4, std::max(std::fabs(num_dir), std::fabs(anal_dir)));
            bool ok = (rel_err < 0.12 || abs_err < 0.025);
            if (!ok) all_ok = false;
            std::cout << "  " << std::setw(12) << pr.name
                      << " | gpu_dL=" << std::setw(10) << std::fixed << std::setprecision(5) << anal_dir
                      << " | fd_dL=" << std::setw(10) << num_dir
                      << " | abs=" << std::setprecision(4) << abs_err
                      << " rel=" << rel_err
                      << (ok ? "  PASS\n" : "  FAIL\n");
        }
        return all_ok;
    }

private:
    std::pair<uint32_t, uint32_t> proj_dims(int p) const {
        switch (p) {
            case 0: return {cfg.dim, cfg.dim};
            case 1: case 2: return {cfg.kv_dim, cfg.dim};
            case 3: return {cfg.dim, cfg.dim};
            case 4: case 5: return {cfg.hidden_dim, cfg.dim};
            case 6: return {cfg.dim, cfg.hidden_dim};
            default: return {0, 0};
        }
    }

    void allocate_buffers() {
        const size_t S = tcfg.max_seq;
        acts.resize(cfg.n_layers);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            auto& a = acts[l];
            a.x_in       = vk.create_buffer(S * cfg.dim * 4);
            a.norm_att   = vk.create_buffer(S * cfg.dim * 4);
            a.inv_rms_att= vk.create_buffer(S * 4);
            a.q_rot      = vk.create_buffer(S * cfg.dim * 4);
            a.k_rot      = vk.create_buffer(S * cfg.kv_dim * 4);
            a.v          = vk.create_buffer(S * cfg.kv_dim * 4);
            a.attn_probs = vk.create_buffer(size_t(cfg.n_heads) * S * S * 4);
            a.attn_out   = vk.create_buffer(S * cfg.dim * 4);
            a.x_mid      = vk.create_buffer(S * cfg.dim * 4);
            a.norm_ffn   = vk.create_buffer(S * cfg.dim * 4);
            a.inv_rms_ffn= vk.create_buffer(S * 4);
            a.gate       = vk.create_buffer(S * cfg.hidden_dim * 4);
            a.up         = vk.create_buffer(S * cfg.hidden_dim * 4);
            a.ffn_act    = vk.create_buffer(S * cfg.hidden_dim * 4);
        }
        x_final       = vk.create_buffer(S * cfg.dim * 4);
        norm_final    = vk.create_buffer(S * cfg.dim * 4);
        inv_rms_final = vk.create_buffer(S * 4);

        d_toks    = vk.create_buffer(S * 4);
        d_targets = vk.create_buffer(S * 4);
        d_losses  = vk.create_buffer(S * 4);
        d_logits  = vk.create_buffer(S * cfg.vocab_size * 4);
        d_dlogits = vk.create_buffer(S * cfg.vocab_size * 4);
        d_dx      = vk.create_buffer(S * cfg.dim * 4);
        d_dnorm   = vk.create_buffer(S * cfg.dim * 4);
        d_dq      = vk.create_buffer(S * cfg.dim * 4);
        d_dk      = vk.create_buffer(S * cfg.kv_dim * 4);
        d_dv      = vk.create_buffer(S * cfg.kv_dim * 4);
        d_dattn   = vk.create_buffer(S * cfg.dim * 4);
        d_ds      = vk.create_buffer(size_t(cfg.n_heads) * S * S * 4);
        d_dgate   = vk.create_buffer(S * cfg.hidden_dim * 4);
        d_dup     = vk.create_buffer(S * cfg.hidden_dim * 4);
        d_dffn    = vk.create_buffer(S * cfg.hidden_dim * 4);
        d_lora_h  = vk.create_buffer(S * tcfg.rank * 4);
        d_lora_dh = vk.create_buffer(S * tcfg.rank * 4);
        d_dummy_kv= vk.create_buffer(64);
    }

    void init_lora_params() {
        std::mt19937 rng(tcfg.seed);
        lora.resize(cfg.n_layers);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            for (int p = 0; p < 7; ++p) {
                if (!(tcfg.target_mask & (1u << p))) continue;
                auto [out_d, in_d] = proj_dims(p);
                auto& lp = lora[l][p];
                lp.active = true;
                lp.in_d = in_d;
                lp.out_d = out_d;

                std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(float(in_d)));
                std::vector<float> hA(size_t(tcfg.rank) * in_d);
                for (float& x : hA) x = dist(rng);
                std::vector<float> hB(size_t(out_d) * tcfg.rank, 0.0f);
                std::vector<float> zA(hA.size(), 0.0f), zB(hB.size(), 0.0f);

                lp.A  = vk.create_buffer(hA.size() * 4); vk.upload(lp.A,  hA.data(), hA.size() * 4);
                lp.B  = vk.create_buffer(hB.size() * 4); vk.upload(lp.B,  hB.data(), hB.size() * 4);
                lp.gA = vk.create_buffer(hA.size() * 4); vk.upload(lp.gA, zA.data(), zA.size() * 4);
                lp.gB = vk.create_buffer(hB.size() * 4); vk.upload(lp.gB, zB.data(), zB.size() * 4);
                lp.mA = vk.create_buffer(hA.size() * 4); vk.upload(lp.mA, zA.data(), zA.size() * 4);
                lp.vA = vk.create_buffer(hA.size() * 4); vk.upload(lp.vA, zA.data(), zA.size() * 4);
                lp.mB = vk.create_buffer(hB.size() * 4); vk.upload(lp.mB, zB.data(), zB.size() * 4);
                lp.vB = vk.create_buffer(hB.size() * 4); vk.upload(lp.vB, zB.data(), zB.size() * 4);
            }
        }
    }
};

} // namespace rforge
