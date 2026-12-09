#pragma once

#include "common.hpp"
#include "vk_backend.hpp"
#include "cl_asm_backend.hpp"
#include "tokenizer.hpp"

namespace rforge {

enum class QuantMode { Q4, FP16 };
enum class BackendMode { Hybrid, Asm, Vulkan };

// Multi-layer LoRA weights for all transformer layers (up to 7 projections per layer):
//   0: q_proj, 1: k_proj, 2: v_proj, 3: o_proj, 4: gate_proj, 5: up_proj, 6: down_proj
struct LoraLayerHost {
    std::array<std::vector<float>, 7> A; // [rank, in_dim]
    std::array<std::vector<float>, 7> B; // [out_dim, rank]
    std::array<bool, 7> active{};
};

struct LoraWeightsHost {
    uint32_t n_layers = 0;
    uint32_t dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t kv_dim = 0;
    uint32_t rank = 0;
    float alpha = 16.0f;
    uint32_t target_mask = 0x7Fu; // bitmask of projections 0..6
    std::vector<LoraLayerHost> layers;

    float scale() const { return (rank > 0) ? (alpha / float(rank)) : 0.0f; }

    static constexpr uint32_t MAGIC = 0x41524F4Cu; // "LORA"

    void save(const fs::path& path) const {
        fs::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot write LoRA file: " + path.string());
        uint32_t magic = MAGIC, ver = 1;
        out.write(reinterpret_cast<const char*>(&magic), 4);
        out.write(reinterpret_cast<const char*>(&ver), 4);
        out.write(reinterpret_cast<const char*>(&n_layers), 4);
        out.write(reinterpret_cast<const char*>(&dim), 4);
        out.write(reinterpret_cast<const char*>(&hidden_dim), 4);
        out.write(reinterpret_cast<const char*>(&kv_dim), 4);
        out.write(reinterpret_cast<const char*>(&rank), 4);
        out.write(reinterpret_cast<const char*>(&alpha), 4);
        out.write(reinterpret_cast<const char*>(&target_mask), 4);
        for (uint32_t l = 0; l < n_layers; ++l) {
            for (int p = 0; p < 7; ++p) {
                if (!(target_mask & (1u << p))) continue;
                out.write(reinterpret_cast<const char*>(layers[l].A[p].data()), layers[l].A[p].size() * 4);
                out.write(reinterpret_cast<const char*>(layers[l].B[p].data()), layers[l].B[p].size() * 4);
            }
        }
    }

    static LoraWeightsHost load(const fs::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open LoRA file: " + path.string());
        uint32_t magic = 0, ver = 0;
        LoraWeightsHost w;
        in.read(reinterpret_cast<char*>(&magic), 4);
        in.read(reinterpret_cast<char*>(&ver), 4);
        if (magic != MAGIC || ver != 1) throw std::runtime_error("Invalid .rflora file header");
        in.read(reinterpret_cast<char*>(&w.n_layers), 4);
        in.read(reinterpret_cast<char*>(&w.dim), 4);
        in.read(reinterpret_cast<char*>(&w.hidden_dim), 4);
        in.read(reinterpret_cast<char*>(&w.kv_dim), 4);
        in.read(reinterpret_cast<char*>(&w.rank), 4);
        in.read(reinterpret_cast<char*>(&w.alpha), 4);
        in.read(reinterpret_cast<char*>(&w.target_mask), 4);
        w.layers.resize(w.n_layers);
        auto dims = [&](int p) -> std::pair<uint32_t, uint32_t> {
            switch (p) {
                case 0: return {w.dim, w.dim};
                case 1: case 2: return {w.kv_dim, w.dim};
                case 3: return {w.dim, w.dim};
                case 4: case 5: return {w.hidden_dim, w.dim};
                case 6: return {w.dim, w.hidden_dim};
                default: return {0, 0};
            }
        };
        for (uint32_t l = 0; l < w.n_layers; ++l) {
            for (int p = 0; p < 7; ++p) {
                if (!(w.target_mask & (1u << p))) continue;
                auto [out_d, in_d] = dims(p);
                w.layers[l].active[p] = true;
                w.layers[l].A[p].resize(size_t(w.rank) * in_d);
                w.layers[l].B[p].resize(size_t(out_d) * w.rank);
                in.read(reinterpret_cast<char*>(w.layers[l].A[p].data()), w.layers[l].A[p].size() * 4);
                in.read(reinterpret_cast<char*>(w.layers[l].B[p].data()), w.layers[l].B[p].size() * 4);
            }
        }
        return w;
    }
};

// Reorder rows of a [heads * head_dim, cols] matrix from HF split-half to adjacent-pair RoPE order
template <typename T>
inline std::vector<T> pair_rope_rows(const T* src, uint32_t heads, uint32_t head_dim, uint32_t cols) {
    uint32_t half_hd = head_dim / 2;
    std::vector<T> dst(size_t(heads) * head_dim * cols);
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t j = 0; j < half_hd; ++j) {
            const T* r0 = src + (size_t(h) * head_dim + j) * cols;
            const T* r1 = src + (size_t(h) * head_dim + j + half_hd) * cols;
            T* d0 = dst.data() + (size_t(h) * head_dim + 2 * j) * cols;
            T* d1 = dst.data() + (size_t(h) * head_dim + 2 * j + 1) * cols;
            std::memcpy(d0, r0, size_t(cols) * sizeof(T));
            std::memcpy(d1, r1, size_t(cols) * sizeof(T));
        }
    }
    return dst;
}

class ForgeEngine {
public:
    fs::path root_dir;
    fs::path model_dir;
    ModelConfig cfg;
    uint32_t max_seq = 2048;
    QuantMode quant = QuantMode::Q4;
    BackendMode backend = BackendMode::Hybrid;

    std::unique_ptr<VulkanBackend> vk;
    std::unique_ptr<OpenCLAsmBackend> cl;

    // ---- Vulkan Pipelines ----
    VkPipe p_wmma_nt{}, p_wmma_nn{}, p_wmma_tn{};
    VkPipe p_embed{}, p_rmsnorm{}, p_head_rms{}, p_rope_kv{}, p_attn{}, p_swiglu{}, p_add{}, p_add_bias{}, p_lora_gemm{};

    // ---- Vulkan Weights (FP16 for WMMA prefill & LoRA training) ----
    struct VkLayerW {
        VkBuf w_q{}, w_k{}, w_v{}, w_o{}, w_gate{}, w_up{}, w_down{};
        VkBuf b_q{}, b_k{}, b_v{};
        VkBuf q_norm{}, k_norm{};
    };
    bool has_qkv_bias = false;
    bool has_qk_norm = false;
    VkBuf vk_embed{}, vk_lm_head{}, vk_rms_att{}, vk_rms_ffn{}, vk_rms_final{};
    std::vector<VkLayerW> vk_layers;
    VkBuf vk_k_cache{}, vk_v_cache{};

    // ---- Vulkan Prefill Scratch Buffers (up to max_seq tokens) ----
    VkBuf vk_toks{}, vk_x{}, vk_norm{}, vk_q{}, vk_k{}, vk_v{}, vk_attn_out{}, vk_upd{};
    VkBuf vk_gate{}, vk_up{}, vk_ffn_act{}, vk_logits{}, vk_rms_tmp{}, vk_prob_dummy{}, vk_lora_tmp{};

    // ---- OpenCL Hand-Assembled gfx1201 ISA + Support Kernels ----
    cl_program cl_asm_prog = nullptr;
    cl_program cl_sup_prog = nullptr;
    cl_kernel k_matvec_fp16_asm = nullptr;
    cl_kernel k_matvec_q4_asm = nullptr;
    cl_kernel k_embed = nullptr;
    cl_kernel k_rmsnorm = nullptr;
    cl_kernel k_head_rms = nullptr;
    cl_kernel k_rope_cache = nullptr;
    cl_kernel k_attn_fused = nullptr;
    cl_kernel k_add_res = nullptr;
    cl_kernel k_add_bias = nullptr;
    cl_kernel k_swiglu = nullptr;
    cl_kernel k_lora_down = nullptr;
    cl_kernel k_lora_up = nullptr;
    cl_kernel k_argmax = nullptr;

    struct ClWeight {
        cl_mem fp16 = nullptr;
        cl_mem q4_nib = nullptr;
        cl_mem q4_sc = nullptr;
        uint32_t rows = 0, cols = 0;
    };
    struct ClLayerW {
        ClWeight qkv, out, gate_up, down;
        cl_mem qkv_bias = nullptr;
        cl_mem q_norm = nullptr, k_norm = nullptr;
    };
    cl_mem cl_embed_f16 = nullptr;
    ClWeight cl_lm_head{};
    cl_mem cl_rms_att = nullptr, cl_rms_ffn = nullptr, cl_rms_final = nullptr;
    std::vector<ClLayerW> cl_layers;

    // ---- OpenCL Decode Activations & Persistent FP16 KV Cache ----
    cl_mem cl_x = nullptr, cl_hidden = nullptr, cl_qkv = nullptr, cl_attn = nullptr;
    cl_mem cl_upd = nullptr, cl_gate_up = nullptr, cl_scores = nullptr;
    cl_mem cl_k_cache = nullptr, cl_v_cache = nullptr;
    cl_mem cl_logits = nullptr, cl_argmax_out = nullptr, cl_lora_tmp = nullptr;

    // ---- Active Multi-Layer LoRA Buffers ----
    bool has_lora = false;
    uint32_t lora_rank = 0;
    float lora_scale = 0.0f;
    uint32_t lora_mask = 0;
    struct VkLoraLayer { std::array<VkBuf, 7> A{}, B{}; };
    struct ClLoraLayer { std::array<cl_mem, 7> A{}, B{}; };
    std::vector<VkLoraLayer> vk_lora;
    std::vector<ClLoraLayer> cl_lora;

    // ---- Persistent Conversation KV State ----
    uint32_t kv_pos = 0;
    uint32_t vk_kv_synced_pos = 0; // Lazy CL->VK sync: only syncs decoded tokens when a follow-up turn arrives!
    std::vector<float> last_hidden_vec; // L2-normalized residual vector for Memory Bank!

    ForgeEngine(const fs::path& root, const fs::path& model_path,
                QuantMode q = QuantMode::Q4, BackendMode b = BackendMode::Hybrid,
                uint32_t max_context = 2048, bool load_vk_weights = true, bool load_cl_weights = true,
                const LoraWeightsHost* merged_lora = nullptr)
        : root_dir(root), model_dir(model_path), max_seq(max_context), quant(q), backend(b)
    {
        SafeTensorsModel st(model_dir);
        cfg = st.cfg;
        if (max_seq > cfg.max_pos) max_seq = cfg.max_pos;
        has_qkv_bias = st.has_tensor("model.layers.0.self_attn.q_proj.bias");
        has_qk_norm  = st.has_tensor("model.layers.0.self_attn.q_norm.weight");
        last_hidden_vec.resize(cfg.dim, 0.0f);
        if (merged_lora) {
            lora_rank = merged_lora->rank;
            lora_scale = merged_lora->scale();
            lora_mask = merged_lora->target_mask;
        }

        bool need_vk = load_vk_weights || (backend != BackendMode::Asm);
        bool need_cl = load_cl_weights && (backend != BackendMode::Vulkan);

        if (need_vk) {
            vk = std::make_unique<VulkanBackend>();
            init_vk_pipelines();
            load_weights_vulkan(st, merged_lora);
            alloc_vk_scratch();
        }
        if (need_cl) {
            cl = std::make_unique<OpenCLAsmBackend>();
            init_cl_kernels();
            load_weights_opencl(st, merged_lora);
            alloc_cl_scratch();
        }
    }

    ~ForgeEngine() {
        clear_lora();
        if (vk) {
            auto free_b = [&](VkBuf& b) { vk->destroy_buffer(b); };
            if (vk_lm_head.buffer == vk_embed.buffer) vk_lm_head = {};
            free_b(vk_embed); free_b(vk_lm_head);
            free_b(vk_rms_att); free_b(vk_rms_ffn); free_b(vk_rms_final);
            for (auto& l : vk_layers) {
                free_b(l.w_q); free_b(l.w_k); free_b(l.w_v); free_b(l.w_o);
                free_b(l.w_gate); free_b(l.w_up); free_b(l.w_down);
                free_b(l.b_q); free_b(l.b_k); free_b(l.b_v);
                free_b(l.q_norm); free_b(l.k_norm);
            }
            free_b(vk_k_cache); free_b(vk_v_cache);
            free_b(vk_toks); free_b(vk_x); free_b(vk_norm); free_b(vk_q); free_b(vk_k); free_b(vk_v);
            free_b(vk_attn_out); free_b(vk_upd); free_b(vk_gate); free_b(vk_up); free_b(vk_ffn_act);
            free_b(vk_logits); free_b(vk_rms_tmp); free_b(vk_prob_dummy); free_b(vk_lora_tmp);
            vk->destroy_pipeline(p_wmma_nt); vk->destroy_pipeline(p_wmma_nn); vk->destroy_pipeline(p_wmma_tn);
            vk->destroy_pipeline(p_embed); vk->destroy_pipeline(p_rmsnorm); vk->destroy_pipeline(p_head_rms); vk->destroy_pipeline(p_rope_kv);
            vk->destroy_pipeline(p_attn); vk->destroy_pipeline(p_swiglu); vk->destroy_pipeline(p_add);
            vk->destroy_pipeline(p_add_bias); vk->destroy_pipeline(p_lora_gemm);
        }
        if (cl) {
            auto rel = [&](cl_mem& m) { if (m) { cl->fnReleaseMemObject(m); m = nullptr; } };
            auto relw = [&](ClWeight& w) { rel(w.fp16); rel(w.q4_nib); rel(w.q4_sc); };
            if (cl_lm_head.fp16 == cl_embed_f16) cl_lm_head.fp16 = nullptr;
            rel(cl_embed_f16);
            relw(cl_lm_head);
            rel(cl_rms_att); rel(cl_rms_ffn); rel(cl_rms_final);
            for (auto& l : cl_layers) { relw(l.qkv); relw(l.out); relw(l.gate_up); relw(l.down); rel(l.qkv_bias); rel(l.q_norm); rel(l.k_norm); }
            rel(cl_x); rel(cl_hidden); rel(cl_qkv); rel(cl_attn); rel(cl_upd); rel(cl_gate_up);
            rel(cl_scores); rel(cl_k_cache); rel(cl_v_cache); rel(cl_logits); rel(cl_argmax_out); rel(cl_lora_tmp);
            auto relk = [&](cl_kernel& k) { if (k) { cl->fnReleaseKernel(k); k = nullptr; } };
            relk(k_matvec_fp16_asm); relk(k_matvec_q4_asm); relk(k_embed); relk(k_rmsnorm); relk(k_head_rms);
            relk(k_rope_cache); relk(k_attn_fused); relk(k_add_res); relk(k_add_bias); relk(k_swiglu);
            relk(k_lora_down); relk(k_lora_up); relk(k_argmax);
            if (cl_asm_prog) cl->fnReleaseProgram(cl_asm_prog);
            if (cl_sup_prog) cl->fnReleaseProgram(cl_sup_prog);
        }
    }

    void reset_kv() { kv_pos = 0; vk_kv_synced_pos = 0; }

    void clear_lora() {
        if (vk) {
            for (auto& l : vk_lora)
                for (int p = 0; p < 7; ++p) { vk->destroy_buffer(l.A[p]); vk->destroy_buffer(l.B[p]); }
        }
        vk_lora.clear();
        if (cl) {
            for (auto& l : cl_lora)
                for (int p = 0; p < 7; ++p) {
                    if (l.A[p]) cl->fnReleaseMemObject(l.A[p]);
                    if (l.B[p]) cl->fnReleaseMemObject(l.B[p]);
                }
        }
        cl_lora.clear();
        has_lora = false;
        lora_rank = 0;
        lora_scale = 0.0f;
        lora_mask = 0;
    }

    void load_lora(const LoraWeightsHost& lw) {
        clear_lora();
        if (lw.n_layers != cfg.n_layers || lw.dim != cfg.dim || lw.hidden_dim != cfg.hidden_dim) {
            throw std::runtime_error("LoRA dimensions do not match loaded model");
        }
        has_lora = true;
        lora_rank = lw.rank;
        lora_scale = lw.scale();
        lora_mask = lw.target_mask;

        if (vk) {
            vk_lora.resize(cfg.n_layers);
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                for (int p = 0; p < 7; ++p) {
                    if (!(lora_mask & (1u << p))) continue;
                    vk_lora[l].A[p] = vk->create_buffer(lw.layers[l].A[p].size() * 4);
                    vk_lora[l].B[p] = vk->create_buffer(lw.layers[l].B[p].size() * 4);
                    vk->upload(vk_lora[l].A[p], lw.layers[l].A[p].data(), lw.layers[l].A[p].size() * 4);
                    vk->upload(vk_lora[l].B[p], lw.layers[l].B[p].data(), lw.layers[l].B[p].size() * 4);
                }
            }
        }
        if (cl) {
            cl_lora.resize(cfg.n_layers);
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                for (int p = 0; p < 7; ++p) {
                    if (!(lora_mask & (1u << p))) continue;
                    const auto& A = lw.layers[l].A[p];
                    std::vector<float> B = lw.layers[l].B[p];
                    // Match adjacent-pair RoPE row permutation for Q (p==0) and K (p==1) on OpenCL decode!
                    if (p == 0) B = pair_rope_rows(B.data(), cfg.n_heads, cfg.head_dim, lora_rank);
                    if (p == 1) B = pair_rope_rows(B.data(), cfg.n_kv_heads, cfg.head_dim, lora_rank);
                    cl_lora[l].A[p] = cl->alloc(A.size() * 4, CL_MEM_READ_ONLY);
                    cl_lora[l].B[p] = cl->alloc(B.size() * 4, CL_MEM_READ_ONLY);
                    cl->upload(cl_lora[l].A[p], A.data(), A.size() * 4);
                    cl->upload(cl_lora[l].B[p], B.data(), B.size() * 4);
                }
            }
        }
    }

    // ---- Vulkan 1.4 WMMA Batched Prefill (with persistent KV cache!) ----
    // Processes `tokens` starting at `kv_pos`, advances `kv_pos += tokens.size()`,
    // syncs newly written KV positions to OpenCL (in Hybrid mode), and returns
    // final-token logits + updates `last_hidden_vec`.
    std::vector<float> prefill_vk(const std::vector<int32_t>& tokens, bool sync_kv_to_cl = true,
                                  bool compute_all_logits = false, bool write_cache = true) {
        if (!vk) throw std::runtime_error("Vulkan backend not initialized");
        uint32_t S = uint32_t(tokens.size());
        if (S == 0) throw std::runtime_error("Empty prefill");
        uint32_t start_pos = write_cache ? kv_pos : 0;
        if (start_pos + S > max_seq) throw std::runtime_error("Prompt exceeds max_seq context window");

        vk->upload(vk_toks, tokens.data(), S * sizeof(int32_t));
        vk->reset_descriptors();
        vk->begin_cmd();

        auto wmma_nt = [&](const VkBuf& A, const VkBuf& B, const VkBuf& C, uint32_t M, uint32_t N, uint32_t K, float beta = 0.0f) {
            struct PC { uint32_t M, N, K; float alpha, beta; } pc{M, N, K, 1.0f, beta};
            auto ds = vk->make_set(p_wmma_nt, {A.buffer, B.buffer, C.buffer});
            vk->cmd_dispatch(p_wmma_nt, ds, &pc, (N + 63) / 64, (M + 63) / 64, 1);
            vk->cmd_barrier();
        };
        auto apply_lora_vk = [&](uint32_t layer, int p, const VkBuf& X, const VkBuf& Y, uint32_t M, uint32_t N, uint32_t K) {
            if (!has_lora || !(lora_mask & (1u << p))) return;
            struct PC { uint32_t M, N, K, mode; float alpha, beta; };
            // tmp[M, r] = X[M, K] @ A[r, K]^T
            PC pc1{M, lora_rank, K, 0u, 1.0f, 0.0f};
            auto ds1 = vk->make_set(p_lora_gemm, {X.buffer, vk_lora[layer].A[p].buffer, vk_lora_tmp.buffer});
            vk->cmd_dispatch(p_lora_gemm, ds1, &pc1, (lora_rank + 15) / 16, (M + 15) / 16, 1);
            vk->cmd_barrier();
            // Y[M, N] += scale * tmp[M, r] @ B[N, r]^T
            PC pc2{M, N, lora_rank, 0u, lora_scale, 1.0f};
            auto ds2 = vk->make_set(p_lora_gemm, {vk_lora_tmp.buffer, vk_lora[layer].B[p].buffer, Y.buffer});
            vk->cmd_dispatch(p_lora_gemm, ds2, &pc2, (N + 15) / 16, (M + 15) / 16, 1);
            vk->cmd_barrier();
        };

        // 1. Batched Embedding
        {
            struct PC { uint32_t seq, dim; } pc{S, cfg.dim};
            auto ds = vk->make_set(p_embed, {vk_toks.buffer, vk_embed.buffer, vk_x.buffer});
            vk->cmd_dispatch(p_embed, ds, &pc, (S * cfg.dim + 255) / 256);
            vk->cmd_barrier();
        }

        // 2. 24 Transformer Layers on RDNA 4 WMMA Matrix Cores!
        uint32_t kv_rep = cfg.n_heads / cfg.n_kv_heads;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            // RMSNorm (attn)
            {
                struct PC { uint32_t seq, dim, w_off; float eps; } pc{S, cfg.dim, l * cfg.dim, cfg.rms_eps};
                auto ds = vk->make_set(p_rmsnorm, {vk_x.buffer, vk_rms_att.buffer, vk_norm.buffer, vk_rms_tmp.buffer});
                vk->cmd_dispatch(p_rmsnorm, ds, &pc, S);
                vk->cmd_barrier();
            }
            // Q, K, V projections via WMMA + optional QKV bias (Qwen2) + LoRA
            wmma_nt(vk_norm, vk_layers[l].w_q, vk_q, S, cfg.q_dim, cfg.dim);
            if (has_qkv_bias) {
                struct PC { uint32_t seq, dim; } pc{S, cfg.q_dim};
                auto ds = vk->make_set(p_add_bias, {vk_q.buffer, vk_layers[l].b_q.buffer});
                vk->cmd_dispatch(p_add_bias, ds, &pc, (S * cfg.q_dim + 255) / 256);
                vk->cmd_barrier();
            }
            apply_lora_vk(l, 0, vk_norm, vk_q, S, cfg.q_dim, cfg.dim);
            wmma_nt(vk_norm, vk_layers[l].w_k, vk_k, S, cfg.kv_dim, cfg.dim);
            if (has_qkv_bias) {
                struct PC { uint32_t seq, dim; } pc{S, cfg.kv_dim};
                auto ds = vk->make_set(p_add_bias, {vk_k.buffer, vk_layers[l].b_k.buffer});
                vk->cmd_dispatch(p_add_bias, ds, &pc, (S * cfg.kv_dim + 255) / 256);
                vk->cmd_barrier();
            }
            apply_lora_vk(l, 1, vk_norm, vk_k, S, cfg.kv_dim, cfg.dim);
            wmma_nt(vk_norm, vk_layers[l].w_v, vk_v, S, cfg.kv_dim, cfg.dim);
            if (has_qkv_bias) {
                struct PC { uint32_t seq, dim; } pc{S, cfg.kv_dim};
                auto ds = vk->make_set(p_add_bias, {vk_v.buffer, vk_layers[l].b_v.buffer});
                vk->cmd_dispatch(p_add_bias, ds, &pc, (S * cfg.kv_dim + 255) / 256);
                vk->cmd_barrier();
            }
            apply_lora_vk(l, 2, vk_norm, vk_v, S, cfg.kv_dim, cfg.dim);

            // Optional Qwen3 per-head Q/K RMSNorm before RoPE
            if (has_qk_norm) {
                struct PC { uint32_t seq, heads, hd; float eps; };
                PC pc_q{S, cfg.n_heads, cfg.head_dim, cfg.rms_eps};
                auto dsq = vk->make_set(p_head_rms, {vk_q.buffer, vk_layers[l].q_norm.buffer});
                vk->cmd_dispatch(p_head_rms, dsq, &pc_q, S * cfg.n_heads);
                PC pc_k{S, cfg.n_kv_heads, cfg.head_dim, cfg.rms_eps};
                auto dsk = vk->make_set(p_head_rms, {vk_k.buffer, vk_layers[l].k_norm.buffer});
                vk->cmd_dispatch(p_head_rms, dsk, &pc_k, S * cfg.n_kv_heads);
                vk->cmd_barrier();
            }

            // Split-half RoPE + write persistent FP16 KV cache
            {
                struct PC {
                    uint32_t seq, pos_off, dim, kv_dim, head_dim, layer, max_s;
                    float theta, dir;
                    uint32_t write_c;
                } pc{S, start_pos, cfg.q_dim, cfg.kv_dim, cfg.head_dim, l, max_seq, cfg.rope_theta, 1.0f, write_cache ? 1u : 0u};
                auto ds = vk->make_set(p_rope_kv, {vk_q.buffer, vk_k.buffer, vk_v.buffer, vk_k_cache.buffer, vk_v_cache.buffer});
                vk->cmd_dispatch(p_rope_kv, ds, &pc, (S * (cfg.q_dim / 2) + 127) / 128);
                vk->cmd_barrier();
            }

            // Batched Causal Multi-Head Attention
            {
                struct PC {
                    uint32_t seq, pos_off, dim, kv_dim, head_dim, kv_rep, layer, max_s, use_c, save_p;
                } pc{S, start_pos, cfg.q_dim, cfg.kv_dim, cfg.head_dim, kv_rep, l, max_seq, write_cache ? 1u : 0u, 0u};
                auto ds = vk->make_set(p_attn, {vk_q.buffer, vk_k.buffer, vk_v.buffer, vk_k_cache.buffer, vk_v_cache.buffer, vk_attn_out.buffer, vk_prob_dummy.buffer});
                vk->cmd_dispatch(p_attn, ds, &pc, S, cfg.n_heads, 1);
                vk->cmd_barrier();
            }

            // Output projection + residual add
            wmma_nt(vk_attn_out, vk_layers[l].w_o, vk_upd, S, cfg.dim, cfg.q_dim);
            apply_lora_vk(l, 3, vk_attn_out, vk_upd, S, cfg.dim, cfg.q_dim);
            {
                struct PC { uint32_t count; } pc{S * cfg.dim};
                auto ds = vk->make_set(p_add, {vk_x.buffer, vk_upd.buffer});
                vk->cmd_dispatch(p_add, ds, &pc, (S * cfg.dim + 255) / 256);
                vk->cmd_barrier();
            }

            // RMSNorm (FFN)
            {
                struct PC { uint32_t seq, dim, w_off; float eps; } pc{S, cfg.dim, l * cfg.dim, cfg.rms_eps};
                auto ds = vk->make_set(p_rmsnorm, {vk_x.buffer, vk_rms_ffn.buffer, vk_norm.buffer, vk_rms_tmp.buffer});
                vk->cmd_dispatch(p_rmsnorm, ds, &pc, S);
                vk->cmd_barrier();
            }

            // Gate + Up projections via WMMA + LoRA
            wmma_nt(vk_norm, vk_layers[l].w_gate, vk_gate, S, cfg.hidden_dim, cfg.dim);
            apply_lora_vk(l, 4, vk_norm, vk_gate, S, cfg.hidden_dim, cfg.dim);
            wmma_nt(vk_norm, vk_layers[l].w_up, vk_up, S, cfg.hidden_dim, cfg.dim);
            apply_lora_vk(l, 5, vk_norm, vk_up, S, cfg.hidden_dim, cfg.dim);

            // SwiGLU
            {
                struct PC { uint32_t count; } pc{S * cfg.hidden_dim};
                auto ds = vk->make_set(p_swiglu, {vk_gate.buffer, vk_up.buffer, vk_ffn_act.buffer});
                vk->cmd_dispatch(p_swiglu, ds, &pc, (S * cfg.hidden_dim + 255) / 256);
                vk->cmd_barrier();
            }

            // Down projection + residual add
            wmma_nt(vk_ffn_act, vk_layers[l].w_down, vk_upd, S, cfg.dim, cfg.hidden_dim);
            apply_lora_vk(l, 6, vk_ffn_act, vk_upd, S, cfg.dim, cfg.hidden_dim);
            {
                struct PC { uint32_t count; } pc{S * cfg.dim};
                auto ds = vk->make_set(p_add, {vk_x.buffer, vk_upd.buffer});
                vk->cmd_dispatch(p_add, ds, &pc, (S * cfg.dim + 255) / 256);
                vk->cmd_barrier();
            }
        }

        // 3. Final RMSNorm
        {
            struct PC { uint32_t seq, dim, w_off; float eps; } pc{S, cfg.dim, 0u, cfg.rms_eps};
            auto ds = vk->make_set(p_rmsnorm, {vk_x.buffer, vk_rms_final.buffer, vk_norm.buffer, vk_rms_tmp.buffer});
            vk->cmd_dispatch(p_rmsnorm, ds, &pc, S);
            vk->cmd_barrier();
        }

        // 4. Classifier logits (either all S positions for parity verification, or only final token for chat!)
        if (compute_all_logits) {
            wmma_nt(vk_norm, vk_lm_head, vk_logits, S, cfg.vocab_size, cfg.dim);
        } else {
            // Copy last token's hidden state to vk_upd[0..dim] and compute 1-row logits via WMMA
            VkBufferCopy copy{VkDeviceSize(S - 1) * cfg.dim * 4, 0, VkDeviceSize(cfg.dim) * 4};
            vk->pfnCmdCopyBuffer(vk->cmd, vk_norm.buffer, vk_upd.buffer, 1, &copy);
            vk->cmd_barrier();
            wmma_nt(vk_upd, vk_lm_head, vk_logits, 1, cfg.vocab_size, cfg.dim);
        }
        vk->submit_and_wait();

        // Capture mean-pooled L2-normalized hidden state for Memory Bank!
        {
            std::vector<float> all_h(size_t(S) * cfg.dim);
            vk->download(vk_norm, all_h.data(), all_h.size() * 4);
            std::fill(last_hidden_vec.begin(), last_hidden_vec.end(), 0.0f);
            for (uint32_t t = 0; t < S; ++t)
                for (uint32_t d = 0; d < cfg.dim; ++d)
                    last_hidden_vec[d] += all_h[size_t(t) * cfg.dim + d];
            double norm = 0.0;
            for (float v : last_hidden_vec) norm += double(v) * double(v);
            float inv = (norm > 1e-12) ? float(1.0 / std::sqrt(norm)) : 0.0f;
            for (float& v : last_hidden_vec) v *= inv;
        }

        // Sync ONLY the newly written [start_pos .. start_pos + S) KV cache slices to OpenCL decode engine!
        if (write_cache) {
            if (sync_kv_to_cl && cl) {
                sync_vk_kv_to_cl(start_pos, S);
            }
            kv_pos = start_pos + S;
            vk_kv_synced_pos = kv_pos;
        }

        std::vector<float> out(compute_all_logits ? size_t(S) * cfg.vocab_size : cfg.vocab_size);
        vk->download(vk_logits, out.data(), out.size() * 4);
        return out;
    }

    // Native model-internal embedding extraction (zero external embedding model!)
    std::vector<float> extract_embedding(const std::vector<int32_t>& tokens) {
        if (!vk) throw std::runtime_error("Embedding extraction requires Vulkan backend");
        prefill_vk(tokens, /*sync_kv_to_cl=*/false, /*compute_all_logits=*/false, /*write_cache=*/false);
        return last_hidden_vec;
    }

    // ---- Hand-Assembled gfx1201 RDNA 4 ISA Single-Token Decode ----
    // Executes one token through all 24 layers using matvec_q4_asm or matvec_fp16_asm.
    // If out_logits != nullptr, reads back all vocab logits; otherwise runs GPU argmax (4-byte readback!).
    int32_t decode_step_asm(int32_t token, uint32_t pos, std::vector<float>* out_logits = nullptr,
                            bool compute_logits = true) {
        if (!cl) throw std::runtime_error("OpenCL ASM backend not initialized");
        cl_int dim = int(cfg.dim), q_dim = int(cfg.q_dim), hdim = int(cfg.hidden_dim), kv_dim = int(cfg.kv_dim);
        cl_int head_dim = int(cfg.head_dim), kv_rep = int(cfg.n_heads / cfg.n_kv_heads);
        cl_int seq_len = int(max_seq), count = int(pos + 1), tok = token, zero = 0;

        auto matvec = [&](cl_mem out, const ClWeight& w, cl_mem in) {
            cl_int cols = int(w.cols);
            if (quant == QuantMode::Q4) {
                cl->set_arg(k_matvec_q4_asm, 0, out);
                cl->set_arg(k_matvec_q4_asm, 1, w.q4_nib);
                cl->set_arg(k_matvec_q4_asm, 2, w.q4_sc);
                cl->set_arg(k_matvec_q4_asm, 3, in);
                cl->set_arg(k_matvec_q4_asm, 4, cols);
                cl->dispatch_1d(k_matvec_q4_asm, size_t(w.rows / 4) * 32, 32);
            } else {
                cl->set_arg(k_matvec_fp16_asm, 0, out);
                cl->set_arg(k_matvec_fp16_asm, 1, w.fp16);
                cl->set_arg(k_matvec_fp16_asm, 2, in);
                cl->set_arg(k_matvec_fp16_asm, 3, cols);
                cl->dispatch_1d(k_matvec_fp16_asm, size_t(w.rows / 2) * 32, 32);
            }
        };

        auto apply_lora_cl = [&](uint32_t layer, int p, cl_mem in_x, cl_mem out_y, int in_d, int out_d, int out_off) {
            if (!has_lora || !(lora_mask & (1u << p))) return;
            cl_int r = int(lora_rank);
            cl->set_arg(k_lora_down, 0, cl_lora_tmp);
            cl->set_arg(k_lora_down, 1, cl_lora[layer].A[p]);
            cl->set_arg(k_lora_down, 2, in_x);
            cl->set_arg(k_lora_down, 3, in_d);
            cl->set_arg(k_lora_down, 4, r);
            cl->dispatch_1d(k_lora_down, size_t(lora_rank));

            cl->set_arg(k_lora_up, 0, out_y);
            cl->set_arg(k_lora_up, 1, cl_lora[layer].B[p]);
            cl->set_arg(k_lora_up, 2, cl_lora_tmp);
            cl->set_arg(k_lora_up, 3, out_d);
            cl->set_arg(k_lora_up, 4, out_off);
            cl->set_arg(k_lora_up, 5, r);
            cl->set_arg(k_lora_up, 6, lora_scale);
            cl->dispatch_1d(k_lora_up, size_t(out_d));
        };

        // 1. Embedding
        cl->set_arg(k_embed, 0, cl_x);
        cl->set_arg(k_embed, 1, cl_embed_f16);
        cl->set_arg(k_embed, 2, tok);
        cl->set_arg(k_embed, 3, dim);
        cl->dispatch_1d(k_embed, cfg.dim);

        // 2. 24 Transformer layers on hand-assembled gfx1201 ISA!
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            cl_int l_i = int(l);
            cl_int off = int(l * cfg.dim);
            // RMSNorm (attn)
            cl->set_arg(k_rmsnorm, 0, cl_hidden);
            cl->set_arg(k_rmsnorm, 1, cl_x);
            cl->set_arg(k_rmsnorm, 2, cl_rms_att);
            cl->set_arg(k_rmsnorm, 3, dim);
            cl->set_arg(k_rmsnorm, 4, off);
            cl->set_arg(k_rmsnorm, 5, cfg.rms_eps);
            cl->dispatch_1d(k_rmsnorm, 128, 128);

            // Fused QKV matvec + optional QKV bias (Qwen2) + optional LoRA (q=0, k=1, v=2)
            matvec(cl_qkv, cl_layers[l].qkv, cl_hidden);
            if (has_qkv_bias) {
                cl_int qkv_dim = q_dim + 2 * kv_dim;
                cl->set_arg(k_add_bias, 0, cl_qkv);
                cl->set_arg(k_add_bias, 1, cl_layers[l].qkv_bias);
                cl->set_arg(k_add_bias, 2, qkv_dim);
                cl->dispatch_1d(k_add_bias, size_t(qkv_dim));
            }
            apply_lora_cl(l, 0, cl_hidden, cl_qkv, dim, q_dim, 0);
            apply_lora_cl(l, 1, cl_hidden, cl_qkv, dim, kv_dim, q_dim);
            apply_lora_cl(l, 2, cl_hidden, cl_qkv, dim, kv_dim, q_dim + kv_dim);

            // Optional Qwen3 per-head Q/K RMSNorm before RoPE
            if (has_qk_norm) {
                cl->set_arg(k_head_rms, 0, cl_qkv);
                cl->set_arg(k_head_rms, 1, zero);
                cl->set_arg(k_head_rms, 2, cl_layers[l].q_norm);
                cl->set_arg(k_head_rms, 3, head_dim);
                cl->set_arg(k_head_rms, 4, cfg.rms_eps);
                cl->dispatch_1d(k_head_rms, size_t(cfg.n_heads) * 64, 64);

                cl->set_arg(k_head_rms, 0, cl_qkv);
                cl->set_arg(k_head_rms, 1, q_dim);
                cl->set_arg(k_head_rms, 2, cl_layers[l].k_norm);
                cl->set_arg(k_head_rms, 3, head_dim);
                cl->set_arg(k_head_rms, 4, cfg.rms_eps);
                cl->dispatch_1d(k_head_rms, size_t(cfg.n_kv_heads) * 64, 64);
            }

            // RoPE + FP16 KV Cache
            cl_int pos_i = int(pos);
            cl->set_arg(k_rope_cache, 0, cl_qkv);
            cl->set_arg(k_rope_cache, 1, cl_k_cache);
            cl->set_arg(k_rope_cache, 2, cl_v_cache);
            cl->set_arg(k_rope_cache, 3, q_dim);
            cl->set_arg(k_rope_cache, 4, kv_dim);
            cl->set_arg(k_rope_cache, 5, head_dim);
            cl->set_arg(k_rope_cache, 6, l_i);
            cl->set_arg(k_rope_cache, 7, pos_i);
            cl->set_arg(k_rope_cache, 8, seq_len);
            cl->set_arg(k_rope_cache, 9, cfg.rope_theta);
            cl->dispatch_1d(k_rope_cache, cfg.q_dim / 2);

            // Fused single-launch multi-head attention
            cl->set_arg(k_attn_fused, 0, cl_attn);
            cl->set_arg(k_attn_fused, 1, cl_qkv);
            cl->set_arg(k_attn_fused, 2, cl_k_cache);
            cl->set_arg(k_attn_fused, 3, cl_v_cache);
            cl->set_arg(k_attn_fused, 4, cl_scores);
            cl->set_arg(k_attn_fused, 5, head_dim);
            cl->set_arg(k_attn_fused, 6, kv_dim);
            cl->set_arg(k_attn_fused, 7, kv_rep);
            cl->set_arg(k_attn_fused, 8, l_i);
            cl->set_arg(k_attn_fused, 9, count);
            cl->set_arg(k_attn_fused, 10, seq_len);
            cl->dispatch_1d(k_attn_fused, size_t(cfg.n_heads) * 128, 128);

            // O projection + LoRA + residual
            matvec(cl_upd, cl_layers[l].out, cl_attn);
            apply_lora_cl(l, 3, cl_attn, cl_upd, q_dim, dim, 0);
            cl->set_arg(k_add_res, 0, cl_x);
            cl->set_arg(k_add_res, 1, cl_upd);
            cl->set_arg(k_add_res, 2, dim);
            cl->dispatch_1d(k_add_res, cfg.dim);

            // RMSNorm (FFN)
            cl->set_arg(k_rmsnorm, 0, cl_hidden);
            cl->set_arg(k_rmsnorm, 1, cl_x);
            cl->set_arg(k_rmsnorm, 2, cl_rms_ffn);
            cl->set_arg(k_rmsnorm, 3, dim);
            cl->set_arg(k_rmsnorm, 4, off);
            cl->set_arg(k_rmsnorm, 5, cfg.rms_eps);
            cl->dispatch_1d(k_rmsnorm, 128, 128);

            // Fused Gate+Up matvec + LoRA (gate=4, up=5) + SwiGLU
            matvec(cl_gate_up, cl_layers[l].gate_up, cl_hidden);
            apply_lora_cl(l, 4, cl_hidden, cl_gate_up, dim, hdim, 0);
            apply_lora_cl(l, 5, cl_hidden, cl_gate_up, dim, hdim, hdim);
            cl->set_arg(k_swiglu, 0, cl_gate_up);
            cl->set_arg(k_swiglu, 1, hdim);
            cl->dispatch_1d(k_swiglu, cfg.hidden_dim);

            // Down projection + LoRA (down=6) + residual
            matvec(cl_upd, cl_layers[l].down, cl_gate_up);
            apply_lora_cl(l, 6, cl_gate_up, cl_upd, hdim, dim, 0);
            cl->set_arg(k_add_res, 0, cl_x);
            cl->set_arg(k_add_res, 1, cl_upd);
            cl->set_arg(k_add_res, 2, dim);
            cl->dispatch_1d(k_add_res, cfg.dim);
        }

        if (!compute_logits) {
            return -1; // Skip lm_head during ASM-only prefill tokens!
        }

        // 3. Final RMSNorm + LM Head
        cl->set_arg(k_rmsnorm, 0, cl_hidden);
        cl->set_arg(k_rmsnorm, 1, cl_x);
        cl->set_arg(k_rmsnorm, 2, cl_rms_final);
        cl->set_arg(k_rmsnorm, 3, dim);
        cl->set_arg(k_rmsnorm, 4, zero);
        cl->set_arg(k_rmsnorm, 5, cfg.rms_eps);
        cl->dispatch_1d(k_rmsnorm, 128, 128);

        matvec(cl_logits, cl_lm_head, cl_hidden);

        if (out_logits) {
            out_logits->resize(cfg.vocab_size);
            cl->download(cl_logits, out_logits->data(), size_t(cfg.vocab_size) * 4);
            return int32_t(std::max_element(out_logits->begin(), out_logits->end()) - out_logits->begin());
        } else {
            // GPU argmax: reads back ONLY 4 bytes instead of 196 KB!
            cl_int vocab = int(cfg.vocab_size);
            cl->set_arg(k_argmax, 0, cl_logits);
            cl->set_arg(k_argmax, 1, cl_argmax_out);
            cl->set_arg(k_argmax, 2, vocab);
            cl->dispatch_1d(k_argmax, 128, 128);
            int32_t next_id = 0;
            cl->download(cl_argmax_out, &next_id, sizeof(int32_t));
            return next_id;
        }
    }

    // ---- Unified Generate (Hybrid WMMA Prefill + gfx1201 ASM Persistent-KV Decode!) ----
    struct GenStats {
        uint32_t prefill_tokens = 0;
        uint32_t decode_tokens = 0;
        double prefill_sec = 0.0;
        double decode_sec = 0.0;
    };

    std::vector<int32_t> generate_from_new_tokens(
        const std::vector<int32_t>& new_tokens,
        int32_t eos_id,
        uint32_t max_new,
        float temperature,
        uint64_t seed,
        GenStats* stats = nullptr,
        std::function<void(int32_t)> on_token = nullptr)
    {
        if (new_tokens.empty()) return {};
        if (kv_pos + new_tokens.size() >= max_seq) {
            throw std::runtime_error("Context window full (" + std::to_string(max_seq) + " tokens). Use /reset.");
        }

        // If a previous turn decoded tokens on OpenCL, lazily sync them into Vulkan KV before next prefill
        if (backend == BackendMode::Hybrid && kv_pos > vk_kv_synced_pos && vk && cl) {
            sync_cl_kv_to_vk(vk_kv_synced_pos, kv_pos - vk_kv_synced_pos);
            vk_kv_synced_pos = kv_pos;
        }

        double t0 = now_sec();
        std::vector<float> logits;
        int32_t next_tok = -1;

        if (backend == BackendMode::Hybrid || backend == BackendMode::Vulkan) {
            logits = prefill_vk(new_tokens, /*sync_kv_to_cl=*/(backend == BackendMode::Hybrid));
            next_tok = sample_logits(logits, temperature, seed);
        } else {
            // Pure ASM mode: skip lm_head on all prompt tokens except the last!
            for (size_t i = 0; i + 1 < new_tokens.size(); ++i) {
                decode_step_asm(new_tokens[i], kv_pos++, nullptr, /*compute_logits=*/false);
            }
            if (temperature == 0.0f) {
                next_tok = decode_step_asm(new_tokens.back(), kv_pos++, nullptr, true);
            } else {
                decode_step_asm(new_tokens.back(), kv_pos++, &logits, true);
                next_tok = sample_logits(logits, temperature, seed);
            }
        }
        double t1 = now_sec();

        std::vector<int32_t> out;
        uint32_t limit = std::min(max_new, max_seq - kv_pos);
        uint32_t decoded = 0;
        for (uint32_t step = 0; step < limit; ++step) {
            if (next_tok == eos_id) {
                // Keep persistent KV aligned with assistant turn end marker for next turn!
                break;
            }
            out.push_back(next_tok);
            if (on_token) on_token(next_tok);
            decoded++;
            if (step + 1 >= limit) {
                // Still advance KV for the last emitted token so multi-turn stays exact!
                if (backend == BackendMode::Vulkan) {
                    prefill_vk({next_tok}, false);
                } else {
                    decode_step_asm(next_tok, kv_pos++, nullptr, /*compute_logits=*/false);
                }
                break;
            }
            if (backend == BackendMode::Vulkan) {
                logits = prefill_vk({next_tok}, false);
                next_tok = sample_logits(logits, temperature, seed + step + 1);
            } else if (temperature == 0.0f) {
                next_tok = decode_step_asm(next_tok, kv_pos++, nullptr, true);
            } else {
                decode_step_asm(next_tok, kv_pos++, &logits, true);
                next_tok = sample_logits(logits, temperature, seed + step + 1);
            }
        }
        double t2 = now_sec();
        if (stats) {
            stats->prefill_tokens = uint32_t(new_tokens.size());
            stats->decode_tokens = decoded;
            stats->prefill_sec = t1 - t0;
            stats->decode_sec = t2 - t1;
        }
        return out;
    }

private:
    static int32_t sample_logits(const std::vector<float>& logits, float temperature, uint64_t seed) {
        if (temperature <= 0.0f) {
            return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        // Top-40 temperature sampling
        const int K = std::min<int>(40, int(logits.size()));
        std::vector<int32_t> idx(logits.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::nth_element(idx.begin(), idx.begin() + K, idx.end(),
                         [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        idx.resize(K);
        float maxv = -1e30f;
        for (int32_t i : idx) maxv = std::max(maxv, logits[i]);
        double sum = 0.0;
        std::vector<double> probs(K);
        for (int j = 0; j < K; ++j) {
            probs[j] = std::exp(double(logits[idx[j]] - maxv) / double(temperature));
            sum += probs[j];
        }
        // SplitMix64 PRNG
        uint64_t z = (seed + 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        double u = double((z ^ (z >> 31)) >> 11) * (1.0 / double(1ULL << 53));
        double acc = 0.0;
        for (int j = 0; j < K; ++j) {
            acc += probs[j] / sum;
            if (u <= acc) return idx[j];
        }
        return idx[0];
    }

    void sync_vk_kv_to_cl(uint32_t start_pos, uint32_t count) {
        size_t slice_bytes = size_t(count) * cfg.kv_dim * sizeof(uint16_t);
        std::vector<uint16_t> tmp(size_t(count) * cfg.kv_dim);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            size_t off = (size_t(l) * max_seq + start_pos) * cfg.kv_dim * sizeof(uint16_t);
            vk->download(vk_k_cache, tmp.data(), slice_bytes, off);
            cl->upload(cl_k_cache, tmp.data(), slice_bytes, off);
            vk->download(vk_v_cache, tmp.data(), slice_bytes, off);
            cl->upload(cl_v_cache, tmp.data(), slice_bytes, off);
        }
    }

    void sync_cl_kv_to_vk(uint32_t start_pos, uint32_t count) {
        size_t slice_bytes = size_t(count) * cfg.kv_dim * sizeof(uint16_t);
        std::vector<uint16_t> tmp(size_t(count) * cfg.kv_dim);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            size_t off = (size_t(l) * max_seq + start_pos) * cfg.kv_dim * sizeof(uint16_t);
            cl->download(cl_k_cache, tmp.data(), slice_bytes, off);
            vk->upload(vk_k_cache, tmp.data(), slice_bytes, off);
            cl->download(cl_v_cache, tmp.data(), slice_bytes, off);
            vk->upload(vk_v_cache, tmp.data(), slice_bytes, off);
        }
    }

    void init_vk_pipelines() {
        fs::path b = root_dir / "build";
        p_wmma_nt   = vk->create_pipeline(b / "wmma_gemm_nt.spv", 3, 20, 32);
        p_wmma_nn   = vk->create_pipeline(b / "wmma_gemm_nn.spv", 3, 20, 32);
        p_wmma_tn   = vk->create_pipeline(b / "wmma_gemm_tn.spv", 3, 20, 32);
        p_embed     = vk->create_pipeline(b / "embed_batched.spv", 3, 8);
        p_rmsnorm   = vk->create_pipeline(b / "rmsnorm_batched.spv", 4, 16);
        p_head_rms  = vk->create_pipeline(b / "head_rmsnorm_batched.spv", 2, 16);
        p_rope_kv   = vk->create_pipeline(b / "rope_kv_batched.spv", 5, 40);
        p_attn      = vk->create_pipeline(b / "attn_batched.spv", 7, 40);
        p_swiglu    = vk->create_pipeline(b / "swiglu_batched.spv", 3, 4);
        p_add       = vk->create_pipeline(b / "add_batched.spv", 2, 4);
        p_add_bias  = vk->create_pipeline(b / "add_bias_batched.spv", 2, 8);
        p_lora_gemm = vk->create_pipeline(b / "lora_small_gemm.spv", 3, 24);
    }

    // Multi-threaded weight-space LoRA merge: W_merged = W_bf16 + (alpha/r) * B @ A
    static std::vector<uint16_t> merge_bf16_lora(const uint16_t* base_bf16, uint32_t rows, uint32_t cols,
                                                 const LoraWeightsHost* lw, uint32_t layer, int proj) {
        std::vector<uint16_t> out(size_t(rows) * cols);
        if (!lw || !(lw->target_mask & (1u << proj))) {
            std::memcpy(out.data(), base_bf16, out.size() * 2);
            return out;
        }
        const uint32_t rank = lw->rank;
        const float sc = lw->scale();
        const float* A = lw->layers[layer].A[proj].data(); // [rank, cols]
        const float* B = lw->layers[layer].B[proj].data(); // [rows, rank]
        const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        auto work = [&](uint32_t r0, uint32_t r1) {
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* src_row = base_bf16 + size_t(r) * cols;
                uint16_t* dst_row = out.data() + size_t(r) * cols;
                const float* b_row = B + size_t(r) * rank;
                for (uint32_t c = 0; c < cols; ++c) {
                    float delta = 0.0f;
                    for (uint32_t k = 0; k < rank; ++k) delta += b_row[k] * A[size_t(k) * cols + c];
                    dst_row[c] = f32_to_bf16(bf16_to_f32(src_row[c]) + sc * delta);
                }
            }
        };
        std::vector<std::thread> pool;
        uint32_t chunk = (rows + nt - 1) / nt;
        for (unsigned t = 0; t < nt; ++t) {
            uint32_t r0 = t * chunk, r1 = std::min(rows, r0 + chunk);
            if (r0 < r1) pool.emplace_back(work, r0, r1);
        }
        for (auto& th : pool) th.join();
        return out;
    }

    void load_weights_vulkan(const SafeTensorsModel& st, const LoraWeightsHost* merged_lora = nullptr) {
        auto up_bf16 = [&](const uint16_t* src, size_t n) -> VkBuf {
            std::vector<uint16_t> f16(n);
            bf16_to_f16_vec(src, f16.data(), n);
            VkBuf b = vk->create_buffer(n * 2);
            vk->upload(b, f16.data(), n * 2);
            return b;
        };
        vk_embed = up_bf16(st.bf16_ptr("model.embed_tokens.weight", size_t(cfg.vocab_size) * cfg.dim),
                           size_t(cfg.vocab_size) * cfg.dim);
        if (cfg.tie_embeddings || !st.has_tensor("lm_head.weight")) {
            vk_lm_head = vk_embed;
        } else {
            vk_lm_head = up_bf16(st.bf16_ptr("lm_head.weight", size_t(cfg.vocab_size) * cfg.dim),
                                 size_t(cfg.vocab_size) * cfg.dim);
        }

        std::vector<uint16_t> att_n(size_t(cfg.n_layers) * cfg.dim);
        std::vector<uint16_t> ffn_n(size_t(cfg.n_layers) * cfg.dim);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            std::string pre = "model.layers." + std::to_string(l) + ".";
            bf16_to_f16_vec(st.bf16_ptr(pre + "input_layernorm.weight", cfg.dim), att_n.data() + size_t(l) * cfg.dim, cfg.dim);
            bf16_to_f16_vec(st.bf16_ptr(pre + "post_attention_layernorm.weight", cfg.dim), ffn_n.data() + size_t(l) * cfg.dim, cfg.dim);
        }
        vk_rms_att = vk->create_buffer(att_n.size() * 2); vk->upload(vk_rms_att, att_n.data(), att_n.size() * 2);
        vk_rms_ffn = vk->create_buffer(ffn_n.size() * 2); vk->upload(vk_rms_ffn, ffn_n.data(), ffn_n.size() * 2);
        vk_rms_final = up_bf16(st.bf16_ptr("model.norm.weight", cfg.dim), cfg.dim);

        vk_layers.resize(cfg.n_layers);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            std::string pre = "model.layers." + std::to_string(l) + ".";
            auto load_proj = [&](const std::string& name, uint32_t rows, uint32_t cols, int p_idx) {
                const uint16_t* raw = st.bf16_ptr(pre + name, size_t(rows) * cols);
                if (!merged_lora || !(merged_lora->target_mask & (1u << p_idx))) return up_bf16(raw, size_t(rows) * cols);
                auto merged = merge_bf16_lora(raw, rows, cols, merged_lora, l, p_idx);
                return up_bf16(merged.data(), merged.size());
            };
            vk_layers[l].w_q    = load_proj("self_attn.q_proj.weight", cfg.q_dim, cfg.dim, 0);
            vk_layers[l].w_k    = load_proj("self_attn.k_proj.weight", cfg.kv_dim, cfg.dim, 1);
            vk_layers[l].w_v    = load_proj("self_attn.v_proj.weight", cfg.kv_dim, cfg.dim, 2);
            vk_layers[l].w_o    = load_proj("self_attn.o_proj.weight", cfg.dim, cfg.q_dim, 3);
            vk_layers[l].w_gate = load_proj("mlp.gate_proj.weight", cfg.hidden_dim, cfg.dim, 4);
            vk_layers[l].w_up   = load_proj("mlp.up_proj.weight", cfg.hidden_dim, cfg.dim, 5);
            vk_layers[l].w_down = load_proj("mlp.down_proj.weight", cfg.dim, cfg.hidden_dim, 6);
            if (has_qkv_bias) {
                auto up_bias = [&](const std::string& name, uint32_t n) -> VkBuf {
                    const uint16_t* raw = st.bf16_ptr(pre + name, n);
                    std::vector<float> f32(n);
                    for (uint32_t i = 0; i < n; ++i) f32[i] = bf16_to_f32(raw[i]);
                    VkBuf b = vk->create_buffer(n * 4);
                    vk->upload(b, f32.data(), n * 4);
                    return b;
                };
                vk_layers[l].b_q = up_bias("self_attn.q_proj.bias", cfg.q_dim);
                vk_layers[l].b_k = up_bias("self_attn.k_proj.bias", cfg.kv_dim);
                vk_layers[l].b_v = up_bias("self_attn.v_proj.bias", cfg.kv_dim);
            }
            if (has_qk_norm) {
                vk_layers[l].q_norm = up_bf16(st.bf16_ptr(pre + "self_attn.q_norm.weight", cfg.head_dim), cfg.head_dim);
                vk_layers[l].k_norm = up_bf16(st.bf16_ptr(pre + "self_attn.k_norm.weight", cfg.head_dim), cfg.head_dim);
            }
        }
    }

    void alloc_vk_scratch() {
        size_t kv_bytes = size_t(cfg.n_layers) * max_seq * cfg.kv_dim * sizeof(uint16_t);
        vk_k_cache = vk->create_buffer(kv_bytes);
        vk_v_cache = vk->create_buffer(kv_bytes);
        vk_toks = vk->create_buffer(size_t(max_seq) * 4);
        vk_x = vk->create_buffer(size_t(max_seq) * cfg.dim * 4);
        vk_norm = vk->create_buffer(size_t(max_seq) * cfg.dim * 4);
        vk_q = vk->create_buffer(size_t(max_seq) * cfg.q_dim * 4);
        vk_k = vk->create_buffer(size_t(max_seq) * cfg.kv_dim * 4);
        vk_v = vk->create_buffer(size_t(max_seq) * cfg.kv_dim * 4);
        vk_attn_out = vk->create_buffer(size_t(max_seq) * cfg.q_dim * 4);
        vk_upd = vk->create_buffer(size_t(max_seq) * cfg.dim * 4);
        vk_gate = vk->create_buffer(size_t(max_seq) * cfg.hidden_dim * 4);
        vk_up = vk->create_buffer(size_t(max_seq) * cfg.hidden_dim * 4);
        vk_ffn_act = vk->create_buffer(size_t(max_seq) * cfg.hidden_dim * 4);
        // Reserve logits buffer for up to 16 tokens simultaneously (used by verify_smol & single-token prefill)
        vk_logits = vk->create_buffer(size_t(16) * cfg.vocab_size * 4);
        vk_rms_tmp = vk->create_buffer(size_t(max_seq) * 4);
        vk_prob_dummy = vk->create_buffer(64);
        vk_lora_tmp = vk->create_buffer(size_t(max_seq) * 64 * 4);
    }

    void init_cl_kernels() {
        cl_asm_prog = cl->load_elf_binary(root_dir / "build" / "gfx1201_kernels.elf");
        k_matvec_fp16_asm = cl->make_kernel(cl_asm_prog, "matvec_fp16_asm");
        k_matvec_q4_asm   = cl->make_kernel(cl_asm_prog, "matvec_q4_asm");

        cl_sup_prog = cl->build_source(root_dir / "asm" / "decode_kernels.cl", "-cl-std=CL1.2");
        k_embed      = cl->make_kernel(cl_sup_prog, "embed_fp16");
        k_rmsnorm    = cl->make_kernel(cl_sup_prog, "rmsnorm_fp16");
        k_head_rms   = cl->make_kernel(cl_sup_prog, "head_rmsnorm_fp16");
        k_rope_cache = cl->make_kernel(cl_sup_prog, "rope_and_cache_f16");
        k_attn_fused = cl->make_kernel(cl_sup_prog, "attention_fused_f16");
        k_add_res    = cl->make_kernel(cl_sup_prog, "add_residual");
        k_add_bias   = cl->make_kernel(cl_sup_prog, "add_bias");
        k_swiglu     = cl->make_kernel(cl_sup_prog, "swiglu");
        k_lora_down  = cl->make_kernel(cl_sup_prog, "lora_down");
        k_lora_up    = cl->make_kernel(cl_sup_prog, "lora_up_add");
        k_argmax     = cl->make_kernel(cl_sup_prog, "argmax_f32");
    }

    ClWeight upload_cl_weight(const uint16_t* bf16_data, uint32_t rows, uint32_t cols) {
        ClWeight w{};
        w.rows = rows;
        w.cols = cols;
        if (quant == QuantMode::Q4) {
            auto q4 = quantize_bf16_to_q4(bf16_data, rows, cols);
            w.q4_nib = cl->alloc(q4.nibbles.size() * 4, CL_MEM_READ_ONLY);
            w.q4_sc  = cl->alloc(q4.scales.size() * 2, CL_MEM_READ_ONLY);
            cl->upload(w.q4_nib, q4.nibbles.data(), q4.nibbles.size() * 4);
            cl->upload(w.q4_sc,  q4.scales.data(),  q4.scales.size() * 2);
        } else {
            std::vector<uint16_t> f16(size_t(rows) * cols);
            bf16_to_f16_vec(bf16_data, f16.data(), f16.size());
            w.fp16 = cl->alloc(f16.size() * 2, CL_MEM_READ_ONLY);
            cl->upload(w.fp16, f16.data(), f16.size() * 2);
        }
        return w;
    }

    void load_weights_opencl(const SafeTensorsModel& st, const LoraWeightsHost* merged_lora = nullptr) {
        const uint16_t* emb_bf16 = st.bf16_ptr("model.embed_tokens.weight", size_t(cfg.vocab_size) * cfg.dim);
        {
            std::vector<uint16_t> f16(size_t(cfg.vocab_size) * cfg.dim);
            bf16_to_f16_vec(emb_bf16, f16.data(), f16.size());
            cl_embed_f16 = cl->alloc(f16.size() * 2, CL_MEM_READ_ONLY);
            cl->upload(cl_embed_f16, f16.data(), f16.size() * 2);
            const uint16_t* lm_bf16 = (cfg.tie_embeddings || !st.has_tensor("lm_head.weight"))
                ? emb_bf16
                : st.bf16_ptr("lm_head.weight", size_t(cfg.vocab_size) * cfg.dim);
            if (quant == QuantMode::FP16 && lm_bf16 == emb_bf16) {
                cl_lm_head.fp16 = cl_embed_f16;
                cl_lm_head.rows = cfg.vocab_size;
                cl_lm_head.cols = cfg.dim;
            } else {
                cl_lm_head = upload_cl_weight(lm_bf16, cfg.vocab_size, cfg.dim);
            }
        }

        std::vector<uint16_t> att_n(size_t(cfg.n_layers) * cfg.dim);
        std::vector<uint16_t> ffn_n(size_t(cfg.n_layers) * cfg.dim);
        std::vector<uint16_t> fin_n(cfg.dim);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            std::string pre = "model.layers." + std::to_string(l) + ".";
            bf16_to_f16_vec(st.bf16_ptr(pre + "input_layernorm.weight", cfg.dim), att_n.data() + size_t(l) * cfg.dim, cfg.dim);
            bf16_to_f16_vec(st.bf16_ptr(pre + "post_attention_layernorm.weight", cfg.dim), ffn_n.data() + size_t(l) * cfg.dim, cfg.dim);
        }
        bf16_to_f16_vec(st.bf16_ptr("model.norm.weight", cfg.dim), fin_n.data(), cfg.dim);
        cl_rms_att   = cl->alloc(att_n.size() * 2, CL_MEM_READ_ONLY); cl->upload(cl_rms_att, att_n.data(), att_n.size() * 2);
        cl_rms_ffn   = cl->alloc(ffn_n.size() * 2, CL_MEM_READ_ONLY); cl->upload(cl_rms_ffn, ffn_n.data(), ffn_n.size() * 2);
        cl_rms_final = cl->alloc(fin_n.size() * 2, CL_MEM_READ_ONLY); cl->upload(cl_rms_final, fin_n.data(), fin_n.size() * 2);

        cl_layers.resize(cfg.n_layers);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            std::string pre = "model.layers." + std::to_string(l) + ".";
            auto q_m = merge_bf16_lora(st.bf16_ptr(pre + "self_attn.q_proj.weight", size_t(cfg.q_dim) * cfg.dim), cfg.q_dim, cfg.dim, merged_lora, l, 0);
            auto k_m = merge_bf16_lora(st.bf16_ptr(pre + "self_attn.k_proj.weight", size_t(cfg.kv_dim) * cfg.dim), cfg.kv_dim, cfg.dim, merged_lora, l, 1);
            auto v_m = merge_bf16_lora(st.bf16_ptr(pre + "self_attn.v_proj.weight", size_t(cfg.kv_dim) * cfg.dim), cfg.kv_dim, cfg.dim, merged_lora, l, 2);
            auto q_paired = pair_rope_rows(q_m.data(), cfg.n_heads, cfg.head_dim, cfg.dim);
            auto k_paired = pair_rope_rows(k_m.data(), cfg.n_kv_heads, cfg.head_dim, cfg.dim);

            std::vector<uint16_t> qkv;
            qkv.reserve(size_t(cfg.q_dim + 2 * cfg.kv_dim) * cfg.dim);
            qkv.insert(qkv.end(), q_paired.begin(), q_paired.end());
            qkv.insert(qkv.end(), k_paired.begin(), k_paired.end());
            qkv.insert(qkv.end(), v_m.begin(), v_m.end());
            cl_layers[l].qkv = upload_cl_weight(qkv.data(), cfg.q_dim + 2 * cfg.kv_dim, cfg.dim);

            auto o_m = merge_bf16_lora(st.bf16_ptr(pre + "self_attn.o_proj.weight", size_t(cfg.dim) * cfg.q_dim), cfg.dim, cfg.q_dim, merged_lora, l, 3);
            cl_layers[l].out = upload_cl_weight(o_m.data(), cfg.dim, cfg.q_dim);

            auto g_m = merge_bf16_lora(st.bf16_ptr(pre + "mlp.gate_proj.weight", size_t(cfg.hidden_dim) * cfg.dim), cfg.hidden_dim, cfg.dim, merged_lora, l, 4);
            auto u_m = merge_bf16_lora(st.bf16_ptr(pre + "mlp.up_proj.weight", size_t(cfg.hidden_dim) * cfg.dim), cfg.hidden_dim, cfg.dim, merged_lora, l, 5);
            std::vector<uint16_t> gu;
            gu.reserve(size_t(2 * cfg.hidden_dim) * cfg.dim);
            gu.insert(gu.end(), g_m.begin(), g_m.end());
            gu.insert(gu.end(), u_m.begin(), u_m.end());
            cl_layers[l].gate_up = upload_cl_weight(gu.data(), 2 * cfg.hidden_dim, cfg.dim);

            auto d_m = merge_bf16_lora(st.bf16_ptr(pre + "mlp.down_proj.weight", size_t(cfg.dim) * cfg.hidden_dim), cfg.dim, cfg.hidden_dim, merged_lora, l, 6);
            cl_layers[l].down = upload_cl_weight(d_m.data(), cfg.dim, cfg.hidden_dim);

            if (has_qkv_bias) {
                auto qb_p = pair_rope_rows(st.bf16_ptr(pre + "self_attn.q_proj.bias", cfg.q_dim), cfg.n_heads, cfg.head_dim, 1);
                auto kb_p = pair_rope_rows(st.bf16_ptr(pre + "self_attn.k_proj.bias", cfg.kv_dim), cfg.n_kv_heads, cfg.head_dim, 1);
                const uint16_t* vb = st.bf16_ptr(pre + "self_attn.v_proj.bias", cfg.kv_dim);
                std::vector<float> qkv_b;
                qkv_b.reserve(cfg.q_dim + 2 * cfg.kv_dim);
                for (uint16_t x : qb_p) qkv_b.push_back(bf16_to_f32(x));
                for (uint16_t x : kb_p) qkv_b.push_back(bf16_to_f32(x));
                for (uint32_t i = 0; i < cfg.kv_dim; ++i) qkv_b.push_back(bf16_to_f32(vb[i]));
                cl_layers[l].qkv_bias = cl->alloc(qkv_b.size() * 4, CL_MEM_READ_ONLY);
                cl->upload(cl_layers[l].qkv_bias, qkv_b.data(), qkv_b.size() * 4);
            }
            if (has_qk_norm) {
                auto up_norm_paired = [&](const std::string& name) {
                    // Pair q_norm / k_norm weights to match adjacent-pair RoPE row permutation!
                    auto paired = pair_rope_rows(st.bf16_ptr(pre + name, cfg.head_dim), 1, cfg.head_dim, 1);
                    std::vector<uint16_t> f16(cfg.head_dim);
                    bf16_to_f16_vec(paired.data(), f16.data(), cfg.head_dim);
                    cl_mem m = cl->alloc(f16.size() * 2, CL_MEM_READ_ONLY);
                    cl->upload(m, f16.data(), f16.size() * 2);
                    return m;
                };
                cl_layers[l].q_norm = up_norm_paired("self_attn.q_norm.weight");
                cl_layers[l].k_norm = up_norm_paired("self_attn.k_norm.weight");
            }
        }
    }

    void alloc_cl_scratch() {
        cl_x          = cl->alloc(size_t(cfg.dim) * 4);
        cl_hidden     = cl->alloc(size_t(cfg.dim) * 4);
        cl_qkv        = cl->alloc(size_t(cfg.q_dim + 2 * cfg.kv_dim) * 4);
        cl_attn       = cl->alloc(size_t(cfg.q_dim) * 4);
        cl_upd        = cl->alloc(size_t(cfg.dim) * 4);
        cl_gate_up    = cl->alloc(size_t(2 * cfg.hidden_dim) * 4);
        cl_scores     = cl->alloc(size_t(cfg.n_heads) * max_seq * 4);
        size_t kv_b   = size_t(cfg.n_layers) * max_seq * cfg.kv_dim * sizeof(uint16_t);
        cl_k_cache    = cl->alloc(kv_b);
        cl_v_cache    = cl->alloc(kv_b);
        cl_logits     = cl->alloc(size_t(cfg.vocab_size) * 4);
        cl_argmax_out = cl->alloc(16);
        cl_lora_tmp   = cl->alloc(64 * 4);
    }
};

} // namespace rforge
