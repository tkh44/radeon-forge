#include "common.hpp"
#include "tokenizer.hpp"
#include "engine.hpp"
#include "memory_bank.hpp"
#include "lora_trainer.hpp"

#include <random>

using namespace rforge;

static fs::path find_root(const char* argv0) {
    fs::path exe = fs::weakly_canonical(fs::path(argv0));
    fs::path dir = exe.parent_path();
    if (fs::exists(dir / "build" / "gfx1201_kernels.elf")) return dir;
    if (fs::exists(dir.parent_path() / "build" / "gfx1201_kernels.elf")) return dir.parent_path();
    if (fs::exists("build/gfx1201_kernels.elf")) return fs::current_path();
    return dir.parent_path();
}

static fs::path default_model_dir(const fs::path& root) {
    if (fs::exists(root / "models" / "smollm2" / "model.safetensors")) return root / "models" / "smollm2";
    fs::path sibling = root.parent_path() / "radeon-lm" / "models" / "smollm2";
    if (fs::exists(sibling / "model.safetensors")) return sibling;
    return root / "models" / "smollm2";
}

static std::vector<TrainExample> load_jsonl_examples(const fs::path& path, const BpeTokenizer& tok) {
    std::string text = read_file_text(path);
    std::istringstream iss(text);
    std::string line;
    std::vector<TrainExample> out;
    while (std::getline(iss, line)) {
        auto s = line.find_first_not_of(" \t\r\n");
        if (s == std::string::npos) continue;
        Json j = JsonParser::parse(line);
        auto [ids, plen] = tok.training_ids(j.at("prompt").as_str(), j.at("completion").as_str());
        out.push_back({std::move(ids), plen});
    }
    if (out.empty()) throw std::runtime_error("No JSONL examples found in: " + path.string());
    return out;
}

static uint32_t parse_targets(const std::string& t) {
    if (t == "all") return 0x7Fu;      // q,k,v,o,gate,up,down (all 7!)
    if (t == "attn") return 0x0Fu;     // q,k,v,o
    if (t == "ffn") return 0x70u;      // gate,up,down
    if (t == "qv") return 0x05u;       // q,v
    throw std::runtime_error("Unknown --targets value: " + t + " (use all, attn, ffn, or qv)");
}

static void print_usage() {
    std::cout <<
R"(radeon-forge — Zero-Python Hybrid RDNA 4 (gfx1201) LLM Engine, LoRA Trainer & GPU Memory Bank
  Vulkan 1.4 WMMA (VK_KHR_cooperative_matrix) + Hand-Assembled gfx1201 RDNA 4 ISA

Commands:
  chat [prompt]         Interactive or one-shot chat with persistent GPU KV cache
      --quant q4|fp16     Weight format for gfx1201 ASM decode (default: q4)
      --backend hybrid|asm|vulkan   Execution backend (default: hybrid)
      --lora <path>       Load a multi-layer .rflora adapter
      --memory <path>     Attach a GPU-native .rfmem memory bank (auto read/write)
      --tokens <N>        Max new tokens per turn (default: 128)
      --context <N>       KV cache capacity (default: 2048)
      --temp <T>          Sampling temperature (default: 0 = greedy)
      --model <dir>       Model directory (default: auto-detect SmolLM2-1.7B)

  bench                 Benchmark Vulkan WMMA prefill & gfx1201 ASM Q4/FP16 decode
      --model <dir>       Model directory
      --steps <N>         Decode steps per run (default: 64)
      --repeats <N>       Repeats per setting (default: 5)

  train-lora            Train a full 24-layer Multi-Layer LoRA on RDNA 4 WMMA cores
      --train <jsonl>     Training prompt/completion JSONL
      --val <jsonl>       Held-out validation JSONL
      --output <path>     Output .rflora path
      --rank <R>          LoRA rank (default: 8)
      --alpha <A>         LoRA alpha (default: 16)
      --targets <mode>    all | attn | ffn | qv (default: all)
      --epochs <E>        Epochs (default: 6)
      --lr <LR>           Learning rate (default: 0.0003)
      --grad-accum <K>    Examples per optimizer step (default: 4)
      --model <dir>       Model directory

  mem <subcmd>          GPU-native hybrid dense+sparse+graph memory bank (jxmorris12-inspired)
      add <text> [--tag <tag>] [--bank <path>]
      ingest <file> [--tag <tag>] [--bank <path>]
      query <text> [--top <k>] [--bank <path>]
      list [--bank <path>]
      consolidate --output <lora.rflora> [--epochs <E>] [--lr <LR>] [--bank <path>]

  verify                Run full hardware & numerical parity verification suite
      --model <dir>       Model directory
)";
}

static int cmd_chat(const fs::path& root, const std::vector<std::string>& args) {
    fs::path model_dir = default_model_dir(root);
    QuantMode qmode = QuantMode::Q4;
    BackendMode bmode = BackendMode::Hybrid;
    fs::path lora_path, mem_path;
    uint32_t max_tokens = 128, max_ctx = 2048;
    float temp = 0.0f;
    uint64_t seed = 42;
    std::string one_shot;

    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a == "--model" && i + 1 < args.size()) model_dir = args[++i];
        else if (a == "--quant" && i + 1 < args.size()) {
            std::string v = args[++i];
            qmode = (v == "fp16") ? QuantMode::FP16 : QuantMode::Q4;
        } else if (a == "--backend" && i + 1 < args.size()) {
            std::string v = args[++i];
            if (v == "asm") bmode = BackendMode::Asm;
            else if (v == "vulkan") bmode = BackendMode::Vulkan;
            else bmode = BackendMode::Hybrid;
        } else if (a == "--lora" && i + 1 < args.size()) lora_path = args[++i];
        else if (a == "--memory" && i + 1 < args.size()) mem_path = args[++i];
        else if (a == "--tokens" && i + 1 < args.size()) max_tokens = uint32_t(std::stoul(args[++i]));
        else if (a == "--context" && i + 1 < args.size()) max_ctx = uint32_t(std::stoul(args[++i]));
        else if (a == "--temp" && i + 1 < args.size()) temp = std::stof(args[++i]);
        else if (a == "--seed" && i + 1 < args.size()) seed = std::stoull(args[++i]);
        else if (a.rfind("--", 0) != 0 && one_shot.empty()) one_shot = a;
        else throw std::runtime_error("Unknown chat option: " + a);
    }

    double t0 = now_sec();
    BpeTokenizer tok(model_dir);
    std::optional<LoraWeightsHost> merged_lora;
    if (!lora_path.empty()) {
        merged_lora = LoraWeightsHost::load(lora_path);
    }
    bool need_vk = (bmode != BackendMode::Asm) || !mem_path.empty();
    ForgeEngine eng(root, model_dir, qmode, bmode, max_ctx, need_vk, bmode != BackendMode::Vulkan,
                    merged_lora ? &(*merged_lora) : nullptr);
    std::unique_ptr<GpuMemoryBank> mem;
    if (!mem_path.empty()) {
        mem = std::make_unique<GpuMemoryBank>(eng, tok, mem_path);
    }
    double load_s = now_sec() - t0;

    std::string gpu_name = eng.vk ? eng.vk->device_name : eng.cl->device_name;
    const char* bstr = (bmode == BackendMode::Hybrid) ? "hybrid(vk-wmma+gfx1201-asm)" :
                       (bmode == BackendMode::Asm) ? "gfx1201-asm" : "vulkan-wmma";
    std::cerr << gpu_name << " | " << bstr << " | " << (qmode == QuantMode::Q4 ? "Q4_0" : "FP16")
              << " | ctx " << max_ctx << " | loaded in " << std::fixed << std::setprecision(2) << load_s << "s";
    if (merged_lora) std::cerr << " | LoRA merged r=" << merged_lora->rank << " (24 layers, 0 overhead!)";
    if (mem) std::cerr << " | MemoryBank(" << mem->entries.size() << " entries)";
    std::cerr << "\n" << std::flush;

    // Persistent KV chat state! On turn 0 we prefill system + user; on turn N>0 we ONLY prefill new user turn!
    bool started = false;
    auto run_turn = [&](const std::string& user_msg) {
        std::string effective_msg = user_msg;
        if (mem && !mem->entries.empty()) {
            auto qr = mem->query(user_msg, 3);
            std::string ctx_block = "[GPU Memory Bank Context]\n";
            for (const auto& h : qr.hits) {
                if (h.score > 0.15f) {
                    ctx_block += "- #" + std::to_string(h.id) + " [" + h.tag + "] " + h.text + "\n";
                }
            }
            effective_msg = ctx_block + "\nUser request: " + user_msg;
            std::cerr << "[mem: " << qr.hits.size() << " hits in " << std::fixed << std::setprecision(2)
                      << qr.gpu_score_ms << " ms GPU]\n" << std::flush;
        }

        std::string sys_prompt = (eng.cfg.model_type == "qwen2" || eng.cfg.model_type == "qwen3")
            ? "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
            : BpeTokenizer::DEFAULT_SYSTEM;
        std::string chunk;
        if (!started) {
            chunk = std::string("<|im_start|>system\n") + sys_prompt + "<|im_end|>\n"
                  + "<|im_start|>user\n" + effective_msg + "<|im_end|>\n<|im_start|>assistant\n";
            started = true;
        } else {
            // Append only the end of previous assistant turn + new user turn (true persistent KV!)
            chunk = "<|im_end|>\n<|im_start|>user\n" + effective_msg + "<|im_end|>\n<|im_start|>assistant\n";
        }
        auto new_ids = tok.encode(chunk);
        ForgeEngine::GenStats stats{};
        std::vector<int32_t> out_ids;
        std::string printed;
        out_ids = eng.generate_from_new_tokens(
            new_ids, tok.eos_id, max_tokens, temp, seed, &stats,
            [&](int32_t id) {
                out_ids.push_back(id);
                std::string cur = tok.decode(out_ids, true);
                if (cur.size() > printed.size()) {
                    std::cout << cur.substr(printed.size()) << std::flush;
                    printed = cur;
                }
            });
        // Stream callback already printed incremental tokens; ensure newline
        std::cout << "\n" << std::flush;
        double ptps = (stats.prefill_sec > 0) ? (stats.prefill_tokens / stats.prefill_sec) : 0.0;
        double dtps = (stats.decode_sec > 0) ? (stats.decode_tokens / stats.decode_sec) : 0.0;
        std::cerr << "[" << stats.prefill_tokens << " prefill @ " << std::fixed << std::setprecision(1) << ptps
                  << " tok/s | " << stats.decode_tokens << " decode @ " << dtps << " tok/s | kv=" << eng.kv_pos << "]\n" << std::flush;

        // Check for model-emitted <mem_write>...</mem_write>
        if (mem) {
            auto p0 = printed.find("<mem_write>");
            auto p1 = printed.find("</mem_write>");
            if (p0 != std::string::npos && p1 != std::string::npos && p1 > p0 + 11) {
                std::string fact = printed.substr(p0 + 11, p1 - (p0 + 11));
                uint32_t mid = mem->add(fact, "model");
                std::cerr << "[mem_write saved record #" << mid << "]\n" << std::flush;
            }
        }
    };

    if (!one_shot.empty()) {
        run_turn(one_shot);
        return 0;
    }

    std::string line;
    while (true) {
        std::cout << "You> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        auto s = line.find_first_not_of(" \t\r\n");
        if (s == std::string::npos) break;
        auto e = line.find_last_not_of(" \t\r\n");
        line = line.substr(s, e - s + 1);
        if (line == "/quit" || line == "/exit") break;
        if (line == "/reset") {
            eng.reset_kv();
            started = false;
            std::cerr << "[KV cache reset]\n" << std::flush;
            continue;
        }
        if (line.rfind("/remember ", 0) == 0) {
            if (!mem) {
                std::cerr << "[No memory bank attached. Pass --memory data/memory.rfmem]\n" << std::flush;
            } else {
                uint32_t mid = mem->add(line.substr(10), "user");
                std::cerr << "[Saved to GPU memory bank as #" << mid << " (" << mem->entries.size() << " total)]\n" << std::flush;
            }
            continue;
        }
        if (line.rfind("/mem ", 0) == 0) {
            if (!mem) {
                std::cerr << "[No memory bank attached.]\n" << std::flush;
            } else {
                auto qr = mem->query(line.substr(5), 5);
                std::cerr << "[GPU query: " << std::fixed << std::setprecision(2) << qr.gpu_score_ms << " ms]\n";
                for (const auto& h : qr.hits) {
                    std::cerr << "  #" << h.id << " score=" << std::setprecision(3) << h.score << " [" << h.tag << "] " << h.text << "\n";
                }
            }
            continue;
        }
        run_turn(line);
    }
    return 0;
}

static int cmd_bench(const fs::path& root, const std::vector<std::string>& args) {
    fs::path model_dir = default_model_dir(root);
    uint32_t steps = 64, repeats = 5;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--model" && i + 1 < args.size()) model_dir = args[++i];
        else if (args[i] == "--steps" && i + 1 < args.size()) steps = uint32_t(std::stoul(args[++i]));
        else if (args[i] == "--repeats" && i + 1 < args.size()) repeats = uint32_t(std::stoul(args[++i]));
    }

    BpeTokenizer tok(model_dir);
    auto base_prompt = tok.prompt_ids("Explain how a rainbow forms.");
    std::cout << "=== radeon-forge RX 9070 XT (gfx1201) Benchmark ===\n";
    std::cout << "Reference baseline (radeon-lm OpenCL FP16 + Python): prefill ~144 tok/s | decode ~140-143 tok/s\n\n";

    // 1. Vulkan 1.4 WMMA Batched Prefill sweep (36, 128, 512 tokens)
    {
        ForgeEngine eng(root, model_dir, QuantMode::Q4, BackendMode::Hybrid, 2048, true, true);
        std::cout << "[1] Vulkan 1.4 WMMA Batched Prefill (" << eng.vk->device_name << "):\n";
        for (uint32_t plen : {36u, 128u, 512u}) {
            std::vector<int32_t> p;
            p.reserve(plen);
            while (p.size() < plen) p.push_back(base_prompt[p.size() % base_prompt.size()]);
            eng.reset_kv();
            eng.prefill_vk(p, false); // warmup
            std::vector<double> rates;
            for (uint32_t r = 0; r < repeats; ++r) {
                eng.reset_kv();
                double t0 = now_sec();
                eng.prefill_vk(p, false);
                double dt = now_sec() - t0;
                rates.push_back(double(plen) / dt);
            }
            std::sort(rates.begin(), rates.end());
            double med = rates[rates.size() / 2];
            std::cout << "  prompt=" << std::setw(3) << plen << " tok | median prefill = "
                      << std::fixed << std::setprecision(1) << std::setw(7) << med << " tok/s ("
                      << std::setprecision(2) << (1000.0 * plen / med) << " ms)\n" << std::flush;
        }

        // 2. Hand-assembled gfx1201 RDNA 4 ISA Q4_0 decode (with 4-byte GPU argmax!)
        std::cout << "\n[2] Hand-Assembled gfx1201 RDNA 4 ISA Q4_0 Decode (4 rows/Wave32, zero LDS/barriers):\n";
        eng.reset_kv();
        eng.prefill_vk(base_prompt, true);
        eng.decode_step_asm(base_prompt.back(), eng.kv_pos, nullptr, true); // warmup
        std::vector<double> q4_rates;
        for (uint32_t r = 0; r < repeats; ++r) {
            eng.reset_kv();
            auto logits = eng.prefill_vk(base_prompt, true);
            int32_t cur = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            uint32_t pos = eng.kv_pos;
            double t0 = now_sec();
            for (uint32_t s = 0; s < steps; ++s) {
                cur = eng.decode_step_asm(cur, pos++, nullptr, true);
            }
            double dt = now_sec() - t0;
            q4_rates.push_back(double(steps) / dt);
        }
        std::sort(q4_rates.begin(), q4_rates.end());
        double med_q4 = q4_rates[q4_rates.size() / 2];
        std::cout << "  gfx1201 ASM Q4_0 (" << steps << " steps x " << repeats << "): median decode = "
                  << std::fixed << std::setprecision(1) << med_q4 << " tok/s ("
                  << std::setprecision(2) << (med_q4 / 140.0) << "x vs radeon-lm FP16!)\n" << std::flush;
    }

    // 3. Hand-assembled gfx1201 RDNA 4 ISA FP16 decode (apples-to-apples FP16 vs radeon-lm!)
    {
        ForgeEngine eng(root, model_dir, QuantMode::FP16, BackendMode::Asm, 2048, false, true);
        std::cout << "\n[3] Hand-Assembled gfx1201 RDNA 4 ISA FP16 Decode (2 rows/Wave32, zero LDS/barriers):\n";
        // Warmup
        for (size_t i = 0; i < base_prompt.size(); ++i)
            eng.decode_step_asm(base_prompt[i], uint32_t(i), nullptr, i + 1 == base_prompt.size());
        std::vector<double> fp16_rates;
        for (uint32_t r = 0; r < repeats; ++r) {
            int32_t cur = 0;
            for (size_t i = 0; i < base_prompt.size(); ++i) {
                cur = eng.decode_step_asm(base_prompt[i], uint32_t(i), nullptr, i + 1 == base_prompt.size());
            }
            uint32_t pos = uint32_t(base_prompt.size());
            double t0 = now_sec();
            for (uint32_t s = 0; s < steps; ++s) {
                cur = eng.decode_step_asm(cur, pos++, nullptr, true);
            }
            double dt = now_sec() - t0;
            fp16_rates.push_back(double(steps) / dt);
        }
        std::sort(fp16_rates.begin(), fp16_rates.end());
        double med_f16 = fp16_rates[fp16_rates.size() / 2];
        std::cout << "  gfx1201 ASM FP16 (" << steps << " steps x " << repeats << "): median decode = "
                  << std::fixed << std::setprecision(1) << med_f16 << " tok/s ("
                  << std::setprecision(2) << (med_f16 / 140.0) << "x vs radeon-lm FP16)\n" << std::flush;
    }
    return 0;
}

static int cmd_train_lora(const fs::path& root, const std::vector<std::string>& args) {
    fs::path model_dir = default_model_dir(root);
    fs::path train_path, val_path, out_path;
    TrainConfig tc{};
    uint32_t grad_accum = 4;

    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a == "--model" && i + 1 < args.size()) model_dir = args[++i];
        else if (a == "--train" && i + 1 < args.size()) train_path = args[++i];
        else if (a == "--val" && i + 1 < args.size()) val_path = args[++i];
        else if (a == "--output" && i + 1 < args.size()) out_path = args[++i];
        else if (a == "--rank" && i + 1 < args.size()) tc.rank = uint32_t(std::stoul(args[++i]));
        else if (a == "--alpha" && i + 1 < args.size()) tc.alpha = std::stof(args[++i]);
        else if (a == "--targets" && i + 1 < args.size()) tc.target_mask = parse_targets(args[++i]);
        else if (a == "--epochs" && i + 1 < args.size()) tc.epochs = uint32_t(std::stoul(args[++i]));
        else if (a == "--lr" && i + 1 < args.size()) tc.lr = std::stof(args[++i]);
        else if (a == "--grad-accum" && i + 1 < args.size()) grad_accum = uint32_t(std::stoul(args[++i]));
        else if (a == "--max-seq" && i + 1 < args.size()) tc.max_seq = uint32_t(std::stoul(args[++i]));
        else throw std::runtime_error("Unknown train-lora option: " + a);
    }
    if (train_path.empty() || out_path.empty()) {
        throw std::runtime_error("train-lora requires --train <jsonl> and --output <path.rflora>");
    }

    double t0 = now_sec();
    BpeTokenizer tok(model_dir);
    auto train_ex = load_jsonl_examples(train_path, tok);
    std::vector<TrainExample> val_ex;
    if (!val_path.empty()) val_ex = load_jsonl_examples(val_path, tok);

    ForgeEngine eng(root, model_dir, QuantMode::FP16, BackendMode::Vulkan, tc.max_seq, true, false);
    LoraTrainer trainer(eng, tc);

    std::cout << "=== radeon-forge 24-Layer Multi-Layer LoRA Trainer (Vulkan 1.4 RDNA 4 WMMA) ===\n";
    std::cout << "GPU: " << eng.vk->device_name << " | rank=" << tc.rank << " alpha=" << tc.alpha
              << " | trainable params=" << trainer.total_trainable_params()
              << " across " << eng.cfg.n_layers << " layers\n";
    std::cout << "Examples: " << train_ex.size() << " train, " << val_ex.size() << " val\n" << std::flush;

    if (!val_ex.empty()) {
        double before_ppl = trainer.eval_ppl(val_ex);
        std::cout << "Held-out before: perplexity " << std::fixed << std::setprecision(3) << before_ppl << "\n" << std::flush;
    }

    std::mt19937 rng(tc.seed);
    std::vector<size_t> order(train_ex.size());
    std::iota(order.begin(), order.end(), 0);
    const uint32_t total_steps = uint32_t((train_ex.size() * tc.epochs + grad_accum - 1) / grad_accum);
    uint32_t step_idx = 0;

    for (uint32_t ep = 0; ep < tc.epochs; ++ep) {
        std::shuffle(order.begin(), order.end(), rng);
        double ep_nll = 0.0;
        uint64_t ep_toks = 0;
        double ep_t0 = now_sec();
        for (size_t i = 0; i < order.size(); ++i) {
            bool zero_g = (i % grad_accum == 0);
            auto [nll, cnt] = trainer.run_example(train_ex[order[i]], /*do_backward=*/true, zero_g);
            ep_nll += nll;
            ep_toks += cnt;
            if ((i + 1) % grad_accum == 0 || i + 1 == order.size()) {
                // Cosine LR schedule with gentle floor
                float progress = float(step_idx) / std::max(1.0f, float(total_steps));
                float cur_lr = tc.lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * progress)));
                trainer.optimizer_step(cur_lr);
                step_idx++;
            }
        }
        double ep_ppl = std::exp(ep_nll / std::max<uint64_t>(1, ep_toks));
        std::cout << "Epoch " << (ep + 1) << "/" << tc.epochs
                  << " | train NLL=" << std::fixed << std::setprecision(4) << (ep_nll / ep_toks)
                  << " PPL=" << std::setprecision(3) << ep_ppl
                  << " (" << std::setprecision(2) << (now_sec() - ep_t0) << "s)";
        if (!val_ex.empty()) {
            double vppl = trainer.eval_ppl(val_ex);
            std::cout << " | val PPL=" << std::setprecision(3) << vppl;
        }
        std::cout << "\n" << std::flush;
    }

    auto weights = trainer.export_weights();
    weights.save(out_path);
    std::cout << "Saved multi-layer LoRA (" << trainer.total_trainable_params() << " params) to "
              << out_path.string() << " in " << std::fixed << std::setprecision(2) << (now_sec() - t0) << "s\n";
    return 0;
}

static int cmd_mem(const fs::path& root, const std::vector<std::string>& args) {
    if (args.empty()) throw std::runtime_error("mem requires subcommand: add | ingest | query | list | consolidate");
    std::string sub = args[0];
    fs::path model_dir = default_model_dir(root);
    fs::path bank_path = root / "data" / "memory_bank.rfmem";
    fs::path out_lora;
    std::string tag = "note";
    std::string payload;
    uint32_t top_k = 4, epochs = 6;
    float lr = 3e-4f;

    for (size_t i = 1; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a == "--model" && i + 1 < args.size()) model_dir = args[++i];
        else if (a == "--bank" && i + 1 < args.size()) bank_path = args[++i];
        else if (a == "--tag" && i + 1 < args.size()) tag = args[++i];
        else if (a == "--top" && i + 1 < args.size()) top_k = uint32_t(std::stoul(args[++i]));
        else if (a == "--output" && i + 1 < args.size()) out_lora = args[++i];
        else if (a == "--epochs" && i + 1 < args.size()) epochs = uint32_t(std::stoul(args[++i]));
        else if (a == "--lr" && i + 1 < args.size()) lr = std::stof(args[++i]);
        else if (a.rfind("--", 0) != 0 && payload.empty()) payload = a;
        else throw std::runtime_error("Unknown mem option: " + a);
    }

    BpeTokenizer tok(model_dir);
    ForgeEngine eng(root, model_dir, QuantMode::FP16, BackendMode::Vulkan, 512, true, false);
    GpuMemoryBank mem(eng, tok, bank_path);

    if (sub == "list") {
        std::cout << "GPU Memory Bank (" << mem.entries.size() << " entries) at " << bank_path.string() << ":\n";
        for (const auto& e : mem.entries) {
            std::cout << "  #" << e.id << " [" << e.tag << "] " << e.text << "\n";
        }
        return 0;
    }
    if (sub == "add") {
        if (payload.empty()) throw std::runtime_error("mem add requires text");
        uint32_t id = mem.add(payload, tag);
        std::cout << "Stored entry #" << id << " [" << tag << "] in GPU Memory Bank (" << mem.entries.size() << " total)\n";
        return 0;
    }
    if (sub == "ingest") {
        if (payload.empty()) throw std::runtime_error("mem ingest requires a text/jsonl file path");
        std::string txt = read_file_text(payload);
        std::istringstream iss(txt);
        std::string line;
        uint32_t added = 0;
        while (std::getline(iss, line)) {
            auto s = line.find_first_not_of(" \t\r\n");
            if (s == std::string::npos) continue;
            auto e = line.find_last_not_of(" \t\r\n");
            line = line.substr(s, e - s + 1);
            mem.add(line, tag, /*auto_save=*/false);
            added++;
        }
        mem.save();
        std::cout << "Ingested " << added << " entries into GPU Memory Bank (" << mem.entries.size() << " total)\n";
        return 0;
    }
    if (sub == "query") {
        if (payload.empty()) throw std::runtime_error("mem query requires query text");
        auto qr = mem.query(payload, top_k);
        std::cout << "GPU Hybrid Query (" << mem.entries.size() << " entries, "
                  << std::fixed << std::setprecision(3) << qr.gpu_score_ms << " ms GPU scoring):\n";
        for (const auto& h : qr.hits) {
            std::cout << "  #" << h.id << " | score=" << std::setprecision(4) << h.score
                      << " (base=" << h.dense_sparse_base << ") [" << h.tag << "] " << h.text << "\n";
        }
        return 0;
    }
    if (sub == "consolidate") {
        if (out_lora.empty()) out_lora = root / "data" / "memory_consolidated.rflora";
        if (mem.entries.empty()) throw std::runtime_error("Memory bank is empty — nothing to consolidate.");
        fs::path tmp_jsonl = root / "data" / "memory_consolidation.jsonl";
        mem.export_consolidation_jsonl(tmp_jsonl);
        auto examples = load_jsonl_examples(tmp_jsonl, tok);

        TrainConfig tc{};
        tc.rank = 8; tc.alpha = 16.0f; tc.target_mask = 0x7Fu;
        tc.epochs = epochs; tc.lr = lr; tc.max_seq = 256;
        LoraTrainer trainer(eng, tc);
        double before_ppl = trainer.eval_ppl(examples);
        std::cout << "Consolidating " << examples.size() << " memory records into 24-layer LoRA ("
                  << trainer.total_trainable_params() << " params)...\n";
        std::cout << "Memory recall PPL before: " << std::fixed << std::setprecision(3) << before_ppl << "\n" << std::flush;
        for (uint32_t ep = 0; ep < epochs; ++ep) {
            double nll = 0.0; uint64_t cnt = 0;
            for (size_t i = 0; i < examples.size(); ++i) {
                auto [l, c] = trainer.run_example(examples[i], true, i % 4 == 0);
                nll += l; cnt += c;
                if ((i + 1) % 4 == 0 || i + 1 == examples.size()) trainer.optimizer_step(lr);
            }
            std::cout << "  Epoch " << (ep + 1) << "/" << epochs << " PPL=" << std::setprecision(3) << std::exp(nll / cnt) << "\n" << std::flush;
        }
        double after_ppl = trainer.eval_ppl(examples);
        auto w = trainer.export_weights();
        w.save(out_lora);
        std::cout << "Consolidated memory into " << out_lora.string()
                  << " | recall PPL: " << before_ppl << " -> " << after_ppl << "\n";
        return 0;
    }
    throw std::runtime_error("Unknown mem subcommand: " + sub);
}

static int cmd_verify(const fs::path& root, const std::vector<std::string>& args) {
    fs::path model_dir = default_model_dir(root);
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--model" && i + 1 < args.size()) model_dir = args[++i];
    }

    std::cout << "=== radeon-forge Full Hardware & Numerical Verification Suite ===\n";
    BpeTokenizer tok(model_dir);
    std::string prompt = "A small rover crossed the red planet.";
    auto ids = tok.encode(prompt);

    // Phase A: Vulkan 1.4 WMMA Prefill + LoRA Gradient Check + GPU Memory Bank (releases Vulkan VRAM before Phase B!)
    std::vector<float> vk_all;
    uint32_t n_layers = 0, vocab_size = 0;
    bool grad_ok = true, mem_ok = true;
    {
        ForgeEngine eng(root, model_dir, QuantMode::FP16, BackendMode::Vulkan, 512, true, false);
        n_layers = eng.cfg.n_layers;
        vocab_size = eng.cfg.vocab_size;
        std::cout << "[GPU] Vulkan: " << eng.vk->device_name << " (coop_matrix=" << eng.vk->has_coop_matrix
                  << ", bf16=" << eng.vk->has_bf16 << ", fp8=" << eng.vk->has_fp8 << ")\n";
        std::cout << "[Model] " << eng.cfg.model_type << " | " << n_layers << " layers | dim=" << eng.cfg.dim
                  << " | q_dim=" << eng.cfg.q_dim << " | kv_dim=" << eng.cfg.kv_dim
                  << " | vocab=" << vocab_size << " | qkv_bias=" << eng.has_qkv_bias
                  << " | qk_norm=" << eng.has_qk_norm << "\n\n";

        eng.reset_kv();
        vk_all = eng.prefill_vk(ids, false, /*compute_all_logits=*/true, /*write_cache=*/true);

        // Test 2: Full Multi-Layer LoRA Analytical vs Finite-Difference Gradient Verification!
        std::cout << "[Test 2] " << n_layers << "-Layer Multi-Layer LoRA GPU Backpropagation Gradient Check:\n";
        if (eng.has_qk_norm || eng.cfg.q_dim != eng.cfg.dim) {
            std::cout << "  Skipped (Qwen3 QK-norm backward not yet implemented; forward/decode parity tested below).\n\n";
        } else {
            TrainConfig tc{};
            tc.rank = 4; tc.alpha = 8.0f; tc.target_mask = 0x7Fu; tc.max_seq = 64;
            LoraTrainer trainer(eng, tc);
            auto [tids, plen] = tok.training_ids("Record this watch report. The fog bell stopped.", "Watch log | Fog bell | Fixed.");
            grad_ok = trainer.verify_gradients({tids, plen});
            std::cout << "  Result: " << (grad_ok ? "PASS" : "FAIL") << "\n\n";
        }

        // Test 3: GPU-Native Hybrid Vector + Sparse + Graph Memory Bank Verification!
        std::cout << "[Test 3] GPU-Native Hybrid Vector+Sparse+Graph Memory Bank Check:\n";
        fs::path tmp_bank = root / "build" / "verify_mem.rfmem";
        fs::remove(tmp_bank);
        GpuMemoryBank mem(eng, tok, tmp_bank);
        mem.add("The RX 9070 XT uses RDNA 4 architecture (gfx1201) with 640 GB/s GDDR6 memory.", "hardware", false);
        mem.add("Project code name ALBATROSS uses port 8874 for telemetry.", "project", false);
        mem.add("Port 8874 connects directly to the ship's SQLite watch log.", "project", false);
        mem.add("The ferry stopped at 09:00 due to dense harbor fog and resumed at 11:15.", "log", false);
        mem.save();
        auto qr = mem.query("Which port does ALBATROSS telemetry use?", 2);
        mem_ok = (!qr.hits.empty() && qr.hits[0].text.find("ALBATROSS") != std::string::npos);
        std::cout << "  Top hit (" << std::fixed << std::setprecision(3) << qr.gpu_score_ms << " ms GPU): #"
                  << qr.hits[0].id << " score=" << qr.hits[0].score << " -> " << qr.hits[0].text << "\n";
        std::cout << "  Result: " << (mem_ok ? "PASS" : "FAIL") << "\n\n";
        fs::remove(tmp_bank);
    }

    // Phase B: OpenCL Hand-Assembled gfx1201 ASM FP16 Parity vs Vulkan WMMA Prefill!
    bool parity_ok = false;
    {
        ForgeEngine eng(root, model_dir, QuantMode::FP16, BackendMode::Asm, 512, false, true);
        std::cout << "[GPU] OpenCL: " << eng.cl->device_name << " (" << eng.cl->arch_name << ", raw ELF loaded)\n";
        std::cout << "[Test 1] " << n_layers << "-Layer Parity (Vulkan WMMA Prefill vs gfx1201 ASM FP16, "
                  << ids.size() << " tokens):\n  token_ids:";
        for (int32_t id : ids) std::cout << " " << id;
        std::cout << "\n";

        float max_diff = 0.0f;
        double min_cos = 1.0;
        int argmax_match = 0;
        for (size_t p = 0; p < ids.size(); ++p) {
            std::vector<float> asm_logits;
            int32_t asm_top = eng.decode_step_asm(ids[p], uint32_t(p), &asm_logits, true);
            const float* vk_row = vk_all.data() + p * vocab_size;
            int32_t vk_top = int32_t(std::max_element(vk_row, vk_row + vocab_size) - vk_row);

            float md = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t v = 0; v < vocab_size; ++v) {
                md = std::max(md, std::fabs(vk_row[v] - asm_logits[v]));
                dot += double(vk_row[v]) * double(asm_logits[v]);
                na += double(vk_row[v]) * double(vk_row[v]);
                nb += double(asm_logits[v]) * double(asm_logits[v]);
            }
            double cos_s = dot / (std::sqrt(na) * std::sqrt(nb));
            max_diff = std::max(max_diff, md);
            min_cos = std::min(min_cos, cos_s);
            if (vk_top == asm_top) argmax_match++;
            std::cout << "  pos=" << p << " tok=" << std::setw(6) << ids[p]
                      << " max_abs=" << std::setprecision(5) << md
                      << " cosine=" << std::fixed << std::setprecision(8) << cos_s
                      << " argmax=" << vk_top << "/" << asm_top << "\n";
        }
        parity_ok = (argmax_match == int(ids.size()) && min_cos > 0.999);
        std::cout << "  Result: " << (parity_ok ? "PASS" : "FAIL")
                  << " (max_abs=" << max_diff << ", min_cos=" << min_cos << ", argmax=" << argmax_match << "/" << ids.size() << ")\n";
    }

    std::cout << "\nOVERALL VERIFICATION: " << ((parity_ok && grad_ok && mem_ok) ? "ALL PASS" : "FAILED") << "\n";
    return (parity_ok && grad_ok && mem_ok) ? 0 : 1;
}

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;
    try {
        if (argc < 2) { print_usage(); return 0; }
        fs::path root = find_root(argv[0]);
        std::string cmd = argv[1];
        std::vector<std::string> rest(argv + 2, argv + argc);

        if (cmd == "-h" || cmd == "--help" || cmd == "help") { print_usage(); return 0; }
        if (cmd == "chat") return cmd_chat(root, rest);
        if (cmd == "bench") return cmd_bench(root, rest);
        if (cmd == "train-lora") return cmd_train_lora(root, rest);
        if (cmd == "mem") return cmd_mem(root, rest);
        if (cmd == "verify") return cmd_verify(root, rest);
        std::cerr << "Unknown command: " << cmd << "\n";
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
