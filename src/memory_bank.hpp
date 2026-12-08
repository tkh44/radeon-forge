#pragma once

#include "engine.hpp"
#include <cctype>
#include <unordered_set>

namespace rforge {

// GPU-Native Hybrid Vector + Corpus-Adaptive Sparse (BM25 + Bigram) + Graph Memory Bank.
// Inspired by jxmorris12 ("LLMs can natively read and write entire vector databases"):
//   - Dense vectors are extracted natively from the LLM's own GPU residual stream (zero external embedder).
//   - Sparse scores adapt live to corpus IDF across unigrams + adjacent word bigrams.
//   - Co-occurrence + semantic graph links propagate relevance 1 hop on GPU via memory_score.comp.
//   - Persisted cleanly in binary (.rfmem) and directly consolidatable into Multi-Layer LoRA weights!

struct MemoryEntry {
    uint32_t id = 0;
    std::string tag;
    std::string text;
    std::vector<float> vec; // L2-normalized residual vector [dim]
};

struct MemoryHit {
    uint32_t id = 0;
    float score = 0.0f;
    float dense_sparse_base = 0.0f;
    std::string tag;
    std::string text;
};

class GpuMemoryBank {
public:
    static constexpr uint32_t MAGIC = 0x424D4652u; // "RFMB"

    ForgeEngine& engine;
    BpeTokenizer& tok;
    fs::path store_path;
    uint32_t dim = 0;

    std::vector<MemoryEntry> entries;

    // Corpus-adaptive sparse structures (rebuilt on add/load)
    std::vector<std::unordered_map<std::string, uint32_t>> doc_tf;
    std::vector<uint32_t> doc_len;
    std::unordered_map<std::string, uint32_t> df;
    double avg_doc_len = 1.0;

    // Graph adjacency (top-4 neighbors per entry)
    std::vector<int32_t> link_ids;
    std::vector<float> link_weights;

    // Vulkan GPU resources
    VkPipe p_score{};
    VkBuf d_vecs{}, d_query{}, d_sparse{}, d_link_ids{}, d_link_w{}, d_base{}, d_out{};
    uint32_t gpu_capacity = 0;
    bool gpu_dirty = true;

    GpuMemoryBank(ForgeEngine& eng, BpeTokenizer& tokenizer, const fs::path& path)
        : engine(eng), tok(tokenizer), store_path(path), dim(eng.cfg.dim)
    {
        if (!engine.vk) throw std::runtime_error("GpuMemoryBank requires Vulkan backend");
        p_score = engine.vk->create_pipeline(engine.root_dir / "build" / "memory_score.spv", 7, 24);
        d_query = engine.vk->create_buffer(size_t(dim) * 4);
        if (fs::exists(store_path)) load();
    }

    ~GpuMemoryBank() {
        if (engine.vk) {
            engine.vk->destroy_buffer(d_vecs);
            engine.vk->destroy_buffer(d_query);
            engine.vk->destroy_buffer(d_sparse);
            engine.vk->destroy_buffer(d_link_ids);
            engine.vk->destroy_buffer(d_link_w);
            engine.vk->destroy_buffer(d_base);
            engine.vk->destroy_buffer(d_out);
            engine.vk->destroy_pipeline(p_score);
        }
    }

    uint32_t add(const std::string& text, const std::string& tag = "note", bool auto_save = true) {
        std::vector<int32_t> ids = tok.encode(text);
        if (ids.empty()) throw std::runtime_error("Cannot add empty memory entry");
        if (ids.size() > engine.max_seq) ids.resize(engine.max_seq);

        MemoryEntry e;
        e.id = entries.empty() ? 1u : (entries.back().id + 1u);
        e.tag = tag;
        e.text = text;
        e.vec = engine.extract_embedding(ids);
        entries.push_back(std::move(e));
        rebuild_index();
        if (auto_save) save();
        return entries.back().id;
    }

    void rebuild_index() {
        const size_t N = entries.size();
        doc_tf.assign(N, {});
        doc_len.assign(N, 0);
        df.clear();
        double total_len = 0.0;

        for (size_t i = 0; i < N; ++i) {
            auto terms = extract_terms(entries[i].tag + " " + entries[i].text);
            doc_len[i] = uint32_t(terms.size());
            total_len += double(terms.size());
            std::unordered_set<std::string> seen;
            for (const auto& t : terms) {
                doc_tf[i][t]++;
                if (seen.insert(t).second) df[t]++;
            }
        }
        avg_doc_len = (N > 0 && total_len > 0.0) ? (total_len / double(N)) : 1.0;

        // Build top-4 graph links per entry (blending cosine similarity + rare-term Jaccard!)
        link_ids.assign(N * 4, -1);
        link_weights.assign(N * 4, 0.0f);
        for (size_t i = 0; i < N; ++i) {
            std::vector<std::pair<float, int32_t>> cand;
            cand.reserve(N);
            for (size_t j = 0; j < N; ++j) {
                if (i == j) continue;
                float cos_sim = 0.0f;
                for (uint32_t d = 0; d < dim; ++d) cos_sim += entries[i].vec[d] * entries[j].vec[d];
                // IDF-weighted shared term overlap
                float overlap = 0.0f;
                for (const auto& [term, cnt] : doc_tf[i]) {
                    if (doc_tf[j].count(term)) {
                        float idf = std::log(1.0f + float(N) / (0.5f + float(df[term])));
                        overlap += idf;
                    }
                }
                float w = 0.5f * std::max(0.0f, cos_sim) + 0.15f * std::tanh(overlap * 0.25f);
                if (w > 0.05f) cand.push_back({w, int32_t(j)});
            }
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
            float wsum = 0.0f;
            size_t kmax = std::min<size_t>(4, cand.size());
            for (size_t k = 0; k < kmax; ++k) wsum += cand[k].first;
            for (size_t k = 0; k < kmax; ++k) {
                link_ids[i * 4 + k] = cand[k].second;
                link_weights[i * 4 + k] = (wsum > 1e-6f) ? (cand[k].first / wsum) : 0.0f;
            }
        }
        gpu_dirty = true;
    }

    struct QueryResult {
        std::vector<MemoryHit> hits;
        double gpu_score_ms = 0.0;
    };

    QueryResult query(const std::string& q_text, uint32_t top_k = 4,
                      float w_dense = 0.45f, float w_sparse = 0.55f, float w_graph = 0.20f) {
        QueryResult res;
        if (entries.empty()) return res;
        sync_gpu();

        auto q_ids = tok.encode(q_text);
        if (q_ids.empty()) return res;
        if (q_ids.size() > engine.max_seq) q_ids.resize(engine.max_seq);
        auto q_vec = engine.extract_embedding(q_ids);

        // Compute corpus-adaptive BM25 + bigram sparse scores
        const size_t N = entries.size();
        auto q_terms = extract_terms(q_text);
        std::vector<float> sparse(N, 0.0f);
        float max_sp = 0.0f;
        const float k1 = 1.5f, b = 0.75f;
        for (size_t i = 0; i < N; ++i) {
            float s = 0.0f;
            for (const auto& t : q_terms) {
                auto it = doc_tf[i].find(t);
                if (it == doc_tf[i].end()) continue;
                float tf = float(it->second);
                float n_q = float(df[t]);
                float idf = std::log((float(N) - n_q + 0.5f) / (n_q + 0.5f) + 1.0f);
                // Boost exact bigram matches (contain '_')
                float boost = (t.find('_') != std::string::npos) ? 1.6f : 1.0f;
                float denom = tf + k1 * (1.0f - b + b * float(doc_len[i]) / float(avg_doc_len));
                s += boost * idf * (tf * (k1 + 1.0f)) / denom;
            }
            sparse[i] = s;
            max_sp = std::max(max_sp, s);
        }
        if (max_sp > 1e-6f) {
            for (float& s : sparse) s /= max_sp; // normalize to [0, 1] matching cosine scale
        }

        // Dispatch GPU hybrid scoring + 1-hop graph propagation on RX 9070 XT!
        auto& vk = *engine.vk;
        vk.upload(d_query, q_vec.data(), size_t(dim) * 4);
        vk.upload(d_sparse, sparse.data(), N * 4);

        double t0 = now_sec();
        vk.reset_descriptors();
        vk.begin_cmd();
        auto ds = vk.make_set(p_score, {
            d_vecs.buffer, d_query.buffer, d_sparse.buffer,
            d_link_ids.buffer, d_link_w.buffer, d_base.buffer, d_out.buffer
        });
        struct PC { uint32_t N, dim, pass_id; float wd, ws, wg; };
        PC pc0{uint32_t(N), dim, 0u, w_dense, w_sparse, w_graph};
        vk.cmd_dispatch(p_score, ds, &pc0, uint32_t(N));
        vk.cmd_barrier();
        PC pc1{uint32_t(N), dim, 1u, w_dense, w_sparse, w_graph};
        vk.cmd_dispatch(p_score, ds, &pc1, (uint32_t(N) + 127u) / 128u);
        vk.submit_and_wait();
        res.gpu_score_ms = (now_sec() - t0) * 1000.0;

        std::vector<float> final_sc(N), base_sc(N);
        vk.download(d_out, final_sc.data(), N * 4);
        vk.download(d_base, base_sc.data(), N * 4);

        std::vector<size_t> order(N);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return final_sc[a] > final_sc[b]; });

        uint32_t k = std::min<uint32_t>(top_k, uint32_t(N));
        for (uint32_t i = 0; i < k; ++i) {
            size_t idx = order[i];
            res.hits.push_back({entries[idx].id, final_sc[idx], base_sc[idx], entries[idx].tag, entries[idx].text});
        }
        return res;
    }

    // Export memory bank entries as SFT JSONL so LoraTrainer can consolidate memory directly into model weights!
    void export_consolidation_jsonl(const fs::path& out_jsonl) const {
        fs::create_directories(out_jsonl.parent_path());
        std::ofstream out(out_jsonl, std::ios::binary);
        auto esc = [](const std::string& s) {
            std::string r;
            for (char c : s) {
                if (c == '"') r += "\\\"";
                else if (c == '\\') r += "\\\\";
                else if (c == '\n') r += "\\n";
                else if (c != '\r') r.push_back(c);
            }
            return r;
        };
        for (const auto& e : entries) {
            std::string prompt = "Recall memory record #" + std::to_string(e.id) + " [" + e.tag + "].";
            std::string comp = "[" + e.tag + "] " + e.text;
            out << "{\"prompt\":\"" << esc(prompt) << "\",\"completion\":\"" << esc(comp) << "\"}\n";
        }
    }

    void save() const {
        fs::create_directories(store_path.parent_path());
        std::ofstream out(store_path, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot save memory bank: " + store_path.string());
        uint32_t magic = MAGIC, ver = 1, count = uint32_t(entries.size());
        out.write(reinterpret_cast<const char*>(&magic), 4);
        out.write(reinterpret_cast<const char*>(&ver), 4);
        out.write(reinterpret_cast<const char*>(&dim), 4);
        out.write(reinterpret_cast<const char*>(&count), 4);
        for (const auto& e : entries) {
            uint32_t tlen = uint32_t(e.tag.size());
            uint32_t xlen = uint32_t(e.text.size());
            out.write(reinterpret_cast<const char*>(&e.id), 4);
            out.write(reinterpret_cast<const char*>(&tlen), 4);
            out.write(e.tag.data(), tlen);
            out.write(reinterpret_cast<const char*>(&xlen), 4);
            out.write(e.text.data(), xlen);
            out.write(reinterpret_cast<const char*>(e.vec.data()), size_t(dim) * 4);
        }
    }

    void load() {
        std::ifstream in(store_path, std::ios::binary);
        if (!in) return;
        uint32_t magic = 0, ver = 0, file_dim = 0, count = 0;
        in.read(reinterpret_cast<char*>(&magic), 4);
        in.read(reinterpret_cast<char*>(&ver), 4);
        in.read(reinterpret_cast<char*>(&file_dim), 4);
        in.read(reinterpret_cast<char*>(&count), 4);
        if (magic != MAGIC || ver != 1 || file_dim != dim) {
            throw std::runtime_error("Incompatible memory bank file: " + store_path.string());
        }
        entries.clear();
        entries.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            MemoryEntry e;
            uint32_t tlen = 0, xlen = 0;
            in.read(reinterpret_cast<char*>(&e.id), 4);
            in.read(reinterpret_cast<char*>(&tlen), 4);
            e.tag.resize(tlen);
            in.read(e.tag.data(), tlen);
            in.read(reinterpret_cast<char*>(&xlen), 4);
            e.text.resize(xlen);
            in.read(e.text.data(), xlen);
            e.vec.resize(dim);
            in.read(reinterpret_cast<char*>(e.vec.data()), size_t(dim) * 4);
            entries.push_back(std::move(e));
        }
        rebuild_index();
    }

private:
    static std::vector<std::string> extract_terms(const std::string& text) {
        static const std::unordered_set<std::string> stop = {
            "the", "and", "for", "that", "with", "this", "from", "was", "are", "were",
            "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
            "into", "about", "your", "our", "its", "their"
        };
        std::vector<std::string> words;
        std::string cur;
        for (unsigned char c : text) {
            if (std::isalnum(c)) {
                cur.push_back(char(std::tolower(c)));
            } else if (!cur.empty()) {
                if (cur.size() >= 2 && !stop.count(cur)) words.push_back(cur);
                cur.clear();
            }
        }
        if (cur.size() >= 2 && !stop.count(cur)) words.push_back(cur);
        std::vector<std::string> terms = words;
        for (size_t i = 0; i + 1 < words.size(); ++i) {
            terms.push_back(words[i] + "_" + words[i + 1]);
        }
        return terms;
    }

    void sync_gpu() {
        if (!gpu_dirty || entries.empty()) return;
        const uint32_t N = uint32_t(entries.size());
        auto& vk = *engine.vk;
        if (N > gpu_capacity) {
            vk.destroy_buffer(d_vecs); vk.destroy_buffer(d_sparse);
            vk.destroy_buffer(d_link_ids); vk.destroy_buffer(d_link_w);
            vk.destroy_buffer(d_base); vk.destroy_buffer(d_out);
            gpu_capacity = std::max(N, gpu_capacity * 2u + 32u);
            d_vecs     = vk.create_buffer(size_t(gpu_capacity) * dim * 4);
            d_sparse   = vk.create_buffer(size_t(gpu_capacity) * 4);
            d_link_ids = vk.create_buffer(size_t(gpu_capacity) * 4 * 4);
            d_link_w   = vk.create_buffer(size_t(gpu_capacity) * 4 * 4);
            d_base     = vk.create_buffer(size_t(gpu_capacity) * 4);
            d_out      = vk.create_buffer(size_t(gpu_capacity) * 4);
        }
        std::vector<float> flat_vecs(size_t(N) * dim);
        for (uint32_t i = 0; i < N; ++i) {
            std::memcpy(flat_vecs.data() + size_t(i) * dim, entries[i].vec.data(), size_t(dim) * 4);
        }
        vk.upload(d_vecs, flat_vecs.data(), flat_vecs.size() * 4);
        vk.upload(d_link_ids, link_ids.data(), link_ids.size() * 4);
        vk.upload(d_link_w, link_weights.data(), link_weights.size() * 4);
        gpu_dirty = false;
    }
};

} // namespace rforge
