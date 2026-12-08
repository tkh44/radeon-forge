#pragma once

#include "common.hpp"

namespace rforge {

// Native zero-dependency C++20 Byte-Level BPE tokenizer for SmolLM2 (tokenizer.json).
// Implements exact Hugging Face Sequence([Digits(individual_digits=true), ByteLevel(use_regex=true)])
// + added special tokens + GPT-2 byte-to-unicode mapping + BPE merge ranks.

class BpeTokenizer {
public:
    static constexpr const char* DEFAULT_SYSTEM =
        "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

    int32_t bos_id = 1;
    int32_t eos_id = 2;
    uint32_t vocab_size = 0;

    std::unordered_map<std::string, int32_t> vocab;
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> special_tokens;
    std::vector<std::string> special_list; // sorted longest-first for greedy matching
    std::unordered_map<std::string, uint32_t> merge_ranks;
    bool split_individual_digits = false;

    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte;

    explicit BpeTokenizer(const fs::path& model_dir) {
        init_byte_tables();
        Json tj = JsonParser::parse(read_file_text(model_dir / "tokenizer.json"));

        // Detect Digits(individual_digits=true) pre-tokenizer
        if (tj.has("pre_tokenizer") && tj.at("pre_tokenizer").is_obj()) {
            const auto& pt = tj.at("pre_tokenizer");
            if (pt.has("pretokenizers") && pt.at("pretokenizers").is_arr()) {
                for (const auto& sub : pt.at("pretokenizers").as_arr()) {
                    if (sub.has("type") && sub.at("type").as_str() == "Digits" &&
                        sub.has("individual_digits") && sub.at("individual_digits").as_bool()) {
                        split_individual_digits = true;
                    }
                }
            }
        }

        // Load vocabulary
        const auto& model = tj.at("model");
        const auto& vobj = model.at("vocab").as_obj();
        int32_t max_id = 0;
        for (const auto& [tok, idv] : vobj) {
            int32_t id = int32_t(idv.as_i64());
            vocab.emplace(tok, id);
            max_id = std::max(max_id, id);
        }

        // Load added/special tokens
        if (tj.has("added_tokens") && tj.at("added_tokens").is_arr()) {
            for (const auto& at : tj.at("added_tokens").as_arr()) {
                int32_t id = int32_t(at.at("id").as_i64());
                std::string content = at.at("content").as_str();
                vocab[content] = id;
                special_tokens[content] = id;
                special_list.push_back(content);
                max_id = std::max(max_id, id);
            }
        }
        std::sort(special_list.begin(), special_list.end(),
                  [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

        vocab_size = uint32_t(max_id + 1);
        id_to_token.resize(vocab_size);
        for (const auto& [tok, id] : vocab) {
            if (id >= 0 && uint32_t(id) < vocab_size) id_to_token[id] = tok;
        }

        if (auto it = vocab.find("<|im_start|>"); it != vocab.end()) bos_id = it->second;
        if (auto it = vocab.find("<|im_end|>"); it != vocab.end()) eos_id = it->second;

        // Load BPE merges
        const auto& merges = model.at("merges").as_arr();
        merge_ranks.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) {
            if (merges[i].is_str()) {
                merge_ranks.emplace(merges[i].as_str(), uint32_t(i));
            } else if (merges[i].is_arr() && merges[i].as_arr().size() == 2) {
                merge_ranks.emplace(merges[i].as_arr()[0].as_str() + " " + merges[i].as_arr()[1].as_str(), uint32_t(i));
            }
        }
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> out;
        size_t pos = 0;
        while (pos < text.size()) {
            // Find earliest matching special token
            size_t best_pos = std::string::npos;
            size_t best_len = 0;
            int32_t best_id = -1;
            for (const auto& sp : special_list) {
                size_t found = text.find(sp, pos);
                if (found != std::string::npos) {
                    if (found < best_pos || (found == best_pos && sp.size() > best_len)) {
                        best_pos = found;
                        best_len = sp.size();
                        best_id = special_tokens.at(sp);
                    }
                }
            }
            if (best_pos == std::string::npos) {
                encode_chunk(std::string_view(text).substr(pos), out);
                break;
            }
            if (best_pos > pos) {
                encode_chunk(std::string_view(text).substr(pos, best_pos - pos), out);
            }
            out.push_back(best_id);
            pos = best_pos + best_len;
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const {
        std::string raw;
        for (int32_t id : ids) {
            if (id < 0 || uint32_t(id) >= vocab_size) continue;
            const std::string& tok = id_to_token[id];
            if (skip_special && special_tokens.count(tok)) continue;
            if (special_tokens.count(tok)) {
                raw += tok;
                continue;
            }
            // Convert GPT-2 byte-level UTF-8 back to raw bytes
            size_t i = 0;
            while (i < tok.size()) {
                uint32_t cp = decode_utf8(tok, i);
                auto it = unicode_to_byte.find(cp);
                if (it != unicode_to_byte.end()) {
                    raw.push_back(char(it->second));
                }
            }
        }
        return raw;
    }

    std::vector<int32_t> history_ids(const std::vector<std::pair<std::string, std::string>>& messages,
                                     const std::string& system_prompt = DEFAULT_SYSTEM) const {
        std::string s = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
        for (const auto& [role, content] : messages) {
            s += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        return encode(s);
    }

    std::vector<int32_t> prompt_ids(const std::string& prompt,
                                    const std::string& system_prompt = DEFAULT_SYSTEM) const {
        return history_ids({{"user", prompt}}, system_prompt);
    }

    std::pair<std::vector<int32_t>, size_t> training_ids(const std::string& prompt,
                                                         const std::string& completion,
                                                         const std::string& system_prompt = DEFAULT_SYSTEM) const {
        auto p = prompt_ids(prompt, system_prompt);
        size_t prompt_len = p.size();
        auto c = encode(completion);
        p.insert(p.end(), c.begin(), c.end());
        p.push_back(eos_id);
        return {std::move(p), prompt_len};
    }

private:
    static void append_cp(std::string& s, uint32_t cp) {
        if (cp < 0x80) {
            s.push_back(char(cp));
        } else if (cp < 0x800) {
            s.push_back(char(0xC0 | (cp >> 6)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(char(0xE0 | (cp >> 12)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        }
    }

    static uint32_t decode_utf8(std::string_view s, size_t& i) {
        uint8_t c0 = uint8_t(s[i++]);
        if (c0 < 0x80) return c0;
        if ((c0 & 0xE0) == 0xC0 && i < s.size()) {
            uint8_t c1 = uint8_t(s[i++]);
            return ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
        }
        if ((c0 & 0xF0) == 0xE0 && i + 1 < s.size()) {
            uint8_t c1 = uint8_t(s[i++]);
            uint8_t c2 = uint8_t(s[i++]);
            return ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
        }
        if ((c0 & 0xF8) == 0xF0 && i + 2 < s.size()) {
            uint8_t c1 = uint8_t(s[i++]);
            uint8_t c2 = uint8_t(s[i++]);
            uint8_t c3 = uint8_t(s[i++]);
            return ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
        }
        return c0;
    }

    void init_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        uint32_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? uint32_t(b) : next_cp++;
            std::string u;
            append_cp(u, cp);
            byte_to_utf8[b] = u;
            unicode_to_byte[cp] = uint8_t(b);
        }
    }

    static bool is_ascii_letter(uint32_t cp) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= 0xC0 && cp != 0xD7 && cp != 0xF7 && cp < 0x2000);
    }
    static bool is_ascii_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
    static bool is_ws(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f'; }

    // GPT-2 ByteLevel regex splitter (after individual_digits split if enabled)
    void gpt2_split(std::string_view sv, std::vector<std::string_view>& pieces) const {
        size_t i = 0, n = sv.size();
        auto peek_cp = [&](size_t idx, size_t& next_idx) -> uint32_t {
            next_idx = idx;
            return decode_utf8(sv, next_idx);
        };
        while (i < n) {
            // 1) English contractions: 's, 't, 're, 've, 'm, 'll, 'd
            if (sv[i] == '\'' && i + 1 < n) {
                char c1 = sv[i + 1];
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    pieces.push_back(sv.substr(i, 2));
                    i += 2;
                    continue;
                }
                if (i + 2 < n) {
                    char c2 = sv[i + 2];
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pieces.push_back(sv.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
            }
            size_t start = i;
            size_t j = i;
            bool lead_space = (sv[i] == ' ');
            if (lead_space && i + 1 < n) {
                size_t after_sp = i + 1;
                size_t k = after_sp;
                uint32_t cp = peek_cp(after_sp, k);
                if (is_ascii_letter(cp)) {
                    j = k;
                    while (j < n) {
                        size_t nxt = j;
                        uint32_t c2 = peek_cp(j, nxt);
                        if (!is_ascii_letter(c2)) break;
                        j = nxt;
                    }
                    pieces.push_back(sv.substr(start, j - start));
                    i = j;
                    continue;
                }
                if (is_ascii_digit(cp)) {
                    j = k;
                    while (j < n && is_ascii_digit(uint8_t(sv[j]))) ++j;
                    pieces.push_back(sv.substr(start, j - start));
                    i = j;
                    continue;
                }
                if (!is_ws(cp)) {
                    j = k;
                    while (j < n) {
                        size_t nxt = j;
                        uint32_t c2 = peek_cp(j, nxt);
                        if (is_ws(c2) || is_ascii_letter(c2) || is_ascii_digit(c2)) break;
                        j = nxt;
                    }
                    pieces.push_back(sv.substr(start, j - start));
                    i = j;
                    continue;
                }
            }
            uint32_t cp = peek_cp(i, j);
            if (is_ascii_letter(cp)) {
                while (j < n) {
                    size_t nxt = j;
                    uint32_t c2 = peek_cp(j, nxt);
                    if (!is_ascii_letter(c2)) break;
                    j = nxt;
                }
                pieces.push_back(sv.substr(start, j - start));
                i = j;
                continue;
            }
            if (is_ascii_digit(cp)) {
                while (j < n && is_ascii_digit(uint8_t(sv[j]))) ++j;
                pieces.push_back(sv.substr(start, j - start));
                i = j;
                continue;
            }
            if (!is_ws(cp)) {
                while (j < n) {
                    size_t nxt = j;
                    uint32_t c2 = peek_cp(j, nxt);
                    if (is_ws(c2) || is_ascii_letter(c2) || is_ascii_digit(c2)) break;
                    j = nxt;
                }
                pieces.push_back(sv.substr(start, j - start));
                i = j;
                continue;
            }
            // Whitespace run: \s+(?!\S)|\s+
            while (j < n && is_ws(uint8_t(sv[j]))) ++j;
            if (j < n && j - start > 1) {
                // Leave last whitespace char to attach to next token
                --j;
            }
            pieces.push_back(sv.substr(start, j - start));
            i = j;
        }
    }

    void encode_chunk(std::string_view sv, std::vector<int32_t>& out) const {
        // Step 1: Digits(individual_digits=true) pre-split if configured
        std::vector<std::string_view> digit_parts;
        if (split_individual_digits) {
            size_t start = 0;
            for (size_t i = 0; i < sv.size(); ++i) {
                if (sv[i] >= '0' && sv[i] <= '9') {
                    if (i > start) digit_parts.push_back(sv.substr(start, i - start));
                    digit_parts.push_back(sv.substr(i, 1));
                    start = i + 1;
                }
            }
            if (start < sv.size()) digit_parts.push_back(sv.substr(start));
        } else {
            digit_parts.push_back(sv);
        }

        // Step 2: ByteLevel GPT-2 regex split + BPE merge
        std::vector<std::string_view> pieces;
        for (auto part : digit_parts) {
            pieces.clear();
            gpt2_split(part, pieces);
            for (auto piece : pieces) {
                bpe_piece(piece, out);
            }
        }
    }

    void bpe_piece(std::string_view raw, std::vector<int32_t>& out) const {
        if (raw.empty()) return;
        std::vector<std::string> word;
        word.reserve(raw.size());
        for (unsigned char b : raw) word.push_back(byte_to_utf8[b]);

        while (word.size() > 1) {
            uint32_t best_rank = UINT32_MAX;
            size_t best_idx = 0;
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                std::string key = word[i] + " " + word[i + 1];
                auto it = merge_ranks.find(key);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_rank == UINT32_MAX) break;
            std::string merged = word[best_idx] + word[best_idx + 1];
            std::vector<std::string> next;
            next.reserve(word.size() - 1);
            for (size_t i = 0; i < word.size(); ) {
                if (i + 1 < word.size() && word[i] == word[best_idx] && word[i + 1] == word[best_idx + 1]) {
                    next.push_back(merged);
                    i += 2;
                } else {
                    next.push_back(word[i]);
                    ++i;
                }
            }
            word = std::move(next);
        }

        for (const auto& sym : word) {
            auto it = vocab.find(sym);
            if (it != vocab.end()) {
                out.push_back(it->second);
            }
        }
    }
};

} // namespace rforge
