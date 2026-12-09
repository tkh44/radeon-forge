#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <variant>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace rforge {

namespace fs = std::filesystem;

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    static const auto t0 = clk::now();
    return std::chrono::duration<double>(clk::now() - t0).count();
}

// ---------- Half-precision & BFloat16 conversions ----------

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    return std::bit_cast<float>(u);
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

inline uint16_t f32_to_f16(float f) {
    uint32_t x = std::bit_cast<uint32_t>(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rounded = (mant + half_bit + ((mant >> shift) & 1u)) >> shift;
        return uint16_t(sign | rounded);
    }
    if (exp >= 31) {
        if (((x >> 23) & 0xFFu) == 0xFFu && mant != 0) return uint16_t(sign | 0x7E00u);
        return uint16_t(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x800000u) {
        rounded = 0;
        exp += 1;
        if (exp >= 31) return uint16_t(sign | 0x7C00u);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (rounded >> 13));
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(u);
}

// ---------- Q4_0 block quantization (32 weights -> 16 bytes nibbles + 2 bytes fp16 scale) ----------
// Aligned to 20 bytes? No: for GPU 128-bit coalesced loads, we store Q4_0 in split-array SoA layout!
// For each row of `cols` weights (cols % 32 == 0):
//   - packed nibbles: `cols / 2` bytes (uint32_t[cols / 8]), 8 signed-offset-8 4-bit weights per uint32
//   - scales: `cols / 32` fp16 scales (uint16_t)
// That way every GPU lane does pure 128-bit aligned `global_load_b128` on nibbles with ZERO unaligned 18-byte strides!

struct Q4Matrix {
    uint32_t rows = 0;
    uint32_t cols = 0; // multiple of 32
    std::vector<uint32_t> nibbles; // rows * (cols / 8)
    std::vector<uint16_t> scales;  // rows * (cols / 32)
};

inline Q4Matrix quantize_bf16_to_q4(const uint16_t* bf16_data, uint32_t rows, uint32_t cols) {
    if (cols % 32 != 0) throw std::runtime_error("Q4 quantization requires cols % 32 == 0");
    Q4Matrix out;
    out.rows = rows;
    out.cols = cols;
    const size_t blocks_per_row = cols / 32;
    const size_t u32_per_row = cols / 8;
    out.nibbles.resize(size_t(rows) * u32_per_row);
    out.scales.resize(size_t(rows) * blocks_per_row);

    const unsigned n_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    auto worker = [&](uint32_t r0, uint32_t r1) {
        float buf[32];
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* src = bf16_data + size_t(r) * cols;
            uint32_t* dst_q = out.nibbles.data() + size_t(r) * u32_per_row;
            uint16_t* dst_s = out.scales.data() + size_t(r) * blocks_per_row;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = bf16_to_f32(src[b * 32 + i]);
                    buf[i] = v;
                    amax = std::max(amax, std::fabs(v));
                }
                float scale = amax / 7.0f;
                uint16_t s16 = f32_to_f16(scale);
                float d = f16_to_f32(s16);
                float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                dst_s[b] = s16;
                for (int g = 0; g < 4; ++g) {
                    uint32_t word = 0;
                    for (int k = 0; k < 8; ++k) {
                        int q = int(std::lrintf(buf[g * 8 + k] * inv_d)) + 8;
                        q = std::clamp(q, 1, 15); // symmetric [-7, +7] stored as [1, 15]
                        word |= (uint32_t(q) << (k * 4));
                    }
                    dst_q[b * 4 + g] = word;
                }
            }
        }
    };

    if (n_threads <= 1 || rows < 64) {
        worker(0, rows);
    } else {
        std::vector<std::thread> pool;
        uint32_t chunk = (rows + n_threads - 1) / n_threads;
        for (unsigned t = 0; t < n_threads; ++t) {
            uint32_t r0 = t * chunk;
            uint32_t r1 = std::min(rows, r0 + chunk);
            if (r0 < r1) pool.emplace_back(worker, r0, r1);
        }
        for (auto& th : pool) th.join();
    }
    return out;
}

inline void bf16_to_f16_vec(const uint16_t* src, uint16_t* dst, size_t n) {
    const unsigned n_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    if (n < 65536 || n_threads <= 1) {
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_f16(bf16_to_f32(src[i]));
        return;
    }
    std::vector<std::thread> pool;
    size_t chunk = (n + n_threads - 1) / n_threads;
    for (unsigned t = 0; t < n_threads; ++t) {
        size_t i0 = t * chunk;
        size_t i1 = std::min(n, i0 + chunk);
        if (i0 < i1) {
            pool.emplace_back([=] {
                for (size_t i = i0; i < i1; ++i) dst[i] = f32_to_f16(bf16_to_f32(src[i]));
            });
        }
    }
    for (auto& th : pool) th.join();
}

// ---------- Minimal Zero-Dependency JSON Parser ----------

struct Json {
    using Object = std::map<std::string, Json>;
    using Array = std::vector<Json>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> v;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_num() const { return std::holds_alternative<double>(v); }
    bool is_str() const { return std::holds_alternative<std::string>(v); }
    bool is_arr() const { return std::holds_alternative<Array>(v); }
    bool is_obj() const { return std::holds_alternative<Object>(v); }

    bool as_bool() const { return std::get<bool>(v); }
    double as_num() const { return std::get<double>(v); }
    int64_t as_i64() const { return int64_t(std::llround(std::get<double>(v))); }
    const std::string& as_str() const { return std::get<std::string>(v); }
    const Array& as_arr() const { return std::get<Array>(v); }
    const Object& as_obj() const { return std::get<Object>(v); }

    bool has(const std::string& k) const { return is_obj() && as_obj().count(k) > 0; }
    const Json& at(const std::string& k) const { return as_obj().at(k); }
};

class JsonParser {
    const char* s;
    size_t n;
    size_t p = 0;

    JsonParser(const char* s_, size_t n_) : s(s_), n(n_), p(0) {}

    void skip_ws() {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(char(cp));
        } else if (cp < 0x800) {
            out.push_back(char(0xC0 | (cp >> 6)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(char(0xE0 | (cp >> 12)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(char(0xF0 | (cp >> 18)));
            out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        if (p + 4 > n) throw std::runtime_error("Truncated unicode escape in JSON");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else throw std::runtime_error("Invalid hex in JSON unicode escape");
        }
        return v;
    }

    std::string parse_string() {
        if (p >= n || s[p] != '"') throw std::runtime_error("Expected '\"' in JSON");
        ++p;
        std::string out;
        while (p < n) {
            char c = s[p++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p >= n) throw std::runtime_error("Truncated escape in JSON");
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 2 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                            p += 2;
                            uint32_t low = parse_hex4();
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string in JSON");
    }

    Json parse_value() {
        skip_ws();
        if (p >= n) throw std::runtime_error("Unexpected EOF in JSON");
        char c = s[p];
        if (c == '"') return Json{parse_string()};
        if (c == '{') {
            ++p;
            Json::Object obj;
            skip_ws();
            if (p < n && s[p] == '}') { ++p; return Json{std::move(obj)}; }
            while (true) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                if (p >= n || s[p] != ':') throw std::runtime_error("Expected ':' in JSON object");
                ++p;
                obj.emplace(std::move(key), parse_value());
                skip_ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == '}') { ++p; break; }
                throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
            return Json{std::move(obj)};
        }
        if (c == '[') {
            ++p;
            Json::Array arr;
            skip_ws();
            if (p < n && s[p] == ']') { ++p; return Json{std::move(arr)}; }
            while (true) {
                arr.push_back(parse_value());
                skip_ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == ']') { ++p; break; }
                throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
            return Json{std::move(arr)};
        }
        if (c == 't' && p + 4 <= n && std::memcmp(s + p, "true", 4) == 0) { p += 4; return Json{true}; }
        if (c == 'f' && p + 5 <= n && std::memcmp(s + p, "false", 5) == 0) { p += 5; return Json{false}; }
        if (c == 'n' && p + 4 <= n && std::memcmp(s + p, "null", 4) == 0) { p += 4; return Json{nullptr}; }
        char* end = nullptr;
        double val = std::strtod(s + p, &end);
        if (end == s + p) throw std::runtime_error("Invalid token in JSON");
        p = size_t(end - s);
        return Json{val};
    }

public:
    static Json parse(std::string_view sv) {
        JsonParser jp(sv.data(), sv.size());
        return jp.parse_value();
    }
};

inline std::string read_file_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open file: " + path.string());
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (data.size() >= 3 && (unsigned char)data[0] == 0xEF && (unsigned char)data[1] == 0xBB && (unsigned char)data[2] == 0xBF) {
        data.erase(0, 3);
    }
    return data;
}

inline std::vector<uint8_t> read_file_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Failed to open file: " + path.string());
    auto sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0) in.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

// ---------- Memory-Mapped Safetensors Reader ----------

class MMapFile {
#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap = nullptr;
#endif
    const uint8_t* ptr = nullptr;
    size_t sz = 0;

public:
    MMapFile() = default;
    explicit MMapFile(const fs::path& path) { open(path); }
    ~MMapFile() { close(); }
    MMapFile(const MMapFile&) = delete;
    MMapFile& operator=(const MMapFile&) = delete;

    void open(const fs::path& path) {
        close();
#ifdef _WIN32
        hFile = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open file: " + path.string());
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hFile, &li)) throw std::runtime_error("GetFileSizeEx failed");
        sz = size_t(li.QuadPart);
        hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) throw std::runtime_error("CreateFileMappingW failed");
        ptr = static_cast<const uint8_t*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0));
        if (!ptr) throw std::runtime_error("MapViewOfFile failed");
#else
        throw std::runtime_error("MMapFile requires Windows");
#endif
    }

    void close() {
#ifdef _WIN32
        if (ptr) { UnmapViewOfFile(ptr); ptr = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#endif
        sz = 0;
    }

    const uint8_t* data() const { return ptr; }
    size_t size() const { return sz; }
};

struct ModelConfig {
    std::string model_type = "llama";
    uint32_t dim = 0;
    uint32_t q_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t kv_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t max_pos = 0;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool tie_embeddings = true;
};

struct TensorMeta {
    uint32_t shard_idx = 0;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t start = 0;
    uint64_t end = 0;
};

class SafeTensorsModel {
public:
    fs::path dir;
    ModelConfig cfg;
    std::vector<std::unique_ptr<MMapFile>> shards;
    std::vector<uint64_t> data_offsets;
    std::unordered_map<std::string, TensorMeta> tensors;

    explicit SafeTensorsModel(const fs::path& model_dir) : dir(model_dir) {
        Json cj = JsonParser::parse(read_file_text(model_dir / "config.json"));
        if (cj.has("model_type")) cfg.model_type = cj.at("model_type").as_str();
        cfg.dim = uint32_t(cj.at("hidden_size").as_i64());
        cfg.hidden_dim = uint32_t(cj.at("intermediate_size").as_i64());
        cfg.n_layers = uint32_t(cj.at("num_hidden_layers").as_i64());
        cfg.n_heads = uint32_t(cj.at("num_attention_heads").as_i64());
        cfg.n_kv_heads = uint32_t(cj.at("num_key_value_heads").as_i64());
        cfg.head_dim = cj.has("head_dim") ? uint32_t(cj.at("head_dim").as_i64()) : (cfg.dim / cfg.n_heads);
        cfg.q_dim = cfg.n_heads * cfg.head_dim;
        cfg.kv_dim = cfg.head_dim * cfg.n_kv_heads;
        cfg.vocab_size = uint32_t(cj.at("vocab_size").as_i64());
        cfg.max_pos = uint32_t(cj.at("max_position_embeddings").as_i64());
        cfg.rms_eps = float(cj.at("rms_norm_eps").as_num());
        cfg.rope_theta = float(cj.at("rope_theta").as_num());
        cfg.tie_embeddings = cj.has("tie_word_embeddings") ? cj.at("tie_word_embeddings").as_bool() : true;

        std::vector<fs::path> shard_paths;
        if (fs::exists(model_dir / "model.safetensors")) {
            shard_paths.push_back(model_dir / "model.safetensors");
        } else if (fs::exists(model_dir / "model.safetensors.index.json")) {
            Json ij = JsonParser::parse(read_file_text(model_dir / "model.safetensors.index.json"));
            std::map<std::string, bool> seen;
            for (const auto& [k, v] : ij.at("weight_map").as_obj()) {
                seen[v.as_str()] = true;
            }
            for (const auto& [fname, _] : seen) {
                shard_paths.push_back(model_dir / fname);
            }
        } else {
            throw std::runtime_error("No model.safetensors or model.safetensors.index.json in " + model_dir.string());
        }

        for (uint32_t si = 0; si < uint32_t(shard_paths.size()); ++si) {
            auto mm = std::make_unique<MMapFile>(shard_paths[si]);
            if (mm->size() < 8) throw std::runtime_error("Truncated safetensors: " + shard_paths[si].string());
            uint64_t header_len = 0;
            std::memcpy(&header_len, mm->data(), 8);
            uint64_t doff = 8 + header_len;
            if (doff > mm->size()) throw std::runtime_error("Invalid safetensors header length");
            Json hj = JsonParser::parse(std::string_view(reinterpret_cast<const char*>(mm->data() + 8), header_len));
            for (const auto& [name, info] : hj.as_obj()) {
                if (name == "__metadata__") continue;
                TensorMeta m;
                m.shard_idx = si;
                m.dtype = info.at("dtype").as_str();
                for (const auto& d : info.at("shape").as_arr()) m.shape.push_back(uint64_t(d.as_i64()));
                const auto& offs = info.at("data_offsets").as_arr();
                m.start = uint64_t(offs[0].as_i64());
                m.end = uint64_t(offs[1].as_i64());
                tensors.emplace(name, std::move(m));
            }
            shards.push_back(std::move(mm));
            data_offsets.push_back(doff);
        }
    }

    bool has_tensor(const std::string& name) const {
        return tensors.count(name) > 0;
    }

    const uint16_t* bf16_ptr(const std::string& name, size_t expected_elems) const {
        const auto& m = tensors.at(name);
        if (m.dtype != "BF16") throw std::runtime_error("Expected BF16 tensor: " + name);
        if ((m.end - m.start) != expected_elems * 2) throw std::runtime_error("Unexpected tensor size: " + name);
        return reinterpret_cast<const uint16_t*>(shards[m.shard_idx]->data() + data_offsets[m.shard_idx] + m.start);
    }
};

} // namespace rforge
