#include "tiny_gpt.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace tiny_gpt {

namespace {

constexpr float kLayerNormEps = 1e-5f;
constexpr float kGeluCoeff = 0.7978845608028654f; // sqrt(2 / pi)

uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

float read_f32_le(const uint8_t* p) noexcept {
    uint32_t bits = read_u32_le(p);
    float val = 0.0f;
    std::memcpy(&val, &bits, sizeof(float));
    return val;
}

size_t align4(size_t offset) noexcept {
    return (offset + 3u) & ~size_t{3u};
}

std::vector<float> read_tensor_f16(const uint8_t* data, size_t size, size_t& offset, size_t count) {
    offset = align4(offset);
    size_t bytes = count * 2u;
    if (offset > size || bytes > size - offset) {
        throw std::runtime_error("Unexpected EOF while reading float16 tensor");
    }
    std::vector<float> out(count);
    const uint8_t* p = data + offset;
    for (size_t i = 0; i < count; ++i) {
        out[i] = fp16_to_fp32(read_u16_le(p + i * 2u));
    }
    offset += bytes;
    return out;
}

std::vector<float> read_tensor_f32(const uint8_t* data, size_t size, size_t& offset, size_t count) {
    offset = align4(offset);
    size_t bytes = count * 4u;
    if (offset > size || bytes > size - offset) {
        throw std::runtime_error("Unexpected EOF while reading float32 tensor");
    }
    std::vector<float> out(count);
    const uint8_t* p = data + offset;
    for (size_t i = 0; i < count; ++i) {
        out[i] = read_f32_le(p + i * 4u);
    }
    offset += bytes;
    return out;
}

// out[rows] = W[rows x cols] * x[cols]
void matvec(float* out, const float* W, const float* x, size_t rows, size_t cols) noexcept {
    for (size_t r = 0; r < rows; ++r) {
        const float* row = W + r * cols;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        size_t c = 0;
        for (; c + 3 < cols; c += 4) {
            s0 += row[c] * x[c];
            s1 += row[c + 1] * x[c + 1];
            s2 += row[c + 2] * x[c + 2];
            s3 += row[c + 3] * x[c + 3];
        }
        float sum = (s0 + s1) + (s2 + s3);
        for (; c < cols; ++c) {
            sum += row[c] * x[c];
        }
        out[r] = sum;
    }
}

void layer_norm(float* out, const float* x, const float* gain, size_t n) noexcept {
    float mean = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        mean += x[i];
    }
    mean /= static_cast<float>(n);

    float var = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv_std = 1.0f / std::sqrt(var / static_cast<float>(n) + kLayerNormEps);

    for (size_t i = 0; i < n; ++i) {
        out[i] = (x[i] - mean) * inv_std * gain[i];
    }
}

inline float gelu_tanh(float v) noexcept {
    return 0.5f * v * (1.0f + std::tanh(kGeluCoeff * (v + 0.044715f * v * v * v)));
}

} // namespace

float fp16_to_fp32(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            // Subnormal float16 -> normal float32
            exp = 1;
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

Model Model::load_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Failed to open model file: " + path);
    }
    std::streamsize sz = in.tellg();
    if (sz < 32) {
        throw std::runtime_error("Model file is too small: " + path);
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed to read model file: " + path);
    }
    return load_bytes(buf.data(), buf.size());
}

Model Model::load_bytes(const uint8_t* data, size_t size) {
    if (!data || size < 32) {
        throw std::runtime_error("Invalid model buffer");
    }
    if (std::memcmp(data, "TGPT", 4) != 0) {
        throw std::runtime_error("Invalid TGPT magic header");
    }
    uint32_t version = read_u32_le(data + 4);
    if (version != 1) {
        throw std::runtime_error("Unsupported TGPT version: " + std::to_string(version));
    }

    Model m;
    m.cfg_.vocab_size = read_u32_le(data + 8);
    m.cfg_.context = read_u32_le(data + 12);
    m.cfg_.n_layer = read_u32_le(data + 16);
    m.cfg_.n_head = read_u32_le(data + 20);
    m.cfg_.d_model = read_u32_le(data + 24);
    uint32_t vocab_len = read_u32_le(data + 28);

    if (m.cfg_.vocab_size == 0 || m.cfg_.context == 0 || m.cfg_.n_layer == 0 ||
        m.cfg_.n_head == 0 || m.cfg_.d_model == 0 || (m.cfg_.d_model % m.cfg_.n_head) != 0) {
        throw std::runtime_error("Invalid model configuration in header");
    }
    if (vocab_len != m.cfg_.vocab_size) {
        throw std::runtime_error("Vocab length mismatch");
    }

    size_t offset = 32;
    if (vocab_len > size - offset) {
        throw std::runtime_error("Unexpected EOF while reading vocabulary");
    }
    m.vocab_.assign(reinterpret_cast<const char*>(data + offset), vocab_len);
    offset += vocab_len;

    std::fill(std::begin(m.char_to_id_), std::end(m.char_to_id_), -1);
    for (size_t i = 0; i < m.vocab_.size(); ++i) {
        m.char_to_id_[static_cast<unsigned char>(m.vocab_[i])] = static_cast<int>(i);
    }

    const size_t V = m.cfg_.vocab_size;
    const size_t T = m.cfg_.context;
    const size_t L = m.cfg_.n_layer;
    const size_t C = m.cfg_.d_model;

    m.tok_emb_ = read_tensor_f16(data, size, offset, V * C);
    m.pos_emb_ = read_tensor_f16(data, size, offset, T * C);

    m.layers_.resize(L);
    for (size_t l = 0; l < L; ++l) {
        auto& layer = m.layers_[l];
        layer.ln1 = read_tensor_f32(data, size, offset, C);
        layer.qkv = read_tensor_f16(data, size, offset, 3u * C * C);
        layer.attn_proj = read_tensor_f16(data, size, offset, C * C);
        layer.ln2 = read_tensor_f32(data, size, offset, C);
        layer.mlp_fc = read_tensor_f16(data, size, offset, 4u * C * C);
        layer.mlp_proj = read_tensor_f16(data, size, offset, C * 4u * C);
    }
    m.ln_f_ = read_tensor_f32(data, size, offset, C);

    return m;
}

uint64_t Model::num_params() const noexcept {
    uint64_t total = tok_emb_.size() + pos_emb_.size() + ln_f_.size();
    for (const auto& l : layers_) {
        total += l.ln1.size() + l.qkv.size() + l.attn_proj.size();
        total += l.ln2.size() + l.mlp_fc.size() + l.mlp_proj.size();
    }
    return total;
}

std::vector<int> Model::encode(std::string_view text) const {
    std::vector<int> ids;
    ids.reserve(text.size());
    for (char ch : text) {
        int id = char_to_id_[static_cast<unsigned char>(ch)];
        if (id >= 0) {
            ids.push_back(id);
        }
    }
    return ids;
}

std::string Model::decode(const std::vector<int>& ids) const {
    std::string out;
    out.reserve(ids.size());
    for (int id : ids) {
        out.push_back(decode_token(id));
    }
    return out;
}

char Model::decode_token(int id) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) {
        throw std::out_of_range("Token id out of vocabulary range");
    }
    return vocab_[static_cast<size_t>(id)];
}

Session::Session(const Model& model) : model_(model) {
    const auto& c = model_.config();
    const size_t L = c.n_layer;
    const size_t T = c.context;
    const size_t C = c.d_model;
    const size_t V = c.vocab_size;

    k_cache_.resize(L, std::vector<float>(T * C, 0.0f));
    v_cache_.resize(L, std::vector<float>(T * C, 0.0f));
    logits_cache_.resize(T * V, 0.0f);

    x_.resize(C);
    norm_.resize(C);
    qkv_.resize(3u * C);
    attn_out_.resize(C);
    proj_out_.resize(C);
    mlp_hidden_.resize(4u * C);
    scores_.resize(T);
}

void Session::reset() {
    ids_.clear();
}

void Session::compute_step(size_t pos, int token_id) {
    const auto& c = model_.config();
    const size_t C = c.d_model;
    const size_t H = c.n_head;
    const size_t D = C / H;
    const size_t V = c.vocab_size;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    const float* tok = model_.tok_emb().data() + static_cast<size_t>(token_id) * C;
    const float* p_emb = model_.pos_emb().data() + pos * C;
    for (size_t i = 0; i < C; ++i) {
        x_[i] = tok[i] + p_emb[i];
    }

    const auto& layers = model_.layers();
    for (size_t l = 0; l < layers.size(); ++l) {
        const auto& lw = layers[l];

        // Pre-LN + QKV projection
        layer_norm(norm_.data(), x_.data(), lw.ln1.data(), C);
        matvec(qkv_.data(), lw.qkv.data(), norm_.data(), 3u * C, C);

        const float* q = qkv_.data();
        const float* k_cur = qkv_.data() + C;
        const float* v_cur = qkv_.data() + 2u * C;

        float* kc = k_cache_[l].data();
        float* vc = v_cache_[l].data();
        std::memcpy(kc + pos * C, k_cur, C * sizeof(float));
        std::memcpy(vc + pos * C, v_cur, C * sizeof(float));

        // Multi-head causal self-attention
        for (size_t h = 0; h < H; ++h) {
            const float* qh = q + h * D;
            float max_score = -std::numeric_limits<float>::infinity();
            for (size_t t = 0; t <= pos; ++t) {
                const float* kh = kc + t * C + h * D;
                float dot = 0.0f;
                for (size_t d = 0; d < D; ++d) {
                    dot += qh[d] * kh[d];
                }
                float sc = dot * inv_sqrt_d;
                scores_[t] = sc;
                if (sc > max_score) {
                    max_score = sc;
                }
            }

            float sum = 0.0f;
            for (size_t t = 0; t <= pos; ++t) {
                scores_[t] = std::exp(scores_[t] - max_score);
                sum += scores_[t];
            }
            float inv_sum = 1.0f / sum;

            float* ah = attn_out_.data() + h * D;
            std::fill(ah, ah + D, 0.0f);
            for (size_t t = 0; t <= pos; ++t) {
                float w = scores_[t] * inv_sum;
                const float* vh = vc + t * C + h * D;
                for (size_t d = 0; d < D; ++d) {
                    ah[d] += w * vh[d];
                }
            }
        }

        // Output projection + residual
        matvec(proj_out_.data(), lw.attn_proj.data(), attn_out_.data(), C, C);
        for (size_t i = 0; i < C; ++i) {
            x_[i] += proj_out_[i];
        }

        // Pre-LN + 4x MLP with GELU + residual
        layer_norm(norm_.data(), x_.data(), lw.ln2.data(), C);
        matvec(mlp_hidden_.data(), lw.mlp_fc.data(), norm_.data(), 4u * C, C);
        for (size_t i = 0; i < 4u * C; ++i) {
            mlp_hidden_[i] = gelu_tanh(mlp_hidden_[i]);
        }
        matvec(proj_out_.data(), lw.mlp_proj.data(), mlp_hidden_.data(), C, 4u * C);
        for (size_t i = 0; i < C; ++i) {
            x_[i] += proj_out_[i];
        }
    }

    // Final LN + tied output embedding head
    layer_norm(norm_.data(), x_.data(), model_.ln_f().data(), C);
    float* out_logits = logits_cache_.data() + pos * V;
    matvec(out_logits, model_.tok_emb().data(), norm_.data(), V, C);
}

const float* Session::forward_step(int token_id) {
    const size_t T = model_.config().context;
    const size_t V = model_.config().vocab_size;
    if (token_id < 0 || static_cast<size_t>(token_id) >= V) {
        throw std::out_of_range("Token id out of range in forward_step");
    }

    if (ids_.size() == T) {
        // Slide context window forward by T/4 tokens
        size_t drop = std::max<size_t>(1, T / 4);
        std::vector<int> kept(ids_.begin() + static_cast<std::ptrdiff_t>(drop), ids_.end());
        ids_.clear();
        for (size_t i = 0; i < kept.size(); ++i) {
            ids_.push_back(kept[i]);
            compute_step(i, kept[i]);
        }
    }

    size_t pos = ids_.size();
    ids_.push_back(token_id);
    compute_step(pos, token_id);
    return logits_cache_.data() + pos * V;
}

const float* Session::forward_sequence(const std::vector<int>& ids) {
    if (ids.empty()) {
        throw std::invalid_argument("forward_sequence requires at least one token");
    }
    const size_t T = model_.config().context;
    const size_t V = model_.config().vocab_size;

    // Keep only the last T tokens if prompt exceeds context
    size_t start = ids.size() > T ? (ids.size() - T) : 0;
    size_t len = ids.size() - start;

    // Reuse any matching prefix already in the KV cache
    size_t shared = 0;
    while (shared < ids_.size() && shared < len && ids_[shared] == ids[start + shared]) {
        ++shared;
    }

    ids_.resize(shared);
    for (size_t i = shared; i < len; ++i) {
        int tok = ids[start + i];
        if (tok < 0 || static_cast<size_t>(tok) >= V) {
            throw std::out_of_range("Token id out of range in forward_sequence");
        }
        ids_.push_back(tok);
        compute_step(i, tok);
    }

    return logits_cache_.data() + (len - 1) * V;
}

const float* Session::logits_at(size_t pos) const {
    if (pos >= ids_.size()) {
        throw std::out_of_range("Position out of range in logits_at");
    }
    return logits_cache_.data() + pos * model_.config().vocab_size;
}

int Session::sample_next(
    const float* logits,
    float temperature,
    int top_k,
    std::mt19937_64& rng) const {
    const size_t V = model_.config().vocab_size;

    if (temperature <= 0.0f) {
        size_t best = 0;
        for (size_t i = 1; i < V; ++i) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return static_cast<int>(best);
    }

    std::vector<std::pair<float, int>> items;
    items.reserve(V);
    for (size_t i = 0; i < V; ++i) {
        items.emplace_back(logits[i] / temperature, static_cast<int>(i));
    }

    size_t keep = V;
    if (top_k > 0 && static_cast<size_t>(top_k) < V) {
        keep = static_cast<size_t>(top_k);
        std::partial_sort(
            items.begin(),
            items.begin() + static_cast<std::ptrdiff_t>(keep),
            items.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        items.resize(keep);
    }

    float max_v = -std::numeric_limits<float>::infinity();
    for (const auto& kv : items) {
        if (kv.first > max_v) {
            max_v = kv.first;
        }
    }

    double sum = 0.0;
    std::vector<double> probs(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(items[i].first - max_v));
        sum += probs[i];
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(rng) * sum;
    for (size_t i = 0; i < probs.size(); ++i) {
        r -= probs[i];
        if (r <= 0.0) {
            return items[i].second;
        }
    }
    return items.back().second;
}

std::string Session::generate(
    std::string_view prompt,
    int max_new_tokens,
    SampleOptions opts,
    const std::function<void(char)>& on_token) {
    std::vector<int> prompt_ids = model_.encode(prompt);
    if (prompt_ids.empty()) {
        // Seed with space or newline if prompt has no in-vocab characters
        prompt_ids.push_back(0);
    }

    const float* logits = forward_sequence(prompt_ids);
    std::mt19937_64 rng(opts.seed);

    std::string generated;
    generated.reserve(static_cast<size_t>(std::max(0, max_new_tokens)));
    for (int step = 0; step < max_new_tokens; ++step) {
        int next_id = sample_next(logits, opts.temperature, opts.top_k, rng);
        char ch = model_.decode_token(next_id);
        generated.push_back(ch);
        if (on_token) {
            on_token(ch);
        }
        if (step + 1 < max_new_tokens) {
            logits = forward_step(next_id);
        }
    }
    return generated;
}

} // namespace tiny_gpt
