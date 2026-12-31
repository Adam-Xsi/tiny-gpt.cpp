#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace tiny_gpt {

struct Config {
    uint32_t vocab_size = 0;
    uint32_t context = 0;
    uint32_t n_layer = 0;
    uint32_t n_head = 0;
    uint32_t d_model = 0;
};

struct SampleOptions {
    float temperature = 0.8f;
    int top_k = 0;
    uint64_t seed = 42;
};

struct LayerWeights {
    std::vector<float> ln1;       // [C]
    std::vector<float> qkv;       // [3*C, C]
    std::vector<float> attn_proj; // [C, C]
    std::vector<float> ln2;       // [C]
    std::vector<float> mlp_fc;    // [4*C, C]
    std::vector<float> mlp_proj;  // [C, 4*C]
};

class Model {
public:
    static Model load_file(const std::string& path);
    static Model load_bytes(const uint8_t* data, size_t size);

    const Config& config() const noexcept { return cfg_; }
    const std::string& vocab() const noexcept { return vocab_; }
    uint64_t num_params() const noexcept;

    std::vector<int> encode(std::string_view text) const;
    std::string decode(const std::vector<int>& ids) const;
    char decode_token(int id) const;

    const std::vector<float>& tok_emb() const noexcept { return tok_emb_; }
    const std::vector<float>& pos_emb() const noexcept { return pos_emb_; }
    const std::vector<float>& ln_f() const noexcept { return ln_f_; }
    const std::vector<LayerWeights>& layers() const noexcept { return layers_; }

private:
    Config cfg_{};
    std::string vocab_;
    int char_to_id_[256]{};
    std::vector<float> tok_emb_;
    std::vector<float> pos_emb_;
    std::vector<LayerWeights> layers_;
    std::vector<float> ln_f_;
};

class Session {
public:
    explicit Session(const Model& model);

    void reset();
    size_t length() const noexcept { return ids_.size(); }
    const std::vector<int>& tokens() const noexcept { return ids_; }

    // Append one token and run one causal step. Returns pointer to vocab_size logits.
    // If context is full, slides the window forward by context/4 tokens automatically.
    const float* forward_step(int token_id);

    // Run a sequence of tokens (reuses any matching prefix in the KV cache).
    // Returns pointer to logits for the last token.
    const float* forward_sequence(const std::vector<int>& ids);

    // Access cached logits at a position in [0, length()).
    const float* logits_at(size_t pos) const;

    // Sample next token from logits using temperature (<= 0 means greedy) and optional top_k.
    int sample_next(const float* logits, float temperature, int top_k, std::mt19937_64& rng) const;

    // Generate max_new_tokens characters continuing prompt. Calls on_token for each generated char.
    std::string generate(
        std::string_view prompt,
        int max_new_tokens,
        SampleOptions opts = {},
        const std::function<void(char)>& on_token = nullptr);

private:
    void compute_step(size_t pos, int token_id);

    const Model& model_;
    std::vector<int> ids_;

    // Per-layer KV cache: [L][T * C]
    std::vector<std::vector<float>> k_cache_;
    std::vector<std::vector<float>> v_cache_;

    // Cached logits per position: [T * V]
    std::vector<float> logits_cache_;

    // Scratch buffers
    std::vector<float> x_;
    std::vector<float> norm_;
    std::vector<float> qkv_;
    std::vector<float> attn_out_;
    std::vector<float> proj_out_;
    std::vector<float> mlp_hidden_;
    std::vector<float> scores_;
};

float fp16_to_fp32(uint16_t h) noexcept;

} // namespace tiny_gpt
