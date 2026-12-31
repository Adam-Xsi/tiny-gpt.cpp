#include "tiny_gpt.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>

namespace {

std::unique_ptr<tiny_gpt::Model> g_model;
std::unique_ptr<tiny_gpt::Session> g_session;
const float* g_last_logits = nullptr;
std::mt19937_64 g_rng(42);

} // namespace

extern "C" {

int tgpt_init(const uint8_t* data, size_t size) {
    try {
        g_model = std::make_unique<tiny_gpt::Model>(tiny_gpt::Model::load_bytes(data, size));
        g_session = std::make_unique<tiny_gpt::Session>(*g_model);
        g_last_logits = nullptr;
        return 0;
    } catch (...) {
        g_model.reset();
        g_session.reset();
        g_last_logits = nullptr;
        return 1;
    }
}

void tgpt_reset(uint32_t seed) {
    if (g_session) {
        g_session->reset();
    }
    g_last_logits = nullptr;
    g_rng.seed(static_cast<uint64_t>(seed));
}

int tgpt_prefill(const char* prompt) {
    if (!g_model || !g_session || !prompt) {
        return -1;
    }
    try {
        auto ids = g_model->encode(prompt);
        if (ids.empty()) {
            ids.push_back(0);
        }
        g_last_logits = g_session->forward_sequence(ids);
        return static_cast<int>(ids.size());
    } catch (...) {
        return -1;
    }
}

int tgpt_step(float temperature, int top_k) {
    if (!g_model || !g_session || !g_last_logits) {
        return -1;
    }
    try {
        int next_id = g_session->sample_next(g_last_logits, temperature, top_k, g_rng);
        char ch = g_model->decode_token(next_id);
        g_last_logits = g_session->forward_step(next_id);
        return static_cast<unsigned char>(ch);
    } catch (...) {
        return -1;
    }
}

void tgpt_free() {
    g_session.reset();
    g_model.reset();
    g_last_logits = nullptr;
}

} // extern "C"
