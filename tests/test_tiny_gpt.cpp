#include "tiny_gpt.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

uint32_t read_u32(std::ifstream& in) {
    uint8_t b[4]{};
    in.read(reinterpret_cast<char*>(b), 4);
    if (!in) throw std::runtime_error("EOF reading u32");
    return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
           (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
}

int32_t read_i32(std::ifstream& in) {
    uint32_t u = read_u32(in);
    int32_t v = 0;
    std::memcpy(&v, &u, 4);
    return v;
}

float read_f32(std::ifstream& in) {
    uint32_t u = read_u32(in);
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

void test_model_metadata(const tiny_gpt::Model& model) {
    const auto& c = model.config();
    check(c.vocab_size == 75, "vocab_size == 75");
    check(c.context == 128, "context == 128");
    check(c.n_layer == 4, "n_layer == 4");
    check(c.n_head == 4, "n_head == 4");
    check(c.d_model == 128, "d_model == 128");
    check(model.num_params() == 813568, "num_params == 813568");

    const std::string sample = "It was a cold night in London, 1891!";
    auto ids = model.encode(sample);
    check(model.decode(ids) == sample, "encode/decode round-trip");
    std::cout << "PASS: test_model_metadata\n";
}

void test_reference_parity(const tiny_gpt::Model& model, const std::string& fixture_path) {
    std::ifstream in(fixture_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open fixture: " + fixture_path);
    }
    char magic[4]{};
    in.read(magic, 4);
    check(std::memcmp(magic, "TREF", 4) == 0, "fixture magic TREF");
    uint32_t version = read_u32(in);
    uint32_t num_cases = read_u32(in);
    uint32_t V = read_u32(in);
    check(version == 1, "fixture version == 1");
    check(V == model.config().vocab_size, "fixture vocab_size matches model");

    float max_np_diff = 0.0f;
    float max_torch_diff = 0.0f;

    tiny_gpt::Session session(model);
    for (uint32_t ci = 0; ci < num_cases; ++ci) {
        uint32_t seq_len = read_u32(in);
        uint32_t num_rows = read_u32(in);
        std::vector<int> ids(seq_len);
        for (uint32_t i = 0; i < seq_len; ++i) {
            ids[i] = read_i32(in);
        }

        session.reset();
        session.forward_sequence(ids);

        for (uint32_t ri = 0; ri < num_rows; ++ri) {
            uint32_t pos = read_u32(in);
            std::vector<float> np_ref(V), torch_ref(V);
            for (uint32_t j = 0; j < V; ++j) np_ref[j] = read_f32(in);
            for (uint32_t j = 0; j < V; ++j) torch_ref[j] = read_f32(in);

            const float* got = session.logits_at(pos);
            for (uint32_t j = 0; j < V; ++j) {
                float d_np = std::fabs(got[j] - np_ref[j]);
                float d_th = std::fabs(got[j] - torch_ref[j]);
                if (d_np > max_np_diff) max_np_diff = d_np;
                if (d_th > max_torch_diff) max_torch_diff = d_th;
            }
        }
    }

    std::cout << std::scientific << std::setprecision(3)
              << "  max abs diff vs NumPy fp32 (same weights): " << max_np_diff << "\n"
              << "  max abs diff vs PyTorch fp32 (pre-fp16):   " << max_torch_diff << "\n";

    check(max_np_diff < 1e-4f, "max abs diff vs NumPy reference < 1e-4");
    check(max_torch_diff < 5e-3f, "max abs diff vs PyTorch fp32 < 5e-3");
    std::cout << "PASS: test_reference_parity\n";
}

void test_kv_cache_and_window(const tiny_gpt::Model& model) {
    auto ids = model.encode("It was a cold night in London, the game is afoot.");
    tiny_gpt::Session s_seq(model);
    tiny_gpt::Session s_inc(model);

    const float* l_seq = s_seq.forward_sequence(ids);
    const float* l_inc = nullptr;
    for (int id : ids) {
        l_inc = s_inc.forward_step(id);
    }

    float max_diff = 0.0f;
    for (uint32_t i = 0; i < model.config().vocab_size; ++i) {
        max_diff = std::max(max_diff, std::fabs(l_seq[i] - l_inc[i]));
    }
    check(max_diff == 0.0f, "incremental forward_step matches forward_sequence exactly");

    // Prefix reuse after editing tail
    auto edited = ids;
    edited.back() = (edited.back() + 1) % static_cast<int>(model.config().vocab_size);
    const float* l_reused = s_seq.forward_sequence(edited);
    tiny_gpt::Session s_fresh(model);
    const float* l_fresh = s_fresh.forward_sequence(edited);
    float edit_diff = 0.0f;
    for (uint32_t i = 0; i < model.config().vocab_size; ++i) {
        edit_diff = std::max(edit_diff, std::fabs(l_reused[i] - l_fresh[i]));
    }
    check(edit_diff == 0.0f, "prefix cache reuse matches fresh pass");

    // Sliding window past context=128
    tiny_gpt::Session s_long(model);
    std::string out = s_long.generate("Holmes ", 160, {.temperature = 0.8f, .top_k = 10, .seed = 7});
    check(out.size() == 160, "generated 160 chars past 128-token context window");
    std::cout << "PASS: test_kv_cache_and_window\n";
}

void test_sampling_determinism(const tiny_gpt::Model& model) {
    tiny_gpt::Session s1(model), s2(model);
    tiny_gpt::SampleOptions opts{.temperature = 0.8f, .top_k = 20, .seed = 12345};
    std::string a = s1.generate("It was a cold night in London, and ", 64, opts);
    std::string b = s2.generate("It was a cold night in London, and ", 64, opts);
    check(a == b, "seeded sampling is deterministic");

    tiny_gpt::Session sg1(model), sg2(model);
    std::string g_temp0 = sg1.generate("Holmes", 32, {.temperature = 0.0f, .top_k = 0, .seed = 1});
    std::string g_topk1 = sg2.generate("Holmes", 32, {.temperature = 1.0f, .top_k = 1, .seed = 999});
    check(g_temp0 == g_topk1, "top_k=1 matches greedy temperature=0");
    std::cout << "PASS: test_sampling_determinism\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = argc > 1 ? argv[1] : "model/sherlock.tgpt";
    std::string fixture_path = argc > 2 ? argv[2] : "tests/fixtures/reference.bin";

    try {
        tiny_gpt::Model model = tiny_gpt::Model::load_file(model_path);
        test_model_metadata(model);
        test_reference_parity(model, fixture_path);
        test_kv_cache_and_window(model);
        test_sampling_determinism(model);
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All tests passed.\n";
    return 0;
}
