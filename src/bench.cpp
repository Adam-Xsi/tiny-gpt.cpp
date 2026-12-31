#include "tiny_gpt.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string model_path = argc > 1 ? argv[1] : "model/sherlock.tgpt";
    int n_tokens = argc > 2 ? std::stoi(argv[2]) : 200;
    int runs = argc > 3 ? std::stoi(argv[3]) : 7;
    const std::string prompt = "It was a cold night in London, and ";

    tiny_gpt::Model model = tiny_gpt::Model::load_file(model_path);
    tiny_gpt::Session session(model);
    tiny_gpt::SampleOptions opts{.temperature = 0.8f, .top_k = 0, .seed = 42};

    // Warmup
    session.reset();
    (void)session.generate(prompt, n_tokens, opts);

    std::vector<double> times_ms;
    times_ms.reserve(static_cast<size_t>(runs));
    for (int r = 0; r < runs; ++r) {
        session.reset();
        auto t0 = std::chrono::steady_clock::now();
        (void)session.generate(prompt, n_tokens, opts);
        auto t1 = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    std::sort(times_ms.begin(), times_ms.end());
    double median_ms = times_ms[times_ms.size() / 2];
    double tok_s = static_cast<double>(n_tokens) / (median_ms / 1000.0);

    std::cout << std::fixed << std::setprecision(2)
              << "cpp_median_ms=" << median_ms
              << " cpp_tok_s=" << tok_s
              << " tokens=" << n_tokens
              << " runs=" << runs << "\n";
    return 0;
}
