#include "tiny_gpt.hpp"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include <charconv>
#include <cmath>
#include <string_view>
#include <type_traits>

namespace {
template <typename T>
T parse_cli_number(const char* flag, const char* value, bool positive = false) {
    std::string_view s(value);
    T result{};
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), result);
    bool valid = !s.empty() && ec == std::errc{} && end == s.data() + s.size();
    if (valid) {
        if constexpr (std::is_floating_point_v<T>) {
            valid = std::isfinite(result);
        }
        valid = valid && (positive ? result > T{} : result >= T{});
    }
    if (!valid) {
        std::cerr << "Invalid value for " << flag << ": " << value
                  << (positive ? " (expected a finite number greater than 0)" : " (expected a finite nonnegative number)")
                  << "\n";
        std::exit(2);
    }
    return result;
}
}

namespace {

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --model <path>     Path to .tgpt weights (default: model/sherlock.tgpt)\n"
              << "  --prompt <text>    Prompt text (default: \"It was a cold night in London, and \")\n"
              << "  --n <int>          Number of characters to generate (default: 200)\n"
              << "  --temp <float>     Sampling temperature, 0 for greedy (default: 0.8)\n"
              << "  --top-k <int>      Top-k sampling, 0 disables (default: 0)\n"
              << "  --seed <uint64>    RNG seed (default: 42)\n"
              << "  --quiet            Suppress timing summary on stderr\n"
              << "  -h, --help         Show this help\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = "model/sherlock.tgpt";
    std::string prompt = "It was a cold night in London, and ";
    int n_tokens = 200;
    tiny_gpt::SampleOptions opts;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model") {
            model_path = need("--model");
        } else if (arg == "--prompt") {
            prompt = need("--prompt");
        } else if (arg == "--n") {
            n_tokens = parse_cli_number<int>("--n", need("--n"));
        } else if (arg == "--temp" || arg == "--temperature") {
            opts.temperature = decltype(opts.temperature)(parse_cli_number<float>(arg.c_str(), need(arg.c_str())));
        } else if (arg == "--top-k") {
            opts.top_k = decltype(opts.top_k)(parse_cli_number<int>("--top-k", need("--top-k")));
        } else if (arg == "--seed") {
            opts.seed = parse_cli_number<std::remove_cvref_t<decltype(opts.seed)>>("--seed", need("--seed"));
        } else if (arg == "--quiet") {
            quiet = true;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    try {
        tiny_gpt::Model model = tiny_gpt::Model::load_file(model_path);
        tiny_gpt::Session session(model);

        std::cout << prompt << std::flush;
        auto t0 = std::chrono::steady_clock::now();
        session.generate(prompt, n_tokens, opts, [](char ch) {
            std::cout << ch << std::flush;
        });
        auto t1 = std::chrono::steady_clock::now();
        std::cout << "\n";

        if (!quiet && n_tokens > 0) {
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double tok_s = static_cast<double>(n_tokens) / (ms / 1000.0);
            std::cerr << std::fixed << std::setprecision(1)
                      << "[" << n_tokens << " chars in " << ms << " ms ("
                      << tok_s << " tok/s)]\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
