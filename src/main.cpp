#include "tiny_gpt.hpp"

#include <cerrno>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <limits>
#include <type_traits>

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

[[noreturn]] void fail(const std::string& message) {
    std::cerr << "Error: " << message << "\n";
    std::exit(2);
}

// Strict decimal parsing: the whole string must be a number, no spaces or trailing characters.
template <typename T>
T parse_integer(const char* flag, const char* value) {
    const std::string text(value);
    errno = 0;
    char* end = nullptr;
    long long parsed = 0;
    unsigned long long uparsed = 0;
    bool ok = false;
    if (!text.empty() && text[0] != '+' && !std::isspace(static_cast<unsigned char>(text[0])) &&
        (std::is_unsigned_v<T> ? text[0] != '-' : true)) {
        if constexpr (std::is_unsigned_v<T>) {
            uparsed = std::strtoull(text.c_str(), &end, 10);
            ok = end == text.c_str() + text.size() && uparsed <= std::numeric_limits<T>::max();
        } else {
            parsed = std::strtoll(text.c_str(), &end, 10);
            ok = end == text.c_str() + text.size() && parsed >= std::numeric_limits<T>::min() &&
                 parsed <= static_cast<long long>(std::numeric_limits<T>::max());
        }
    }
    if (!ok || errno == ERANGE) {
        fail(std::string("invalid value for ") + flag + ": \"" + text + "\" (expected an integer)");
    }
    return std::is_unsigned_v<T> ? static_cast<T>(uparsed) : static_cast<T>(parsed);
}

float parse_temperature(const char* value) {
    const std::string text(value);
    errno = 0;
    char* end = nullptr;
    double out = 0.0;
    if (!text.empty() && !std::isspace(static_cast<unsigned char>(text[0]))) {
        out = std::strtod(text.c_str(), &end);
    }
    if (text.empty() || std::isspace(static_cast<unsigned char>(text[0])) || end != text.c_str() + text.size() || errno == ERANGE || !std::isfinite(out)) {
        fail("invalid value for --temp: \"" + text + "\" (expected a finite number)");
    }
    if (out < 0.0) {
        fail("--temp must be 0 or greater, got \"" + text + "\"");
    }
    return static_cast<float>(out);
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
                fail(std::string("missing value for ") + flag);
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
            const char* value = need("--n");
            n_tokens = parse_integer<int>("--n", value);
            if (n_tokens <= 0) {
                fail(std::string("--n must be greater than 0, got \"") + value + "\"");
            }
        } else if (arg == "--temp" || arg == "--temperature") {
            opts.temperature = parse_temperature(need("--temp"));
        } else if (arg == "--top-k") {
            const char* value = need("--top-k");
            opts.top_k = parse_integer<int>("--top-k", value);
            if (opts.top_k < 0) {
                fail(std::string("--top-k must be 0 or greater, got \"") + value + "\"");
            }
        } else if (arg == "--seed") {
            opts.seed = parse_integer<std::uint64_t>("--seed", need("--seed"));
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
