#include "qwen.h"

#include <cuda_runtime_api.h>

#include <iostream>
#include <stdexcept>

namespace {

constexpr int bench_count = 32;
constexpr int warmup_pairs = 2;
constexpr int measured_pairs = 10;
constexpr std::size_t cache_bytes_per_position = std::size_t{2} * qwen::layers * qwen::kv_width * sizeof(float);

struct Pair {
    qwen::Output cached, uncached;
    bool match() const { return cached.ids == uncached.ids; }
};

void write_ids(std::span<const int> ids) {
    for (std::size_t i = 0; i < ids.size(); ++i) std::cout << (i ? " " : "") << ids[i];
}

Pair run_pair(qwen::Model& model, std::span<const int> prompt, bool cached_first, std::span<const int> forced) {
    Pair pair;
    for (const bool cache : {cached_first, !cached_first})
        (cache ? pair.cached : pair.uncached) = model.generate(prompt, bench_count, cache, false, forced);
    return pair;
}

void bench(qwen::Model& model, std::span<const int> prompt) {
    cudaDeviceProp device;
    int driver, runtime;
    qwen::ops::check(cudaGetDeviceProperties(&device, 0));
    qwen::ops::check(cudaDriverGetVersion(&driver));
    qwen::ops::check(cudaRuntimeGetVersion(&runtime));
    const qwen::Memory memory = model.memory();
    const std::size_t occupied_positions = prompt.size() + bench_count - 1;

    std::cout.precision(9);
    std::cout << "pair,order,mode,replay,status,prefill_ms,decode_ms,prefill_gpu_ms,decode_gpu_ms,"
                 "weight_bytes,workspace_bytes,cache_bytes,history_bytes,ids,device,cuda_driver,cuda_runtime\n";
    const auto write_pair = [&](int number, bool cached_first, bool replay, const Pair& pair) {
        for (const int order : {0, 1}) {
            const bool cache = cached_first == (order == 0);
            const qwen::Output& output = cache ? pair.cached : pair.uncached;
            std::cout << number << ',' << order << ',' << (cache ? "cached" : "uncached") << ','
                      << replay << ',' << (pair.match() ? "match" : "mismatch") << ','
                      << output.prefill_ms << ',' << output.decode_ms << ','
                      << output.prefill_gpu_ms << ',' << output.decode_gpu_ms << ','
                      << memory.weights << ',' << memory.workspace << ',' << memory.cache << ','
                      << (cache ? occupied_positions * cache_bytes_per_position : 0) << ',';
            write_ids(output.ids);
            std::cout << ',' << device.name << ',' << driver << ',' << runtime << std::endl;
        }
    };

    for (int number = -warmup_pairs; number < measured_pairs; ++number) {
        const bool cached_first = number % 2 == 0;
        const Pair pair = run_pair(model, prompt, cached_first, {});
        if (number < 0) {
            if (!pair.match()) std::cerr << "qwen: modes disagree during warm-up\n";
            continue;
        }
        write_pair(number, cached_first, false, pair);
        if (!pair.match()) {
            const auto forced = std::span(pair.uncached.ids).first(bench_count - 1);
            write_pair(number, cached_first, true, run_pair(model, prompt, cached_first, forced));
        }
    }
}

}

int main(int argc, char** argv) try {
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    const bool benchmark = args.size() == 1 && args[0] == "bench";
    const bool generate = (args.size() == 2 || args.size() == 3) && args[0] == "generate";
    const bool cache = args.size() != 3;
    if (!(benchmark || generate) || (!cache && args[2] != "--no-cache"))
        throw std::invalid_argument("usage: qwen generate N [--no-cache] | qwen bench");

    const int count = benchmark ? bench_count : qwen::parse_decimal(args[1]);
    const std::vector<int> prompt = qwen::read_ids(std::cin);
    qwen::check_request(prompt, count);

    qwen::Model model("artifacts");
    if (benchmark) {
        bench(model, prompt);
    } else {
        write_ids(model.generate(prompt, count, cache).ids);
        std::cout << '\n';
    }
    if (!std::cout.flush()) throw std::runtime_error("cannot write output");
    return 0;
} catch (const std::invalid_argument& error) {
    std::cerr << "qwen: " << error.what() << '\n';
    return 2;
} catch (const std::exception& error) {
    std::cerr << "qwen: " << error.what() << '\n';
    return 1;
}
