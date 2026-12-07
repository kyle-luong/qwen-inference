#include "qwen.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <fstream>
#include <stdexcept>

namespace qwen {
namespace {

using ops::check;

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(status));
}

template <class T>
class Buffer {
public:
    Buffer(std::size_t count, std::size_t& allocated_bytes) {
        check(cudaMalloc(&data, count * sizeof(T)));
        allocated_bytes += count * sizeof(T);
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    operator T*() const { return data; }

private:
    T* data;
};

struct Blas {
    cublasHandle_t handle;
    Blas() { check_blas(cublasCreate(&handle)); }
    ~Blas() { cublasDestroy(handle); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
};

struct Event {
    cudaEvent_t handle;
    Event() { check(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record() { check(cudaEventRecord(handle)); }
    double ms_until(const Event& later) const {
        float ms;
        check(cudaEventElapsedTime(&ms, handle, later.handle));
        return ms;
    }
};

struct Block {
    const float *q_weight, *q_bias, *k_weight, *k_bias, *v_weight, *v_bias, *o_weight;
    const float *gate_weight, *up_weight, *down_weight;
    const float *attention_norm, *mlp_norm;
};

constexpr std::size_t layer_cache_size = std::size_t{max_tokens} * kv_width;

}

// cuBLAS reads row-major w and x as wᵀ and xᵀ, so this computes outᵀ = w · xᵀ.
void ops::multiply(cublasContext* blas, float* out, const float* x, const float* w, int m, int n, int k) {
    const float one = 1, zero = 0;
    check_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w, k, x, k, &zero, out, n));
}

struct Model::State {
    Memory memory{};

    Buffer<int> tokens{max_tokens, memory.workspace};
    Buffer<float> x{max_tokens * width, memory.workspace};
    Buffer<float> normed{max_tokens * width, memory.workspace};
    Buffer<float> q{max_tokens * width, memory.workspace};
    Buffer<float> k{max_tokens * kv_width, memory.workspace};
    Buffer<float> v{max_tokens * kv_width, memory.workspace};
    Buffer<float> scores{std::size_t{max_tokens} * heads * max_tokens, memory.workspace};
    Buffer<float> attended{max_tokens * width, memory.workspace};
    Buffer<float> gate{max_tokens * mlp_width, memory.workspace};
    Buffer<float> up{max_tokens * mlp_width, memory.workspace};
    Buffer<float> sublayer_output{max_tokens * width, memory.workspace};
    Buffer<float> logits{vocabulary, memory.workspace};
    Buffer<int> next{1, memory.workspace};

    Buffer<float> kcache{layers * layer_cache_size, memory.cache};
    Buffer<float> vcache{layers * layer_cache_size, memory.cache};

    Blas blas;
    Event started, prefilled, finished;

    int eos;
    Buffer<float> weights;
    const float* embedding;
    std::array<Block, layers> blocks;
    const float* final_norm;

    State(const std::filesystem::path& dir, const Index& index);
    int forward(std::span<const int> ids, int start, int step, const Trace& trace);
};

Model::State::State(const std::filesystem::path& dir, const Index& index)
    : eos(index.eos), weights(std::filesystem::file_size(dir / "weights.bin") / sizeof(float), memory.weights) {
    std::ifstream in(dir / "weights.bin", std::ios::binary);
    auto tensor = index.tensors.begin();
    const auto load_next = [&] {
        const std::vector<float> values = read_tensor(in, *tensor);
        float* destination = weights + tensor->offset / sizeof(float);
        check(cudaMemcpy(destination, values.data(), tensor->bytes, cudaMemcpyHostToDevice));
        ++tensor;
        return destination;
    };

    embedding = load_next();
    for (Block& block : blocks)
        block = {.q_weight = load_next(), .q_bias = load_next(),
                 .k_weight = load_next(), .k_bias = load_next(),
                 .v_weight = load_next(), .v_bias = load_next(),
                 .o_weight = load_next(),
                 .gate_weight = load_next(), .up_weight = load_next(), .down_weight = load_next(),
                 .attention_norm = load_next(), .mlp_norm = load_next()};
    final_norm = load_next();
}

int Model::State::forward(std::span<const int> ids, int start, int step, const Trace& trace) {
    const int rows = static_cast<int>(ids.size()), last = rows - 1;
    const auto report = [&](std::string_view stage, const float* row, int width) {
        if (!trace) return;
        std::vector<float> host(width);
        check(cudaMemcpy(host.data(), row, width * sizeof(float), cudaMemcpyDeviceToHost));
        trace(step, stage, host);
    };

    check(cudaMemcpy(tokens, ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice));
    ops::embed(x, tokens, embedding, rows);
    report("embedding", x + last * width, width);

    for (int layer = 0; layer < layers; ++layer) {
        const Block& block = blocks[layer];
        float* keys = kcache + layer * layer_cache_size;
        float* values = vcache + layer * layer_cache_size;

        ops::rmsnorm(normed, x, block.attention_norm, rows, width);
        ops::multiply(blas.handle, q, normed, block.q_weight, rows, width, width);
        ops::multiply(blas.handle, k, normed, block.k_weight, rows, kv_width, width);
        ops::multiply(blas.handle, v, normed, block.v_weight, rows, kv_width, width);
        ops::add_bias(q, block.q_bias, rows, width);
        ops::add_bias(k, block.k_bias, rows, kv_width);
        ops::add_bias(v, block.v_bias, rows, kv_width);
        ops::rope(q, k, rows, start);
        ops::store_kv(keys, values, k, v, rows, start);
        ops::attention(attended, q, keys, values, scores, rows, start);
        ops::multiply(blas.handle, sublayer_output, attended, block.o_weight, rows, width, width);
        ops::add(x, sublayer_output, rows * width);
        if (layer == 0) {
            report("block.0.norm", normed + last * width, width);
            report("block.0.query", q + last * width, width);
            report("block.0.key", k + last * kv_width, kv_width);
            report("block.0.attention", sublayer_output + last * width, width);
        }

        ops::rmsnorm(normed, x, block.mlp_norm, rows, width);
        ops::multiply(blas.handle, gate, normed, block.gate_weight, rows, mlp_width, width);
        ops::multiply(blas.handle, up, normed, block.up_weight, rows, mlp_width, width);
        ops::swiglu(gate, gate, up, rows * mlp_width);
        ops::multiply(blas.handle, sublayer_output, gate, block.down_weight, rows, width, mlp_width);
        ops::add(x, sublayer_output, rows * width);
        if (layer == 0) report("block.0.mlp", sublayer_output + last * width, width);
        report("block." + std::to_string(layer), x + last * width, width);
    }

    ops::rmsnorm(normed, x + last * width, final_norm, 1, width);
    report("norm", normed, width);
    ops::multiply(blas.handle, logits, normed, embedding, 1, vocabulary, width);
    report("logits", logits, vocabulary);
    ops::argmax(next, logits, vocabulary);

    int id;
    check(cudaMemcpy(&id, next, sizeof id, cudaMemcpyDeviceToHost));
    if (id < 0) throw std::runtime_error("nonfinite logits");
    return id;
}

Model::Model(const std::filesystem::path& dir) : state(std::make_unique<State>(dir, read_index(dir))) {}
Model::~Model() = default;
Memory Model::memory() const { return state->memory; }

Output Model::generate(std::span<const int> prompt, int count, bool cache, bool stop_at_eos,
                       std::span<const int> forced, Trace trace) {
    check_request(prompt, count);
    if (!forced.empty()) {
        if (stop_at_eos || forced.size() != static_cast<std::size_t>(count - 1))
            throw std::invalid_argument("forced replay needs count-1 IDs and no EOS stopping");
        check_request(forced, 1);
    }

    std::vector<int> ids(prompt.begin(), prompt.end());
    Output output{};
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;

    check(cudaDeviceSynchronize());
    const auto started = Clock::now();
    auto prefilled = started, finished = started;
    state->started.record();
    for (int step = 0; step < count; ++step) {
        const int cached_positions = cache && step > 0 ? static_cast<int>(ids.size()) - 1 : 0;
        const int next = state->forward(std::span(ids).subspan(cached_positions), cached_positions, step, trace);
        finished = Clock::now();
        if (step == 0) {
            prefilled = finished;
            state->prefilled.record();
        }
        output.ids.push_back(next);
        if ((stop_at_eos && next == state->eos) || step == count - 1) break;
        ids.push_back(forced.empty() ? next : forced[step]);
    }
    state->finished.record();
    check(cudaEventSynchronize(state->finished.handle));

    output.prefill_ms = Milliseconds(prefilled - started).count();
    output.decode_ms = Milliseconds(finished - prefilled).count();
    output.prefill_gpu_ms = state->started.ms_until(state->prefilled);
    output.decode_gpu_ms = output.ids.size() > 1 ? state->prefilled.ms_until(state->finished) : 0;
    return output;
}

}
