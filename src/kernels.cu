#include "qwen.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace qwen::ops {
namespace {

constexpr int block_size = 256;

int blocks_for(int threads) { return (threads + block_size - 1) / block_size; }

__device__ int global_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }

template <class T, class Combine>
__device__ T reduce_block(T* shared, T value, Combine combine) {
    shared[threadIdx.x] = value;
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        __syncthreads();
        if (threadIdx.x < half)
            shared[threadIdx.x] = combine(shared[threadIdx.x], shared[threadIdx.x + half]);
    }
    __syncthreads();
    const T result = shared[0];
    __syncthreads();  // The caller may overwrite `shared` once every thread has read the result.
    return result;
}

__device__ float block_sum(float* shared, float value) {
    return reduce_block(shared, value, [](float a, float b) { return a + b; });
}

__device__ float block_max(float* shared, float value) {
    return reduce_block(shared, value, [](float a, float b) { return fmaxf(a, b); });
}

__global__ void embed_kernel(float* out, const int* ids, const float* table, int count) {
    const int i = global_thread();
    if (i < count) out[i] = table[ids[i / width] * width + i % width];
}

__global__ void rmsnorm_kernel(float* out, const float* x, const float* scale, int width) {
    __shared__ float shared[block_size];
    const int row = blockIdx.x;
    x += row * width;
    out += row * width;

    float squares = 0;
    for (int i = threadIdx.x; i < width; i += block_size) squares += x[i] * x[i];
    const float mean_square = block_sum(shared, squares) / width;
    const float inverse_rms = 1 / sqrtf(mean_square + norm_epsilon);
    for (int i = threadIdx.x; i < width; i += block_size) out[i] = scale[i] * (x[i] * inverse_rms);
}

__global__ void add_bias_kernel(float* x, const float* bias, int count, int width) {
    const int i = global_thread();
    if (i < count) x[i] += bias[i % width];
}

struct Frequencies {
    float value[head_width / 2];
};

__global__ void rope_kernel(float* x, Frequencies frequencies, int rows, int head_count, int start) {
    constexpr int half = head_width / 2;
    const int i = global_thread();
    if (i >= rows * head_count * half) return;
    const int d = i % half, vector = i / half, row = vector / head_count;

    const float angle = (start + row) * frequencies.value[d];
    const float cosine = cosf(angle), sine = sinf(angle);
    float& first = x[vector * head_width + d];
    float& second = x[vector * head_width + d + half];
    const float a = first, b = second;
    first = a * cosine - b * sine;
    second = a * sine + b * cosine;
}

__global__ void store_kv_kernel(float* kcache, float* vcache, const float* k, const float* v, int rows, int start) {
    const int i = global_thread();
    if (i >= rows * kv_width) return;
    const int row = i / kv_width, head = i % kv_width / head_width, d = i % head_width;
    const int slot = (head * max_tokens + start + row) * head_width + d;
    kcache[slot] = k[i];
    vcache[slot] = v[i];
}

__global__ void attention_kernel(float* out, const float* q, const float* kcache, const float* vcache,
                                 float* scores, int start) {
    __shared__ float shared[block_size];
    const int thread = threadIdx.x;
    const int query_index = blockIdx.x;
    const int row = query_index / heads, head = query_index % heads;
    const int kv_head = head / (heads / kv_heads);
    const int visible_positions = start + row + 1;

    const float* query = q + query_index * head_width;
    const float* keys = kcache + kv_head * max_tokens * head_width;
    const float* values = vcache + kv_head * max_tokens * head_width;
    float* weights = scores + query_index * max_tokens;

    float max_score = -INFINITY;
    for (int position = thread; position < visible_positions; position += block_size) {
        float dot = 0;
        for (int d = 0; d < head_width; ++d) dot += query[d] * keys[position * head_width + d];
        weights[position] = dot / sqrtf(head_width);
        max_score = fmaxf(max_score, weights[position]);
    }
    max_score = block_max(shared, max_score);

    float total = 0;
    for (int position = thread; position < visible_positions; position += block_size) {
        weights[position] = expf(weights[position] - max_score);
        total += weights[position];
    }
    total = block_sum(shared, total);  // Its barriers also publish `weights` to the block.

    constexpr int groups = block_size / head_width;
    const int group = thread / head_width, d = thread % head_width;
    float weighted_sum = 0;
    for (int position = group; position < visible_positions; position += groups)
        weighted_sum += weights[position] * values[position * head_width + d];
    shared[thread] = weighted_sum;
    __syncthreads();
    if (group == 0) {
        for (int other = 1; other < groups; ++other) weighted_sum += shared[other * head_width + d];
        out[query_index * head_width + d] = weighted_sum / total;
    }
}

__global__ void add_kernel(float* x, const float* residual, int count) {
    const int i = global_thread();
    if (i < count) x[i] += residual[i];
}

__global__ void swiglu_kernel(float* out, const float* gate, const float* up, int count) {
    const int i = global_thread();
    if (i >= count) return;
    const float silu = gate[i] / (1 + expf(-gate[i]));
    out[i] = silu * up[i];
}

constexpr int argmax_block_size = 1024;

struct Candidate {
    float logit;
    int id;
};

__device__ Candidate better(Candidate a, Candidate b) {
    return b.logit > a.logit || (b.logit == a.logit && b.id < a.id) ? b : a;
}

__global__ void argmax_kernel(int* out_id, const float* logits, int count) {
    __shared__ Candidate shared[argmax_block_size];
    constexpr Candidate nonfinite{INFINITY, -1};
    Candidate best{-INFINITY, count};
    for (int i = threadIdx.x; i < count; i += argmax_block_size)
        best = better(best, isfinite(logits[i]) ? Candidate{logits[i], i} : nonfinite);
    best = reduce_block(shared, best, better);
    if (threadIdx.x == 0) *out_id = best.id;
}

}

void check(int cuda_status) {
    if (cuda_status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(static_cast<cudaError_t>(cuda_status)));
}

void embed(float* out, const int* ids, const float* table, int rows) {
    embed_kernel<<<blocks_for(rows * width), block_size>>>(out, ids, table, rows * width);
    check(cudaGetLastError());
}

void rmsnorm(float* out, const float* x, const float* scale, int rows, int width) {
    rmsnorm_kernel<<<rows, block_size>>>(out, x, scale, width);
    check(cudaGetLastError());
}

void add_bias(float* x, const float* bias, int rows, int width) {
    add_bias_kernel<<<blocks_for(rows * width), block_size>>>(x, bias, rows * width, width);
    check(cudaGetLastError());
}

void rope(float* q, float* k, int rows, int start) {
    // Large positions amplify any difference from PyTorch's FP32 frequencies.
    Frequencies frequencies;
    for (int d = 0; d < head_width / 2; ++d)
        frequencies.value[d] = 1.0f / std::pow(rope_theta, static_cast<float>(2 * d) / head_width);

    rope_kernel<<<blocks_for(rows * width / 2), block_size>>>(q, frequencies, rows, heads, start);
    check(cudaGetLastError());
    rope_kernel<<<blocks_for(rows * kv_width / 2), block_size>>>(k, frequencies, rows, kv_heads, start);
    check(cudaGetLastError());
}

void store_kv(float* kcache, float* vcache, const float* k, const float* v, int rows, int start) {
    store_kv_kernel<<<blocks_for(rows * kv_width), block_size>>>(kcache, vcache, k, v, rows, start);
    check(cudaGetLastError());
}

void attention(float* out, const float* q, const float* kcache, const float* vcache, float* scores,
               int rows, int start) {
    attention_kernel<<<rows * heads, block_size>>>(out, q, kcache, vcache, scores, start);
    check(cudaGetLastError());
}

void add(float* x, const float* residual, int count) {
    add_kernel<<<blocks_for(count), block_size>>>(x, residual, count);
    check(cudaGetLastError());
}

void swiglu(float* out, const float* gate, const float* up, int count) {
    swiglu_kernel<<<blocks_for(count), block_size>>>(out, gate, up, count);
    check(cudaGetLastError());
}

void argmax(int* out_id, const float* logits, int count) {
    argmax_kernel<<<1, argmax_block_size>>>(out_id, logits, count);
    check(cudaGetLastError());
}

}
