#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct cublasContext;

namespace qwen {

inline constexpr int layers = 24;
inline constexpr int width = 896;
inline constexpr int mlp_width = 4864;
inline constexpr int heads = 14;
inline constexpr int kv_heads = 2;
inline constexpr int head_width = 64;
inline constexpr int kv_width = kv_heads * head_width;
inline constexpr int vocabulary = 151936;
inline constexpr int max_tokens = 2048;
inline constexpr float norm_epsilon = 1e-6f;
inline constexpr float rope_theta = 1e6f;

struct TensorInfo {
    std::string name;
    std::vector<int> shape;
    std::uint64_t offset, bytes;
};
struct Index {
    int eos;
    std::vector<TensorInfo> tensors;  // In weights.bin order.
};

// Invalid files throw std::runtime_error. Invalid requests throw std::invalid_argument.
Index read_index(const std::filesystem::path& dir);
std::vector<float> read_tensor(std::istream& in, const TensorInfo& tensor);
int parse_decimal(std::string_view text);  // -1 unless text is a nonnegative int.
std::vector<int> read_ids(std::istream& in);
void check_request(std::span<const int> prompt, int count);

// GPU times are intervals between stream events and include idle gaps.
struct Output {
    std::vector<int> ids;
    double prefill_ms, decode_ms, prefill_gpu_ms, decode_gpu_ms;
};
struct Memory {
    std::size_t weights, workspace, cache;
};

// Receives the step, the stage name and the stage's final row, which is valid only during the call.
using Trace = std::function<void(int, std::string_view, std::span<const float>)>;

class Model {
public:
    explicit Model(const std::filesystem::path& dir);
    ~Model();
    Memory memory() const;

    // Every call starts a new greedy sequence. `forced` supplies the count-1 inputs that follow the
    // prompt, while Output holds the model's own choices.
    Output generate(std::span<const int> prompt, int count, bool cache = true,
                    bool stop_at_eos = true, std::span<const int> forced = {}, Trace trace = {});

private:
    struct State;
    std::unique_ptr<State> state;
};

// Asynchronous operations on device pointers to row-major arrays. `start` is the absolute position
// of the first row. Shapes:
//   q, attention out: [rows, heads, head_width]
//   k, v:             [rows, kv_heads, head_width]
//   kcache, vcache:   [kv_heads, max_tokens, head_width]
//   scores:           [rows, heads, max_tokens], overwritten
namespace ops {

void check(int cuda_status);

// out[m,n] = x[m,k] · w[n,k]ᵀ
void multiply(cublasContext* blas, float* out, const float* x, const float* w, int m, int n, int k);

void embed(float* out, const int* ids, const float* table, int rows);
void rmsnorm(float* out, const float* x, const float* scale, int rows, int width);
void add_bias(float* x, const float* bias, int rows, int width);
void rope(float* q, float* k, int rows, int start);
void store_kv(float* kcache, float* vcache, const float* k, const float* v, int rows, int start);
void attention(float* out, const float* q, const float* kcache, const float* vcache, float* scores,
               int rows, int start);
void add(float* x, const float* residual, int count);
void swiglu(float* out, const float* gate, const float* up, int count);
// Writes the smallest index of the maximum, or -1 if any logit is not finite.
void argmax(int* out_id, const float* logits, int count);

}
}
