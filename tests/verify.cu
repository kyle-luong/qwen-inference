#include "../src/qwen.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>

namespace fs = std::filesystem;
namespace ops = qwen::ops;

int failures = 0;

template <class Action>
void run(const std::string& name, Action action) {
    try {
        action();
        std::cout << "ok   " << name << std::endl;
    } catch (const std::exception& error) {
        std::cout << "FAIL " << name << ": " << error.what() << std::endl;
        ++failures;
    }
}

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

class Fixture {
public:
    explicit Fixture(const std::string& name) : dir(fs::path("artifacts/ref") / name) {
        std::ifstream in(dir / "index.tsv");
        require(in.good(), "missing fixture " + dir.string());
        std::string array, file;
        for (std::uint64_t count; in >> array >> count >> file;) files[array] = {count, file};
    }
    std::vector<int> ids(const std::string& name) const {
        std::ifstream in(dir / (name + ".txt"));
        require(in.good(), "missing " + (dir / name).string());
        return qwen::read_ids(in);
    }
    std::vector<float> array(const std::string& name) const {
        const auto& [count, file] = files.at(name);
        std::ifstream in(dir / file, std::ios::binary);
        return qwen::read_tensor(in, {name, {}, 0, count * sizeof(float)});
    }

    fs::path dir;
    std::map<std::string, std::pair<std::uint64_t, std::string>> files;
};

template <class T>
class Device {
public:
    explicit Device(const std::vector<T>& host) : size(host.size()) {
        ops::check(cudaMalloc(&data, size * sizeof(T)));
        ops::check(cudaMemcpy(data, host.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    operator T*() const { return data; }
    std::vector<T> host() const {
        std::vector<T> copy(size);
        ops::check(cudaMemcpy(copy.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
        return copy;
    }

private:
    T* data = nullptr;
    std::size_t size;
};

void compare_elements(const std::vector<float>& actual, const std::vector<float>& expected) {
    require(actual.size() == expected.size(), "size mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float tolerance = 1e-5f + 1e-4f * std::abs(expected[i]);
        const bool close = std::abs(actual[i] - expected[i]) <= tolerance;
        if (!close)
            throw std::runtime_error("element " + std::to_string(i) + ": expected " +
                                     std::to_string(expected[i]) + ", got " + std::to_string(actual[i]));
    }
}

void test_multiply(cublasHandle_t blas, int m, int n, int k) {
    std::mt19937 random(0);
    std::uniform_int_distribution<int> small_integers(-8, 8);
    std::vector<float> x(m * k), w(n * k), expected(m * n);
    for (float& value : x) value = small_integers(random);
    for (float& value : w) value = small_integers(random);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            for (int l = 0; l < k; ++l) expected[i * n + j] += x[i * k + l] * w[j * k + l];
    const Device<float> out(std::vector<float>(m * n, NAN));
    ops::multiply(blas, out, Device<float>(x), Device<float>(w), m, n, k);
    compare_elements(out.host(), expected);
}

void test_attention(const std::string& name) {
    const Fixture fixture(name);
    const std::vector<int> shape = fixture.ids("shape");
    const int rows = shape.at(0), start = shape.at(1);
    const std::vector<float> expected = fixture.array("out");
    const Device<float> out(std::vector<float>(expected.size()));
    const Device<float> scores(std::vector<float>(rows * qwen::heads * qwen::max_tokens));
    ops::attention(out, Device<float>(fixture.array("q")), Device<float>(fixture.array("kcache")),
                   Device<float>(fixture.array("vcache")), scores, rows, start);
    compare_elements(out.host(), expected);
}

void test_newest_token_affects_only_its_own_row() {
    const Fixture fixture("attention.full");
    const int rows = fixture.ids("shape").at(0);
    std::vector<float> k = fixture.array("kcache"), v = fixture.array("vcache");
    const Device<float> q(fixture.array("q")), out(std::vector<float>(rows * qwen::width));
    const Device<float> scores(std::vector<float>(rows * qwen::heads * qwen::max_tokens));
    ops::attention(out, q, Device<float>(k), Device<float>(v), scores, rows, 0);
    const std::vector<float> before = out.host();

    for (int head = 0; head < qwen::kv_heads; ++head)
        for (int d = 0; d < qwen::head_width; ++d) {
            const int slot = (head * qwen::max_tokens + rows - 1) * qwen::head_width + d;
            k[slot] += 1;
            v[slot] += 1;
        }
    ops::attention(out, q, Device<float>(k), Device<float>(v), scores, rows, 0);
    const std::vector<float> after = out.host();
    const auto last_row = before.end() - qwen::width;
    require(std::equal(before.begin(), last_row, after.begin()), "a future token changed an earlier row");
    require(!std::equal(last_row, before.end(), after.end() - qwen::width), "the newest token had no effect");
}

void test_primitives() {
    run("multiply", [] {
        cublasHandle_t blas;
        require(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
        const std::unique_ptr<cublasContext, decltype(&cublasDestroy)> owner(blas, cublasDestroy);
        test_multiply(blas, 3, 5, 7);
        test_multiply(blas, 17, 128, 896);
    });
    run("embed", [] {
        const Fixture fixture("embed");
        const std::vector<int> ids = fixture.ids("ids");
        const Device<float> out(std::vector<float>(ids.size() * qwen::width));
        ops::embed(out, Device<int>(ids), Device<float>(fixture.array("table")), ids.size());
        compare_elements(out.host(), fixture.array("out"));
    });
    for (const std::string size : {"tiny", "full"}) {
        run("rmsnorm." + size, [&] {
            const Fixture fixture("rmsnorm." + size);
            const std::vector<int> shape = fixture.ids("shape");
            const Device<float> x(fixture.array("x")), out(x.host());
            ops::rmsnorm(out, x, Device<float>(fixture.array("scale")), shape.at(0), shape.at(1));
            compare_elements(out.host(), fixture.array("out"));
        });
        run("add_bias." + size, [&] {
            const Fixture fixture("add_bias." + size);
            const std::vector<int> shape = fixture.ids("shape");
            const Device<float> x(fixture.array("x"));
            ops::add_bias(x, Device<float>(fixture.array("bias")), shape.at(0), shape.at(1));
            compare_elements(x.host(), fixture.array("out"));
        });
        run("add." + size, [&] {
            const Fixture fixture("add." + size);
            const std::vector<float> expected = fixture.array("out");
            const Device<float> x(fixture.array("x"));
            ops::add(x, Device<float>(fixture.array("residual")), expected.size());
            compare_elements(x.host(), expected);
        });
        run("swiglu." + size, [&] {
            const Fixture fixture("swiglu." + size);
            const std::vector<float> expected = fixture.array("out");
            const Device<float> gate(fixture.array("gate"));
            ops::swiglu(gate, gate, Device<float>(fixture.array("up")), expected.size());
            compare_elements(gate.host(), expected);
        });
    }
    for (const std::string place : {"offset", "last"}) {
        run("rope." + place, [&] {
            const Fixture fixture("rope." + place);
            const std::vector<int> shape = fixture.ids("shape");
            const Device<float> q(fixture.array("q")), k(fixture.array("k"));
            ops::rope(q, k, shape.at(0), shape.at(1));
            compare_elements(q.host(), fixture.array("q_out"));
            compare_elements(k.host(), fixture.array("k_out"));
        });
        run("store_kv." + place, [&] {
            const Fixture fixture("store_kv." + place);
            const std::vector<int> shape = fixture.ids("shape");
            const Device<float> kcache(fixture.array("kcache")), vcache(fixture.array("vcache"));
            ops::store_kv(kcache, vcache, Device<float>(fixture.array("k")), Device<float>(fixture.array("v")),
                          shape.at(0), shape.at(1));
            compare_elements(kcache.host(), fixture.array("kcache_out"));
            compare_elements(vcache.host(), fixture.array("vcache_out"));
        });
    }
    for (const std::string name : {"offset", "full", "decode", "large"})
        run("attention." + name, [&] { test_attention("attention." + name); });
    run("attention causality", test_newest_token_affects_only_its_own_row);
    for (const std::string size : {"tiny", "full"})
        run("argmax." + size, [&] {
            const Fixture fixture("argmax." + size);
            std::vector<float> logits = fixture.array("logits");
            const Device<int> id(std::vector<int>{-2});
            ops::argmax(id, Device<float>(logits), logits.size());
            require(id.host() == fixture.ids("out"), "wrong ID " + std::to_string(id.host()[0]));
            for (const float bad : {NAN, INFINITY, -INFINITY}) {
                logits.back() = bad;
                ops::argmax(id, Device<float>(logits), logits.size());
                require(id.host()[0] == -1, "accepted a nonfinite logit");
            }
        });
}

float top_two_margin(std::span<const float> logits) {
    std::vector<float> top(2);
    std::ranges::partial_sort_copy(logits, top, std::greater{});
    return top[0] - top[1];
}

void compare_ids(const std::vector<int>& actual, const std::vector<int>& expected,
                 const std::vector<float>& actual_margins, const std::vector<float>& expected_margins) {
    require(actual.size() == expected.size(), "expected " + std::to_string(expected.size()) + " IDs, got " +
                                                  std::to_string(actual.size()));
    for (std::size_t step = 0; step < actual.size(); ++step)
        require(actual[step] == expected[step],
                "step " + std::to_string(step) + ": expected ID " + std::to_string(expected[step]) + " (margin " +
                    std::to_string(expected_margins[step]) + "), got " + std::to_string(actual[step]) +
                    " (margin " + std::to_string(actual_margins[step]) + ")");
}

void test_forced_trace(qwen::Model& model, const std::string& name, int count, bool cache) {
    const Fixture fixture(name);
    std::map<std::string, std::vector<float>> reference;
    for (const auto& [stage, file] : fixture.files)
        if (stage != "greedy_margin") reference[stage] = fixture.array(stage);

    std::vector<float> margins, expected_margins;
    std::size_t stages_checked = 0;
    double worst_relative = 0, worst_absolute = 0;
    const qwen::Trace trace = [&](int step, std::string_view stage, std::span<const float> row) {
        const std::string where = "step " + std::to_string(step) + ", " + std::string(stage);
        const auto expected = std::span(reference.at(std::string(stage))).subspan(step * row.size(), row.size());
        double error = 0, norm = 0, largest = 0;
        for (std::size_t i = 0; i < row.size(); ++i) {
            require(std::isfinite(row[i]), where + ": nonfinite value");
            const double difference = double(row[i]) - expected[i];
            error += difference * difference;
            norm += double(expected[i]) * expected[i];
            largest = std::max(largest, std::abs(difference));
        }
        error = std::sqrt(error);
        norm = std::sqrt(norm);
        require(norm > 0 ? error <= 1e-3 * norm : error <= 1e-5,
                where + ": relative L2 error " + std::to_string(error / norm) + ", max absolute error " +
                    std::to_string(largest));
        if (norm > 0) worst_relative = std::max(worst_relative, error / norm);
        worst_absolute = std::max(worst_absolute, largest);
        ++stages_checked;
        if (stage == "logits") {
            margins.push_back(top_two_margin(row));
            expected_margins.push_back(top_two_margin(expected));
        }
    };

    std::vector<int> forced = fixture.ids("forced"), predicted = fixture.ids("predicted");
    forced.resize(count - 1);
    predicted.resize(count);
    const qwen::Output output = model.generate(fixture.ids("prompt"), count, cache, false, forced, trace);
    require(stages_checked == count * reference.size(), "some stages were not traced");
    compare_ids(output.ids, predicted, margins, expected_margins);
    std::cout << "     worst relative L2 error " << worst_relative << ", worst absolute error " << worst_absolute
              << '\n';
}

void test_greedy(qwen::Model& model, const std::string& name, bool cache) {
    const Fixture fixture(name);
    std::vector<float> margins;
    const auto trace = [&](int, std::string_view stage, std::span<const float> row) {
        if (stage == "logits") margins.push_back(top_two_margin(row));
    };
    const std::vector<int> expected = fixture.ids("greedy");
    const qwen::Output output = model.generate(fixture.ids("prompt"), expected.size(), cache, false, {}, trace);
    compare_ids(output.ids, expected, margins, fixture.array("greedy_margin"));
}

void test_forward() {
    qwen::Model model("artifacts");
    for (const int length : {1, 7, 31, 128, 1024}) {
        const std::string name = "length." + std::to_string(length);
        run(name, [&] { test_forced_trace(model, name, 1, false); });
    }
}

void test_decode() {
    qwen::Model model("artifacts");
    for (const bool cache : {false, true}) {
        const std::string mode = cache ? " cached" : " uncached";
        for (const int length : {1, 7, 31, 128, 1024}) {
            const std::string name = "length." + std::to_string(length);
            run(name + mode + " forced", [&] { test_forced_trace(model, name, 16, cache); });
        }
        const auto lengths_that_expose_stale_state = {1024, 7, 128, 1, 31};
        for (const int length : lengths_that_expose_stale_state) {
            const std::string name = "length." + std::to_string(length);
            run(name + mode + " greedy", [&] { test_greedy(model, name, cache); });
        }
        run("eos" + mode, [&] {
            const Fixture fixture("eos");
            const qwen::Output output = model.generate(fixture.ids("prompt"), 32, cache);
            require(output.ids == fixture.ids("greedy"), "did not stop at the reference EOS");
        });
        run("one token" + mode, [&] {
            const qwen::Output output = model.generate(Fixture("eos").ids("prompt"), 1, cache);
            require(output.ids.size() == 1 && output.prefill_ms > 0, "expected one token from prefill");
            require(output.decode_ms == 0 && output.decode_gpu_ms == 0, "expected zero decode time");
        });
        run("full capacity" + mode, [&] {
            const std::vector<int> prompt(qwen::max_tokens - 2, 1);
            require(model.generate(prompt, 2, cache, false).ids.size() == 2, "expected two tokens");
        });
    }
    run("invalid forced IDs", [&] {
        for (const std::vector<int>& forced : {std::vector{2}, std::vector{2, qwen::vocabulary}}) {
            bool rejected = false;
            try {
                model.generate(std::vector{1}, 3, true, false, forced);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "accepted invalid forced IDs");
        }
    });
}

int main(int argc, char** argv) try {
    const std::string name = argc == 2 ? argv[1] : "";
    if (name == "primitives") {
        test_primitives();
    } else if (name == "forward") {
        test_forward();
    } else if (name == "decode") {
        test_decode();
    } else {
        std::cerr << "usage: test_verify primitives|forward|decode\n";
        return 2;
    }
    return failures != 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
}
