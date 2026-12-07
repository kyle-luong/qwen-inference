#include "../src/qwen.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

int failures = 0;

void expect(bool condition, const std::string& name) {
    if (condition) return;
    std::cerr << "FAIL " << name << '\n';
    ++failures;
}

template <class Error, class Action>
void expect_throw(Action action, const std::string& name) {
    try {
        action();
    } catch (const Error&) {
        return;
    } catch (const std::exception& error) {
        std::cerr << name << ": wrong exception: " << error.what() << '\n';
    }
    expect(false, name);
}

std::vector<std::string> valid_index_lines() {
    std::vector<std::string> lines{"eos\t151643"};
    std::uint64_t offset = 0;
    const auto add = [&](const std::string& name, const std::string& shape, std::uint64_t values) {
        lines.push_back(name + '\t' + shape + '\t' + std::to_string(offset) + '\t' + std::to_string(values * 4));
        offset += values * 4;
    };
    add("model.embed_tokens.weight", "151936x896", 136134656);
    for (int i = 0; i < 24; ++i) {
        const std::string block = "model.layers." + std::to_string(i) + ".";
        add(block + "self_attn.q_proj.weight", "896x896", 802816);
        add(block + "self_attn.q_proj.bias", "896", 896);
        add(block + "self_attn.k_proj.weight", "128x896", 114688);
        add(block + "self_attn.k_proj.bias", "128", 128);
        add(block + "self_attn.v_proj.weight", "128x896", 114688);
        add(block + "self_attn.v_proj.bias", "128", 128);
        add(block + "self_attn.o_proj.weight", "896x896", 802816);
        add(block + "mlp.gate_proj.weight", "4864x896", 4358144);
        add(block + "mlp.up_proj.weight", "4864x896", 4358144);
        add(block + "mlp.down_proj.weight", "896x4864", 4358144);
        add(block + "input_layernorm.weight", "896", 896);
        add(block + "post_attention_layernorm.weight", "896", 896);
    }
    add("model.norm.weight", "896", 896);
    return lines;
}

void test_index(const fs::path& dir) {
    constexpr std::uint64_t payload = 1976131072;
    const std::vector<std::string> valid = valid_index_lines();
    std::ofstream(dir / "weights.bin").close();
    fs::resize_file(dir / "weights.bin", payload);

    const auto read = [&](const std::vector<std::string>& lines) {
        std::ofstream out(dir / "weights.tsv");
        for (const std::string& line : lines) out << line << '\n';
        out.close();
        return qwen::read_index(dir);
    };
    const qwen::Index index = read(valid);
    expect(index.eos == 151643 && index.tensors.size() == 290, "valid index");
    expect(index.tensors[3].shape == std::vector{128, 896}, "K projection shape");

    const auto reject = [&](const std::string& name, auto change) {
        std::vector<std::string> lines = valid;
        change(lines);
        expect_throw<std::runtime_error>([&] { read(lines); }, name);
    };
    const std::string q = "model.layers.0.self_attn.q_proj.weight\t";
    reject("empty index", [](auto& lines) { lines.clear(); });
    reject("malformed EOS", [](auto& lines) { lines[0] = "eos\t151643x"; });
    reject("EOS out of range", [](auto& lines) { lines[0] = "eos\t151936"; });
    reject("missing field", [&](auto& lines) { lines[2] = q + "896x896\t544538624"; });
    reject("incorrect shape", [&](auto& lines) { lines[2] = q + "448x1792\t544538624\t3211264"; });
    reject("overlap", [&](auto& lines) { lines[2] = q + "896x896\t544538620\t3211264"; });
    reject("offset that wraps to the correct value",
           [&](auto& lines) { lines[2] = q + "896x896\t18446744074254090240\t3211264"; });
    reject("missing tensor", [](auto& lines) { lines.pop_back(); });
    reject("extra tensor", [](auto& lines) { lines.push_back(lines.back()); });

    fs::resize_file(dir / "weights.bin", payload - 1);
    expect_throw<std::runtime_error>([&] { read(valid); }, "short payload");
    fs::resize_file(dir / "weights.bin", payload + 1);
    expect_throw<std::runtime_error>([&] { read(valid); }, "long payload");
}

void test_tensor() {
    const float stored[] = {1.0f, -2.5f, 3.0f, INFINITY};
    std::stringstream in(std::string(reinterpret_cast<const char*>(stored), sizeof stored));
    expect(qwen::read_tensor(in, {"middle", {2}, 4, 8}) == std::vector{-2.5f, 3.0f}, "tensor at an offset");
    expect_throw<std::runtime_error>([&] { qwen::read_tensor(in, {"bad", {1}, 12, 4}); }, "nonfinite value");
    expect_throw<std::runtime_error>([&] { qwen::read_tensor(in, {"short", {2}, 12, 8}); }, "short read");
}

void test_ids() {
    const auto read = [](const std::string& text) {
        std::istringstream in(text);
        return qwen::read_ids(in);
    };
    expect(read(" 1\n22\t333 ") == std::vector{1, 22, 333}, "whitespace-separated IDs");
    expect(read("").empty(), "no IDs");
    for (const char* text : {"1 two", "3.5", "-1", "1 99999999999"})
        expect_throw<std::invalid_argument>([&] { read(text); }, std::string("invalid ID text: ") + text);
}

void test_request() {
    const auto reject = [](const std::vector<int>& prompt, int count, const std::string& name) {
        expect_throw<std::invalid_argument>([&] { qwen::check_request(prompt, count); }, name);
    };
    qwen::check_request(std::vector{0, 151935}, 1);
    qwen::check_request(std::vector<int>(2016), 32);
    qwen::check_request(std::vector<int>(2047), 1);
    reject(std::vector<int>(2017), 32, "one token over capacity");
    reject({0}, 2048, "count leaves no room for a prompt");
    reject({0}, 2049, "count above capacity");
    reject({0}, 0, "zero count");
    reject({}, 1, "empty prompt");
    reject({151936}, 1, "ID past the vocabulary");
    reject({-1}, 1, "negative ID");
}

int main() try {
    const fs::path dir = fs::temp_directory_path() / ("qwen-loader-" + std::to_string(std::random_device{}()));
    fs::create_directory(dir);
    test_index(dir);
    fs::remove_all(dir);
    test_tensor();
    test_ids();
    test_request();
    return failures != 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
}
