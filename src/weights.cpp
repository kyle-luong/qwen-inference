#include "qwen.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <istream>
#include <stdexcept>

static_assert(std::endian::native == std::endian::little, "weights.bin is little-endian");

namespace qwen {
namespace {

std::vector<TensorInfo> expected_tensors() {
    std::vector<TensorInfo> tensors;
    std::uint64_t offset = 0;
    const auto append = [&](std::string name, std::vector<int> shape) {
        std::uint64_t bytes = sizeof(float);
        for (int size : shape) bytes *= size;
        tensors.push_back({std::move(name), std::move(shape), offset, bytes});
        offset += bytes;
    };

    append("model.embed_tokens.weight", {vocabulary, width});
    for (int layer = 0; layer < layers; ++layer) {
        const std::string block = "model.layers." + std::to_string(layer) + ".";
        append(block + "self_attn.q_proj.weight", {width, width});
        append(block + "self_attn.q_proj.bias", {width});
        append(block + "self_attn.k_proj.weight", {kv_width, width});
        append(block + "self_attn.k_proj.bias", {kv_width});
        append(block + "self_attn.v_proj.weight", {kv_width, width});
        append(block + "self_attn.v_proj.bias", {kv_width});
        append(block + "self_attn.o_proj.weight", {width, width});
        append(block + "mlp.gate_proj.weight", {mlp_width, width});
        append(block + "mlp.up_proj.weight", {mlp_width, width});
        append(block + "mlp.down_proj.weight", {width, mlp_width});
        append(block + "input_layernorm.weight", {width});
        append(block + "post_attention_layernorm.weight", {width});
    }
    append("model.norm.weight", {width});
    return tensors;
}

std::string index_line(const TensorInfo& tensor) {
    std::string line = tensor.name + '\t';
    for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
        if (i) line += 'x';
        line += std::to_string(tensor.shape[i]);
    }
    return line + '\t' + std::to_string(tensor.offset) + '\t' + std::to_string(tensor.bytes);
}

}

int parse_decimal(std::string_view text) {
    int value = -1;
    const char* end = text.data() + text.size();
    const auto [stop, error] = std::from_chars(text.data(), end, value);
    return error == std::errc{} && stop == end && value >= 0 ? value : -1;
}

Index read_index(const std::filesystem::path& dir) {
    std::ifstream in(dir / "weights.tsv");
    if (!in) throw std::runtime_error("cannot open " + (dir / "weights.tsv").string());

    std::string line;
    std::getline(in, line);
    const int eos = line.starts_with("eos\t") ? parse_decimal(line.substr(4)) : -1;
    if (eos < 0 || eos >= vocabulary) throw std::runtime_error("weights.tsv: bad EOS line: " + line);

    Index index{eos, expected_tensors()};
    for (const TensorInfo& tensor : index.tensors) {
        line.clear();
        std::getline(in, line);
        const std::string expected = index_line(tensor);
        if (line != expected)
            throw std::runtime_error("weights.tsv: expected '" + expected + "', found '" + line + "'");
    }
    if (std::getline(in, line)) throw std::runtime_error("weights.tsv: unexpected line: " + line);

    const std::uint64_t size = index.tensors.back().offset + index.tensors.back().bytes;
    if (std::filesystem::file_size(dir / "weights.bin") != size)
        throw std::runtime_error("weights.bin: expected " + std::to_string(size) + " bytes");
    return index;
}

std::vector<float> read_tensor(std::istream& in, const TensorInfo& tensor) {
    std::vector<float> values(tensor.bytes / sizeof(float));
    in.seekg(static_cast<std::streamoff>(tensor.offset));
    if (!in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(tensor.bytes)))
        throw std::runtime_error("weights.bin: short read in " + tensor.name);
    if (!std::ranges::all_of(values, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("weights.bin: nonfinite value in " + tensor.name);
    return values;
}

std::vector<int> read_ids(std::istream& in) {
    std::vector<int> ids;
    for (std::string word; in >> word;) {
        const int id = parse_decimal(word);
        if (id < 0) throw std::invalid_argument("not a token ID: " + word);
        ids.push_back(id);
    }
    return ids;
}

void check_request(std::span<const int> prompt, int count) {
    if (prompt.empty()) throw std::invalid_argument("prompt is empty");
    if (count < 1 || count > max_tokens)
        throw std::invalid_argument("token count must be from 1 to " + std::to_string(max_tokens));
    if (prompt.size() > static_cast<std::size_t>(max_tokens - count))
        throw std::invalid_argument("prompt plus continuation exceeds " + std::to_string(max_tokens) + " tokens");
    for (int id : prompt)
        if (id < 0 || id >= vocabulary)
            throw std::invalid_argument("token ID out of range: " + std::to_string(id));
}

}
