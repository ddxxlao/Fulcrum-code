#pragma once

#include "hero/artifact/gguf_reader.hpp"

#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace fixture {

struct Kv {
    std::string key;
    std::string encoded;
};

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type;
    uint8_t seed;
};

struct Written {
    uint64_t data_start = 0;
    std::vector<uint64_t> offsets;
};

template <class T>
inline void append(std::string& out, T value) {
    static_assert(std::endian::native == std::endian::little);
    static_assert(std::is_arithmetic_v<T> || std::is_same_v<T, hero::MetaType>);
    out.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

inline void append(std::string& out, const std::string& value) {
    append(out, uint64_t(value.size()));
    out += value;
}

template <class T>
inline Kv scalar(const std::string& key, hero::MetaType type, const T& value) {
    Kv kv{key, {}};
    append(kv.encoded, type);
    append(kv.encoded, value);
    return kv;
}

inline Kv str(const std::string& key, const std::string& value) {
    return scalar(key, hero::MetaType::STRING, value);
}

inline Kv u32(const std::string& key, uint64_t value) {
    if (value > UINT32_MAX) throw std::out_of_range(key);
    return scalar(key, hero::MetaType::U32, uint32_t(value));
}

inline Kv f32(const std::string& key, float value) {
    return scalar(key, hero::MetaType::F32, value);
}

inline Kv strs(const std::string& key, const std::vector<std::string>& values) {
    auto kv = scalar(key, hero::MetaType::ARRAY, hero::MetaType::STRING);
    append(kv.encoded, uint64_t(values.size()));
    for (const auto& value : values) append(kv.encoded, value);
    return kv;
}

inline Kv str_array(const std::string& key, const std::vector<std::string>& values) {
    return strs(key, values);
}

inline Kv u32s(const std::string& key, const std::vector<uint64_t>& values) {
    auto kv = scalar(key, hero::MetaType::ARRAY, hero::MetaType::U32);
    append(kv.encoded, uint64_t(values.size()));
    for (uint64_t value : values) {
        if (value > UINT32_MAX) throw std::out_of_range(key);
        append(kv.encoded, uint32_t(value));
    }
    return kv;
}

inline std::vector<Kv> split_keys(uint64_t index, uint64_t count, uint64_t tensors) {
    if (index > UINT16_MAX || count > UINT16_MAX || tensors > INT32_MAX)
        throw std::out_of_range("GGUF split metadata");
    return {scalar("split.no", hero::MetaType::U16, uint16_t(index)),
            scalar("split.count", hero::MetaType::U16, uint16_t(count)),
            scalar("split.tensors.count", hero::MetaType::I32, int32_t(tensors))};
}

inline uint8_t pattern(uint8_t seed, uint64_t i) {
    return uint8_t((i * 0x9e3779b97f4a7c15ULL) >> 56) ^ seed;
}

inline Written write(const std::filesystem::path& path, const std::vector<Kv>& metadata,
                     const std::vector<Tensor>& tensors, uint64_t cut = 0) {
    std::string header = "GGUF";
    append(header, uint32_t(3));
    append(header, uint64_t(tensors.size()));
    append(header, uint64_t(metadata.size()));
    for (const auto& kv : metadata) {
        append(header, kv.key);
        header += kv.encoded;
    }

    Written written;
    std::string data;
    auto align = [](std::string& bytes) { bytes.append((32 - bytes.size() % 32) % 32, '\0'); };
    for (const auto& tensor : tensors) {
        const auto size = hero::tensor_payload_bytes({tensor.name, tensor.shape, tensor.type});
        if (!size || tensor.shape.size() > 4) throw std::invalid_argument(tensor.name);
        align(data);
        const uint64_t offset = data.size();
        written.offsets.push_back(offset);
        append(header, tensor.name);
        append(header, uint32_t(tensor.shape.size()));
        for (uint64_t dim : tensor.shape) append(header, dim);
        append(header, tensor.type);
        append(header, offset);
        if (size > data.max_size() - offset) throw std::length_error(tensor.name);
        data.resize(offset + size);
        for (uint64_t i = 0; i < size; ++i) data[offset + i] = char(pattern(tensor.seed, i));
    }
    align(header);
    written.data_start = header.size();
    if (cut > data.size()) throw std::out_of_range("GGUF truncation");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(data.data(), static_cast<std::streamsize>(data.size() - cut));
    out.close();
    return written;
}

}
