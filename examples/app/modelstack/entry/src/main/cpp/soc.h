#pragma once
#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>

namespace dock {
using View = std::string_view;
inline uint32_t Word(View v, size_t i)
{
    auto p = reinterpret_cast<const unsigned char*>(v.data() + i);
    return p[0] | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24;
}

inline bool Varint(View& v, uint64_t& n)
{
    n = 0;
    for (int i = 0; i <= 63 && !v.empty(); i += 7) {
        unsigned char b = v.front();
        v.remove_prefix(1);
        if (i == 63 && b > 1)
            return false;
        n |= uint64_t(b & 127) << i;
        if (!(b & 128))
            return true;
    }
    return false;
}

inline bool Field(View& v, uint64_t& tag, View& data)
{
    uint64_t n = 0;
    data = {};
    if (!Varint(v, tag) || tag < 8)
        return false;
    switch (tag & 7) {
        case 0:
            return Varint(v, n);
        case 1:
            n = 8;
            break;
        case 2:
            if (!Varint(v, n))
                return false;
            break;
        case 5:
            n = 4;
            break;
        default:
            return false;
    }
    if (n > v.size())
        return false;
    data = v.substr(0, n);
    v.remove_prefix(n);
    return true;
}

// ModelDef.attr (11) -> map entry -> AttrDef.s (2).
inline std::string Soc(View model)
{
    std::string result;
    while (!model.empty()) {
        uint64_t tag;
        View entry, key, value, part;
        if (!Field(model, tag, entry))
            return {};
        if (tag != 90)
            continue;
        while (!entry.empty()) {
            if (!Field(entry, tag, part))
                return {};
            if (tag == 10)
                key = part;
            if (tag == 18)
                value = part;
        }
        if (key != "soc_version")
            continue;
        if (!result.empty() || !Field(value, tag, part) || tag != 18 || !value.empty() || part.empty())
            return {};
        result = std::string(part);
    }
    return result;
}

inline std::string ReadSoc(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    std::string header(256, 0);
    if (!in.read(header.data(), 256) || header.compare(0, 4, "IMOD"))
        return {};
    auto start = Word(header, 4);
    if (start < 256 || start > 65536)
        return {};
    in.seekg(start);
    if (!in.read(header.data(), 4))
        return {};
    auto count = Word(header, 0);
    if (!count || count > 1024)
        return {};
    std::string table(count * 12, 0);
    if (!in.read(table.data(), table.size()))
        return {};
    for (size_t i = 0; i < table.size(); i += 12) {
        if (Word(table, i) != 0)
            continue;
        auto size = Word(table, i + 8);
        if (!size || size > 128 * 1024 * 1024)
            return {};
        in.seekg(start + 4ULL + table.size() + Word(table, i + 4));
        std::string model(size, 0);
        if (in.read(model.data(), size))
            return Soc(model);
    }
    return {};
}
} // namespace dock
