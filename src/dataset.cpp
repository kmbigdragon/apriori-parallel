#include "dataset.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>

namespace apriori {

namespace {

// Sorts and deduplicates the transaction that was just appended, then closes it.
void finish_transaction(RawDataset& ds) {
    auto& items = ds.db.items;
    auto first = items.begin() + static_cast<std::ptrdiff_t>(ds.db.offsets.back());
    std::sort(first, items.end());
    items.erase(std::unique(first, items.end()), items.end());
    if (first != items.end()) ds.max_item = std::max(ds.max_item, items.back());
    ds.db.offsets.push_back(items.size());
}

std::string read_file(const std::string& path) {
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (!f) throw std::runtime_error("cannot open file: " + path);
    std::string data;
    char buf[1 << 16];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f.get())) > 0) data.append(buf, n);
    if (std::ferror(f.get())) throw std::runtime_error("error while reading: " + path);
    return data;
}

}  // namespace

RawDataset load_fimi(const std::string& path) {
    const std::string data = read_file(path);
    RawDataset ds;
    ds.db.items.reserve(data.size() / 3);

    const char* p = data.data();
    const char* const end = p + data.size();
    std::size_t line = 1;
    bool line_has_items = false;

    while (p < end) {
        const char c = *p;
        if (c >= '0' && c <= '9') {
            std::uint64_t value = 0;
            while (p < end && *p >= '0' && *p <= '9') {
                value = value * 10 + static_cast<std::uint64_t>(*p - '0');
                if (value > std::numeric_limits<item_t>::max())
                    throw std::runtime_error(path + ":" + std::to_string(line) +
                                             ": item id too large");
                ++p;
            }
            ds.db.items.push_back(static_cast<item_t>(value));
            line_has_items = true;
        } else if (c == '\n') {
            if (line_has_items) finish_transaction(ds);
            line_has_items = false;
            ++line;
            ++p;
        } else if (c == ' ' || c == '\t' || c == '\r') {
            ++p;
        } else {
            throw std::runtime_error(path + ":" + std::to_string(line) +
                                     ": unexpected character '" + std::string(1, c) +
                                     "' (items must be non-negative integers)");
        }
    }
    if (line_has_items) finish_transaction(ds);  // last line without '\n'
    ds.db.items.shrink_to_fit();
    return ds;
}

RawDataset make_dataset(const std::vector<std::vector<item_t>>& transactions) {
    RawDataset ds;
    for (const auto& t : transactions) {
        if (t.empty()) continue;  // same rule as blank lines in a file
        ds.db.items.insert(ds.db.items.end(), t.begin(), t.end());
        finish_transaction(ds);
    }
    return ds;
}

}  // namespace apriori
