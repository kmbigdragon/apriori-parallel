// Basic types shared by every module.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace apriori {

using item_t = std::uint32_t;   // item id (raw label from the file, or dense id after recoding)
using count_t = std::uint32_t;  // support count

// A table of k-itemsets stored back to back: itemset i is items[i*k .. i*k + k).
// Items inside an itemset are sorted and the itemsets are in lexicographic order,
// which candidate generation and the counting trie both rely on.
struct ItemsetTable {
    std::uint32_t k = 0;
    std::vector<item_t> items;
    std::vector<count_t> support;  // support[i] belongs to itemset i (empty until counted)

    std::size_t size() const { return k == 0 ? 0 : items.size() / k; }
    const item_t* operator[](std::size_t i) const { return items.data() + i * k; }
};

}  // namespace apriori
