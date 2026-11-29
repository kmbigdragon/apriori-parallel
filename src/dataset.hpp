// Transaction database in CSR form and a loader for the FIMI format.
#pragma once

#include <string>
#include <vector>

#include "types.hpp"

namespace apriori {

// All transactions packed into one array (CSR layout):
// transaction t is items[offsets[t] .. offsets[t+1]), sorted, without duplicates.
struct TransactionDB {
    std::vector<std::size_t> offsets{0};
    std::vector<item_t> items;

    std::size_t size() const { return offsets.size() - 1; }
    const item_t* begin(std::size_t t) const { return items.data() + offsets[t]; }
    std::size_t length(std::size_t t) const { return offsets[t + 1] - offsets[t]; }
};

// A database as read from disk: items keep their original (raw) labels.
struct RawDataset {
    TransactionDB db;
    item_t max_item = 0;  // largest raw label, so labels fit in an array of size max_item + 1
};

// Reads a FIMI-style file: one transaction per line, items are non-negative integers
// separated by spaces or tabs. Blank lines are skipped, duplicate items in a line are
// merged, Windows line endings are accepted. Throws std::runtime_error on bad input.
RawDataset load_fimi(const std::string& path);

// Builds a dataset from in-memory transactions (used by the tests).
RawDataset make_dataset(const std::vector<std::vector<item_t>>& transactions);

}  // namespace apriori
