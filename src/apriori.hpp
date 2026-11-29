// The Apriori driver: pass 1, recoding, then one generate-and-count pass per k.
#pragma once

#include <cstdint>
#include <vector>

#include "counting.hpp"
#include "dataset.hpp"
#include "types.hpp"

namespace apriori {

struct Options {
    double min_support = 0.0;  // relative support in (0, 1]; used when min_count == 0
    count_t min_count = 0;     // absolute support (number of transactions), if > 0
    Strategy strategy = Strategy::CountDistribution;
    int threads = 1;          // ignored by Strategy::Sequential
    std::uint32_t max_k = 0;  // stop after itemsets of this size; 0 = no limit
};

struct LevelStats {
    std::uint32_t k = 0;
    std::size_t candidates = 0;  // |C_k|
    std::size_t frequent = 0;    // |L_k|
    double time_gen = 0;         // apriori-gen + trie build, seconds
    double time_count = 0;       // support counting + selecting L_k, seconds
};

struct MiningResult {
    count_t min_count = 0;  // absolute support threshold actually used
    std::size_t num_transactions = 0;
    std::size_t num_items = 0;         // distinct items in the database
    std::vector<item_t> label;         // dense item id -> original item label
    std::vector<ItemsetTable> levels;  // levels[k-1] = L_k, with dense item ids
    std::vector<LevelStats> stats;     // one entry per pass, k = 1, 2, ...
    double time_preprocess = 0;        // choosing frequent items + recoding the database
    double time_total = 0;             // everything inside mine()

    std::size_t total_frequent() const;
};

// Mines all frequent itemsets of `data`.
// Item ids are recoded densely (0 .. |L1|-1, by increasing support) before pass 2;
// MiningResult::label maps them back to the labels found in the file.
MiningResult mine(const RawDataset& data, const Options& opt);

}  // namespace apriori
