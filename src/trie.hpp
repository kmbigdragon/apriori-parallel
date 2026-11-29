// Prefix tree (trie) over the candidates C_k, used to count their support.
//
// It plays the role of the hash tree in Agrawal & Srikant (1994): instead of testing
// every candidate against every transaction, a transaction walks down the tree and
// only reaches the candidates it contains. Nodes are stored level by level in flat
// arrays (CSR), so children of a node are contiguous and sorted by item.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "types.hpp"

namespace apriori {

class CandidateTrie {
public:
    static constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();

    // `cands` must be sorted (as apriori_gen returns them) and k >= 2.
    // `num_items` is the number of dense item ids (items are 0 .. num_items-1).
    void build(const ItemsetTable& cands, std::size_t num_items);

    std::uint32_t k() const { return k_; }
    std::size_t num_candidates() const { return item_.empty() ? 0 : item_.back().size(); }
    std::size_t num_roots() const { return item_.empty() ? 0 : item_[0].size(); }

    // Candidates below root node r are the contiguous range [leaf_begin(r), leaf_begin(r+1)).
    std::size_t leaf_begin(std::size_t r) const { return root_leaf_begin_[r]; }

    // Calls inc(c) once for every candidate c contained in the sorted transaction
    // t[0 .. len), visiting only subtrees whose root lies in [root_lo, root_hi).
    // A leaf is identified by the candidate's index in C_k.
    template <class Inc>
    void count(const item_t* t, std::size_t len, std::uint32_t root_lo, std::uint32_t root_hi,
               Inc& inc) const {
        if (len < k_) return;
        const std::size_t last_start = len - k_;  // first item must leave room for k-1 more
        for (std::size_t i = 0; i <= last_start; ++i) {
            const std::uint32_t r = root_of_item_[t[i]];
            if (r < root_lo || r >= root_hi) continue;  // also skips kNone
            descend(1, child_[0][r], child_[0][r + 1], t, i + 1, len, inc);
        }
    }

private:
    // Merges the transaction suffix t[pos ..] with the children [cb, ce) at depth d.
    template <class Inc>
    void descend(std::uint32_t d, std::uint32_t cb, std::uint32_t ce, const item_t* t,
                 std::size_t pos, std::size_t len, Inc& inc) const {
        const item_t* ci = item_[d].data();
        const std::size_t stop = len - (k_ - d) + 1;  // t[i] with i >= stop leaves too few items
        std::size_t i = pos;
        std::uint32_t c = cb;
        while (i < stop && c < ce) {
            if (t[i] < ci[c]) {
                i = gallop(t, i + 1, stop, ci[c]);
            } else if (t[i] > ci[c]) {
                c = static_cast<std::uint32_t>(gallop(ci, c + 1, ce, t[i]));
            } else {
                if (d + 1 == k_)
                    inc(c);  // leaf level: c is the candidate index
                else
                    descend(d + 1, child_[d][c], child_[d][c + 1], t, i + 1, len, inc);
                ++i;
                ++c;
            }
        }
    }

    // First index in [lo, hi) with a[index] >= x. Exponential then binary search, so
    // it costs O(log distance): cheap when the answer is close, as it usually is.
    static std::size_t gallop(const item_t* a, std::size_t lo, std::size_t hi, item_t x) {
        std::size_t step = 1, probe = lo;
        while (probe < hi && a[probe] < x) {
            lo = probe + 1;
            probe += step;
            step <<= 1;
        }
        return static_cast<std::size_t>(std::lower_bound(a + lo, a + std::min(probe, hi), x) - a);
    }

    std::uint32_t k_ = 0;
    std::vector<std::vector<item_t>> item_;          // item_[d][node]: item at depth d
    std::vector<std::vector<std::uint32_t>> child_;  // children of node j at depth d:
                                                     // [child_[d][j], child_[d][j+1]) at depth d+1
    std::vector<std::uint32_t> root_of_item_;        // dense item -> root node, or kNone
    std::vector<std::uint32_t> root_leaf_begin_;     // size num_roots() + 1
};

}  // namespace apriori
