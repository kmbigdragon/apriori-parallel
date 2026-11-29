#include "trie.hpp"

#include <stdexcept>

namespace apriori {

void CandidateTrie::build(const ItemsetTable& cands, std::size_t num_items) {
    if (cands.k < 2) throw std::invalid_argument("CandidateTrie needs k >= 2");
    k_ = cands.k;
    const std::size_t m = cands.size();
    if (m >= kNone) throw std::length_error("too many candidates for 32-bit node ids");

    item_.assign(k_, {});
    child_.assign(k_ - 1, {});

    // Candidate i opens a new node at depth d when it differs from candidate i-1 in one
    // of its first d+1 items. `start[d]` lists, for every node at depth d, the index of
    // the first candidate below it. Since C_k is sorted, every subtree is a contiguous
    // block of candidates, and a node at depth d+1 never starts inside a node at depth d
    // without the depth-d node also being split there.
    std::vector<std::vector<std::uint32_t>> start(k_);
    std::vector<char> is_new(m, 0);
    for (std::uint32_t d = 0; d < k_; ++d) {
        for (std::size_t i = 0; i < m; ++i) {
            if (i == 0 || cands[i][d] != cands[i - 1][d]) is_new[i] = 1;
            if (is_new[i]) {
                start[d].push_back(static_cast<std::uint32_t>(i));
                item_[d].push_back(cands[i][d]);
            }
        }
    }

    // Children of node j at depth d are the depth-(d+1) nodes whose first candidate lies
    // in [start[d][j], start[d][j+1]). Both lists are sorted, so one merge pass suffices.
    for (std::uint32_t d = 0; d + 1 < k_; ++d) {
        const auto& parent = start[d];
        const auto& kids = start[d + 1];
        auto& ch = child_[d];
        ch.resize(parent.size() + 1);
        std::size_t p = 0;
        for (std::size_t j = 0; j < parent.size(); ++j) {
            while (kids[p] < parent[j]) ++p;
            ch[j] = static_cast<std::uint32_t>(p);
        }
        ch[parent.size()] = static_cast<std::uint32_t>(kids.size());
    }

    root_of_item_.assign(num_items, kNone);
    for (std::size_t r = 0; r < item_[0].size(); ++r)
        root_of_item_[item_[0][r]] = static_cast<std::uint32_t>(r);

    root_leaf_begin_.assign(start[0].begin(), start[0].end());
    root_leaf_begin_.push_back(static_cast<std::uint32_t>(m));
}

}  // namespace apriori
