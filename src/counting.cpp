#include "counting.hpp"

#include <omp.h>

#include <algorithm>
#include <cstdint>

namespace apriori {

const char* strategy_name(Strategy s) {
    switch (s) {
        case Strategy::Sequential: return "seq";
        case Strategy::CountDistribution: return "cd";
        case Strategy::DataDistribution: return "dd";
        case Strategy::SharedAtomic: return "atomic";
    }
    return "?";
}

bool parse_strategy(const std::string& name, Strategy& out) {
    for (Strategy s : {Strategy::Sequential, Strategy::CountDistribution,
                       Strategy::DataDistribution, Strategy::SharedAtomic}) {
        if (name == strategy_name(s)) {
            out = s;
            return true;
        }
    }
    return false;
}

namespace {

using index_t = std::int64_t;  // signed loop index, accepted by every OpenMP version

std::vector<count_t> count_sequential(const CandidateTrie& trie, const TransactionDB& db) {
    std::vector<count_t> counts(trie.num_candidates(), 0);
    auto inc = [&counts](std::uint32_t c) { ++counts[c]; };
    const auto roots = static_cast<std::uint32_t>(trie.num_roots());
    for (std::size_t t = 0; t < db.size(); ++t)
        trie.count(db.begin(t), db.length(t), 0, roots, inc);
    return counts;
}

std::vector<count_t> count_distribution(const CandidateTrie& trie, const TransactionDB& db,
                                        int threads) {
    const std::size_t m = trie.num_candidates();
    const auto roots = static_cast<std::uint32_t>(trie.num_roots());
    const auto n = static_cast<index_t>(db.size());
    std::vector<count_t> counts(m);
    std::vector<std::vector<count_t>> local(static_cast<std::size_t>(threads));

#pragma omp parallel num_threads(threads)
    {
        const int team = omp_get_num_threads();
        // Each thread allocates (and first-touches) its own counters.
        auto& mine = local[static_cast<std::size_t>(omp_get_thread_num())];
        mine.assign(m, 0);
        count_t* my = mine.data();
        auto inc = [my](std::uint32_t c) { ++my[c]; };

        // Phase 1: count. No thread writes to shared memory here.
#pragma omp for schedule(runtime)
        for (index_t t = 0; t < n; ++t)
            trie.count(db.begin(static_cast<std::size_t>(t)),
                       db.length(static_cast<std::size_t>(t)), 0, roots, inc);
        // (implicit barrier: every private array is complete)

        // Phase 2: reduction, itself parallel. Thread p sums a slice of the candidates
        // over all private arrays, so the cost is O(m * threads / threads) per thread.
#pragma omp for schedule(static)
        for (index_t c = 0; c < static_cast<index_t>(m); ++c) {
            count_t sum = 0;
            for (int p = 0; p < team; ++p)
                sum += local[static_cast<std::size_t>(p)][static_cast<std::size_t>(c)];
            counts[static_cast<std::size_t>(c)] = sum;
        }
    }
    return counts;
}

std::vector<count_t> data_distribution(const CandidateTrie& trie, const TransactionDB& db,
                                       int threads) {
    const std::size_t m = trie.num_candidates();
    const std::size_t roots = trie.num_roots();
    std::vector<count_t> counts(m, 0);
    if (m == 0) return counts;

    // Split the root subtrees into parts holding roughly the same number of candidates.
    // More parts than threads, handed out dynamically, smooths out the imbalance that
    // remains because some subtrees are reached by many more transactions than others.
    const std::size_t parts = std::min<std::size_t>(roots, static_cast<std::size_t>(threads) * 8);
    std::vector<std::uint32_t> bound{0};
    for (std::size_t r = 0; r < roots && bound.size() < parts; ++r) {
        const double target =
            static_cast<double>(m) * static_cast<double>(bound.size()) / static_cast<double>(parts);
        if (static_cast<double>(trie.leaf_begin(r + 1)) >= target)
            bound.push_back(static_cast<std::uint32_t>(r + 1));
    }
    if (bound.back() != roots) bound.push_back(static_cast<std::uint32_t>(roots));
    const auto num_parts = static_cast<index_t>(bound.size() - 1);

    count_t* shared = counts.data();
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (index_t p = 0; p < num_parts; ++p) {
        // Candidates of different parts are disjoint ranges of `counts`: no race.
        auto inc = [shared](std::uint32_t c) { ++shared[c]; };
        const std::uint32_t lo = bound[static_cast<std::size_t>(p)];
        const std::uint32_t hi = bound[static_cast<std::size_t>(p) + 1];
        for (std::size_t t = 0; t < db.size(); ++t)
            trie.count(db.begin(t), db.length(t), lo, hi, inc);
    }
    return counts;
}

std::vector<count_t> shared_atomic(const CandidateTrie& trie, const TransactionDB& db,
                                   int threads) {
    const std::size_t m = trie.num_candidates();
    const auto roots = static_cast<std::uint32_t>(trie.num_roots());
    const auto n = static_cast<index_t>(db.size());
    std::vector<count_t> counts(m, 0);
    count_t* shared = counts.data();
    auto inc = [shared](std::uint32_t c) {
#pragma omp atomic update
        ++shared[c];
    };

#pragma omp parallel for num_threads(threads) schedule(runtime)
    for (index_t t = 0; t < n; ++t)
        trie.count(db.begin(static_cast<std::size_t>(t)), db.length(static_cast<std::size_t>(t)), 0,
                   roots, inc);
    return counts;
}

}  // namespace

std::vector<count_t> count_support(const CandidateTrie& trie, const TransactionDB& db,
                                   Strategy strategy, int threads) {
    if (threads < 1) threads = 1;
    switch (strategy) {
        case Strategy::Sequential: return count_sequential(trie, db);
        case Strategy::CountDistribution: return count_distribution(trie, db, threads);
        case Strategy::DataDistribution: return data_distribution(trie, db, threads);
        case Strategy::SharedAtomic: return shared_atomic(trie, db, threads);
    }
    return {};
}

}  // namespace apriori
