// Support counting for one pass of Apriori: sequential and parallel strategies.
#pragma once

#include <string>
#include <vector>

#include "dataset.hpp"
#include "trie.hpp"
#include "types.hpp"

namespace apriori {

enum class Strategy {
    // Plain sequential code, no OpenMP: the baseline for speedup.
    Sequential,
    // Count Distribution (Agrawal & Shafer 1996): transactions are split among threads,
    // every thread counts ALL candidates into a private array, the arrays are summed.
    // No synchronisation while counting; costs one counter array per thread.
    CountDistribution,
    // Data Distribution (Agrawal & Shafer 1996): candidates are split among threads
    // (by subtrees of the trie), every thread scans ALL transactions but only counts
    // its own candidates. One shared array, no reduction, but the scan is repeated.
    DataDistribution,
    // Naive shared counters: transactions are split among threads, all threads update
    // one shared array with `omp atomic`. Shows the cost of synchronisation.
    SharedAtomic,
};

// Short names used on the command line and in benchmark output: seq, cd, dd, atomic.
const char* strategy_name(Strategy s);
bool parse_strategy(const std::string& name, Strategy& out);

// Counts the support of every candidate in `trie` over `db`.
// Returns one counter per candidate, indexed like C_k.
// Loops over transactions use schedule(runtime), so the policy is set with
// omp_set_schedule() or the OMP_SCHEDULE environment variable.
std::vector<count_t> count_support(const CandidateTrie& trie, const TransactionDB& db,
                                   Strategy strategy, int threads);

}  // namespace apriori
