#include "apriori.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <numeric>

#include "candidate_gen.hpp"
#include "timer.hpp"
#include "trie.hpp"

namespace apriori {

std::size_t MiningResult::total_frequent() const {
    std::size_t total = 0;
    for (const auto& level : levels) total += level.size();
    return total;
}

namespace {

using index_t = std::int64_t;

// Pass 1: support of every raw item. Same idea as Count Distribution: private
// counters per thread, then a parallel sum. With threads == 1 it is a plain loop.
std::vector<count_t> count_items(const RawDataset& data, int threads) {
    const std::size_t size = static_cast<std::size_t>(data.max_item) + 1;
    const TransactionDB& db = data.db;
    std::vector<count_t> support(size, 0);
    if (threads <= 1) {
        for (item_t it : db.items) ++support[it];
        return support;
    }
    const auto n = static_cast<index_t>(db.size());
    std::vector<std::vector<count_t>> local(static_cast<std::size_t>(threads));
#pragma omp parallel num_threads(threads)
    {
        const int team = omp_get_num_threads();
        auto& mine = local[static_cast<std::size_t>(omp_get_thread_num())];
        mine.assign(size, 0);
#pragma omp for schedule(static)
        for (index_t t = 0; t < n; ++t) {
            const item_t* tr = db.begin(static_cast<std::size_t>(t));
            for (std::size_t i = 0; i < db.length(static_cast<std::size_t>(t)); ++i) ++mine[tr[i]];
        }
#pragma omp for schedule(static)
        for (index_t i = 0; i < static_cast<index_t>(size); ++i) {
            count_t sum = 0;
            for (int p = 0; p < team; ++p)
                sum += local[static_cast<std::size_t>(p)][static_cast<std::size_t>(i)];
            support[static_cast<std::size_t>(i)] = sum;
        }
    }
    return support;
}

count_t absolute_support(const Options& opt, std::size_t n) {
    if (opt.min_count > 0) return opt.min_count;
    // The small factor keeps e.g. 0.07 * 100 = 7.000000000000001 from rounding up to 8.
    const double exact = opt.min_support * static_cast<double>(n) * (1.0 - 1e-12);
    return std::max<count_t>(1, static_cast<count_t>(std::ceil(exact)));
}

// Rewrites every transaction with dense ids, keeping only frequent items, and drops
// transactions left with fewer than two items: they cannot contain any candidate.
TransactionDB recode(const TransactionDB& raw, const std::vector<item_t>& dense, int threads) {
    const auto n = static_cast<index_t>(raw.size());
    std::vector<std::size_t> kept_len(raw.size());

#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (index_t t = 0; t < n; ++t) {
        const item_t* tr = raw.begin(static_cast<std::size_t>(t));
        const std::size_t len = raw.length(static_cast<std::size_t>(t));
        std::size_t cnt = 0;
        for (std::size_t i = 0; i < len; ++i) cnt += dense[tr[i]] != CandidateTrie::kNone;
        kept_len[static_cast<std::size_t>(t)] = cnt >= 2 ? cnt : 0;
    }

    // Exclusive prefix sum (sequential, O(n)) gives each kept transaction its slot.
    TransactionDB out;
    std::vector<std::size_t> source;  // source[j] = raw index of output transaction j
    for (std::size_t t = 0; t < raw.size(); ++t) {
        if (kept_len[t] == 0) continue;
        source.push_back(t);
        out.offsets.push_back(out.offsets.back() + kept_len[t]);
    }
    out.items.resize(out.offsets.back());

    const auto kept = static_cast<index_t>(source.size());
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (index_t j = 0; j < kept; ++j) {
        const std::size_t t = source[static_cast<std::size_t>(j)];
        const item_t* tr = raw.begin(t);
        item_t* dst = out.items.data() + out.offsets[static_cast<std::size_t>(j)];
        item_t* w = dst;
        for (std::size_t i = 0; i < raw.length(t); ++i)
            if (dense[tr[i]] != CandidateTrie::kNone) *w++ = dense[tr[i]];
        std::sort(dst, w);
    }
    return out;
}

// L_k = candidates whose support reaches the threshold (order is preserved).
ItemsetTable select_frequent(const ItemsetTable& cands, const std::vector<count_t>& counts,
                             count_t min_count) {
    ItemsetTable L;
    L.k = cands.k;
    for (std::size_t i = 0; i < cands.size(); ++i) {
        if (counts[i] < min_count) continue;
        L.items.insert(L.items.end(), cands[i], cands[i] + cands.k);
        L.support.push_back(counts[i]);
    }
    return L;
}

}  // namespace

MiningResult mine(const RawDataset& data, const Options& opt) {
    const double t_start = wall_time();
    const bool parallel = opt.strategy != Strategy::Sequential;
    const int threads = parallel ? std::max(1, opt.threads) : 1;

    MiningResult res;
    res.num_transactions = data.db.size();
    res.min_count = absolute_support(opt, res.num_transactions);

    // ---- Pass 1: count single items --------------------------------------------
    double t0 = wall_time();
    const std::vector<count_t> support = count_items(data, threads);
    LevelStats s1;
    s1.k = 1;
    s1.candidates = static_cast<std::size_t>(
        std::count_if(support.begin(), support.end(), [](count_t c) { return c > 0; }));
    s1.time_count = wall_time() - t0;
    res.num_items = s1.candidates;

    // ---- Preprocessing: frequent items get dense ids by increasing support -------
    // Rare items first keeps the top of the trie narrow: the subtrees with many
    // children hang below items that few transactions reach.
    t0 = wall_time();
    std::vector<item_t> frequent;
    for (std::size_t it = 0; it < support.size(); ++it)
        if (support[it] >= res.min_count) frequent.push_back(static_cast<item_t>(it));
    std::stable_sort(frequent.begin(), frequent.end(),
                     [&](item_t a, item_t b) { return support[a] < support[b]; });

    std::vector<item_t> dense(support.size(), CandidateTrie::kNone);
    ItemsetTable L1;
    L1.k = 1;
    for (std::size_t i = 0; i < frequent.size(); ++i) {
        dense[frequent[i]] = static_cast<item_t>(i);
        L1.items.push_back(static_cast<item_t>(i));
        L1.support.push_back(support[frequent[i]]);
    }
    res.label = frequent;
    s1.frequent = L1.size();
    res.stats.push_back(s1);

    const TransactionDB db = recode(data.db, dense, threads);
    res.time_preprocess = wall_time() - t0;
    if (L1.size() == 0) {
        res.time_total = wall_time() - t_start;
        return res;
    }
    res.levels.push_back(std::move(L1));

    // ---- Passes k = 2, 3, ...: generate candidates, count, keep the frequent ones --
    CandidateTrie trie;
    for (std::uint32_t k = 2; opt.max_k == 0 || k <= opt.max_k; ++k) {
        const ItemsetTable& prev = res.levels.back();
        if (prev.size() < 2) break;  // nothing to join

        LevelStats st;
        st.k = k;
        t0 = wall_time();
        const ItemsetTable cands = apriori_gen(prev, threads);
        st.candidates = cands.size();
        if (st.candidates > 0) trie.build(cands, frequent.size());
        const double t1 = wall_time();
        st.time_gen = t1 - t0;

        ItemsetTable Lk;
        if (st.candidates > 0) {
            const std::vector<count_t> counts = count_support(trie, db, opt.strategy, threads);
            Lk = select_frequent(cands, counts, res.min_count);
        }
        st.frequent = Lk.size();
        st.time_count = wall_time() - t1;
        res.stats.push_back(st);

        if (Lk.size() == 0) break;
        res.levels.push_back(std::move(Lk));
    }

    res.time_total = wall_time() - t_start;
    return res;
}

}  // namespace apriori
