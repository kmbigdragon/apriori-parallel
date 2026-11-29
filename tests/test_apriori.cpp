// Correctness tests. Every strategy, with several thread counts, must return exactly the
// itemsets (and supports) found by brute force, which enumerates every subset of every
// transaction. Usage: test_apriori [path/to/data/sample]

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "apriori.hpp"
#include "dataset.hpp"

using namespace apriori;

namespace {

int failures = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                                   \
        }                                                                                 \
    } while (0)

using Transactions = std::vector<std::vector<item_t>>;
using ItemsetMap = std::map<std::vector<item_t>, count_t>;  // sorted labels -> support

const Strategy kAll[] = {Strategy::Sequential, Strategy::CountDistribution,
                         Strategy::DataDistribution, Strategy::SharedAtomic};

ItemsetMap to_map(const MiningResult& res) {
    ItemsetMap out;
    for (const auto& level : res.levels) {
        CHECK(level.support.size() == level.size());
        for (std::size_t i = 0; i < level.size(); ++i) {
            std::vector<item_t> s;
            for (std::uint32_t j = 0; j < level.k; ++j) s.push_back(res.label[level[i][j]]);
            std::sort(s.begin(), s.end());
            CHECK(out.emplace(s, level.support[i]).second);  // no itemset twice
        }
    }
    return out;
}

// Counts every non-empty subset of every transaction (transactions must be short).
ItemsetMap brute_force(const Transactions& db, count_t min_count, std::uint32_t max_k = 0) {
    std::map<item_t, int> index;
    for (const auto& t : db)
        for (item_t x : t) index.emplace(x, 0);
    std::vector<item_t> label;
    for (auto& [x, i] : index) {
        i = static_cast<int>(label.size());
        label.push_back(x);
    }
    if (label.size() > 24) throw std::logic_error("brute force: too many items");

    std::unordered_map<std::uint32_t, count_t> count;
    for (const auto& t : db) {
        std::uint32_t mask = 0;
        for (item_t x : t) mask |= 1u << index[x];
        for (std::uint32_t sub = mask; sub; sub = (sub - 1) & mask) ++count[sub];
    }
    ItemsetMap out;
    for (const auto& [mask, c] : count) {
        if (c < min_count) continue;
        std::vector<item_t> s;
        for (std::size_t b = 0; b < label.size(); ++b)
            if (mask >> b & 1u) s.push_back(label[b]);
        if (max_k == 0 || s.size() <= max_k) out.emplace(s, c);
    }
    return out;
}

// Transactions built from a few planted patterns plus noise, so that long itemsets are
// frequent. Labels are sparse (not 0..n-1) and lines contain duplicates on purpose.
Transactions random_db(std::mt19937& rng, int n, int num_items) {
    std::uniform_int_distribution<int> item(0, num_items - 1);
    std::uniform_real_distribution<double> coin(0.0, 1.0);
    auto label = [](int i) { return static_cast<item_t>(i * 7 + 3); };

    std::vector<std::vector<int>> patterns(4);
    for (auto& p : patterns) {
        const int size = 2 + static_cast<int>(rng() % 5);
        for (int j = 0; j < size; ++j) p.push_back(item(rng));
    }
    Transactions db(static_cast<std::size_t>(n));
    for (auto& t : db) {
        for (const auto& p : patterns)
            if (coin(rng) < 0.35)
                for (int x : p)
                    if (coin(rng) < 0.9) t.push_back(label(x));
        const int noise = static_cast<int>(rng() % 4);
        for (int j = 0; j < noise; ++j) t.push_back(label(item(rng)));
        if (!t.empty() && coin(rng) < 0.2) t.push_back(t.front());  // duplicate item
    }
    return db;
}

// Drops empty transactions, as make_dataset does, so brute force sees the same |D|.
Transactions non_empty(const Transactions& db) {
    Transactions out;
    for (const auto& t : db)
        if (!t.empty()) out.push_back(t);
    return out;
}

void test_against_brute_force() {
    std::mt19937 rng(2026);
    int cases = 0;
    for (int round = 0; round < 25; ++round) {
        const Transactions db = random_db(rng, 50 + static_cast<int>(rng() % 250), 14);
        const RawDataset data = make_dataset(db);
        const count_t n = static_cast<count_t>(data.db.size());
        for (count_t min_count : {1u, 2u, 3u, std::max(1u, n / 10), std::max(1u, n / 3)}) {
            const ItemsetMap expected = brute_force(non_empty(db), min_count);
            for (Strategy s : kAll) {
                for (int threads : {1, 2, 3, 8}) {
                    if (s == Strategy::Sequential && threads > 1) continue;
                    Options opt;
                    opt.min_count = min_count;
                    opt.strategy = s;
                    opt.threads = threads;
                    const ItemsetMap got = to_map(mine(data, opt));
                    if (got != expected) {
                        std::fprintf(stderr,
                                     "mismatch: round %d, min_count %u, %s, %d threads "
                                     "(%zu itemsets, expected %zu)\n",
                                     round, min_count, strategy_name(s), threads, got.size(),
                                     expected.size());
                        ++failures;
                    }
                    ++cases;
                }
            }
        }
    }
    std::printf("  brute force comparison: %d cases\n", cases);
}

void test_max_k() {
    std::mt19937 rng(7);
    const Transactions db = random_db(rng, 200, 12);
    const RawDataset data = make_dataset(db);
    for (std::uint32_t k : {1u, 2u, 3u}) {
        Options opt;
        opt.min_count = 3;
        opt.max_k = k;
        opt.threads = 4;
        CHECK(to_map(mine(data, opt)) == brute_force(non_empty(db), 3, k));
    }
}

// Larger random database: parallel strategies must agree with the sequential one.
void test_parallel_agrees_with_sequential() {
    std::mt19937 rng(99);
    const Transactions db = random_db(rng, 20000, 40);
    const RawDataset data = make_dataset(db);
    Options opt;
    opt.min_support = 0.01;
    opt.strategy = Strategy::Sequential;
    const ItemsetMap expected = to_map(mine(data, opt));
    CHECK(expected.size() > 100);
    for (Strategy s : kAll) {
        for (int threads : {2, 5, 16}) {
            opt.strategy = s;
            opt.threads = threads;
            CHECK(to_map(mine(data, opt)) == expected);
        }
    }
}

// The example database of Agrawal & Srikant (1994), section 2.1.1, minimum support 2.
void test_paper_example(const std::string& sample_dir) {
    const RawDataset data = load_fimi(sample_dir + "/agrawal94.dat");
    CHECK(data.db.size() == 4);
    const ItemsetMap expected = {
        {{1}, 2},    {{2}, 3},    {{3}, 3},    {{5}, 3},       {{1, 3}, 2},
        {{2, 3}, 2}, {{2, 5}, 3}, {{3, 5}, 2}, {{2, 3, 5}, 2},
    };
    for (Strategy s : kAll) {
        Options opt;
        opt.min_count = 2;
        opt.strategy = s;
        opt.threads = 3;
        CHECK(to_map(mine(data, opt)) == expected);
    }
}

void test_loader() {
    const char* path = "test_loader_tmp.dat";
    {
        std::FILE* f = std::fopen(path, "wb");
        std::fputs("3 1 3\r\n\r\n   \n2 7\t1\n5", f);  // CRLF, blank lines, dup, no final '\n'
        std::fclose(f);
    }
    const RawDataset ds = load_fimi(path);
    CHECK(ds.db.size() == 3);
    CHECK(ds.max_item == 7);
    CHECK(std::vector<item_t>(ds.db.begin(0), ds.db.begin(0) + ds.db.length(0)) ==
          (std::vector<item_t>{1, 3}));
    CHECK(std::vector<item_t>(ds.db.begin(1), ds.db.begin(1) + ds.db.length(1)) ==
          (std::vector<item_t>{1, 2, 7}));
    CHECK(ds.db.length(2) == 1 && ds.db.begin(2)[0] == 5);

    {
        std::FILE* f = std::fopen(path, "wb");
        std::fputs("1 2\n3 x 4\n", f);
        std::fclose(f);
    }
    bool threw = false;
    try {
        load_fimi(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    std::remove(path);
}

void test_relative_support() {
    Transactions db(100, std::vector<item_t>{1});
    for (int i = 0; i < 7; ++i) db[static_cast<std::size_t>(i)].push_back(2);
    Options opt;
    opt.min_support = 0.07;  // 0.07 * 100 must give 7, not 8
    const MiningResult res = mine(make_dataset(db), opt);
    CHECK(res.min_count == 7);
    CHECK(res.total_frequent() == 3);  // {1}, {2}, {1, 2}
}

}  // namespace

int main(int argc, char** argv) {
    const std::string sample_dir = argc > 1 ? argv[1] : "data/sample";
    std::printf("Running correctness tests\n");
    test_loader();
    test_relative_support();
    test_paper_example(sample_dir);
    test_max_k();
    test_parallel_agrees_with_sequential();
    test_against_brute_force();
    if (failures) {
        std::printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("All tests passed\n");
    return 0;
}
