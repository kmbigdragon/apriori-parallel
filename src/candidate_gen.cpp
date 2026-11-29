#include "candidate_gen.hpp"

#include <omp.h>

#include <algorithm>
#include <cstdint>

namespace apriori {

namespace {

// Binary search for the itemset x (L.k items) in the sorted table L.
bool contains(const ItemsetTable& L, const item_t* x) {
    const std::uint32_t m = L.k;
    std::size_t lo = 0, hi = L.size();
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (std::lexicographical_compare(L[mid], L[mid] + m, x, x + m))
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < L.size() && std::equal(x, x + m, L[lo]);
}

// end[i] = index just past the block of itemsets that share their first k-2 items with
// L[i]. Join partners of L[i] are exactly L[i+1 .. end[i]).
std::vector<std::size_t> block_ends(const ItemsetTable& L) {
    const std::size_t n = L.size();
    const std::uint32_t prefix = L.k - 1;
    std::vector<std::size_t> end(n);
    if (n == 0) return end;
    end[n - 1] = n;
    for (std::size_t i = n - 1; i-- > 0;)
        end[i] = std::equal(L[i], L[i] + prefix, L[i + 1]) ? end[i + 1] : i + 1;
    return end;
}

// Appends to `out` every candidate whose first parent is L[i], in lexicographic order.
// `cand` and `sub` are scratch buffers of size k and k-1.
void extend(const ItemsetTable& L, std::size_t i, std::size_t block_end, std::vector<item_t>& out,
            std::vector<item_t>& cand, std::vector<item_t>& sub) {
    const std::uint32_t k = L.k + 1;
    std::copy(L[i], L[i] + L.k, cand.begin());
    for (std::size_t j = i + 1; j < block_end; ++j) {
        cand[k - 1] = L[j][k - 2];
        // Prune. Removing item k-1 gives L[i] and removing item k-2 gives L[j], both
        // frequent, so only removals at positions 0 .. k-3 need a lookup.
        bool keep = true;
        for (std::uint32_t drop = 0; keep && drop + 2 < k; ++drop) {
            std::copy(cand.begin(), cand.begin() + drop, sub.begin());
            std::copy(cand.begin() + drop + 1, cand.end(), sub.begin() + drop);
            keep = contains(L, sub.data());
        }
        if (keep) out.insert(out.end(), cand.begin(), cand.end());
    }
}

}  // namespace

ItemsetTable apriori_gen(const ItemsetTable& prev, int threads) {
    ItemsetTable next;
    next.k = prev.k + 1;
    const std::size_t n = prev.size();
    if (n < 2) return next;
    const std::vector<std::size_t> end = block_ends(prev);

    if (threads <= 1) {
        std::vector<item_t> cand(next.k), sub(next.k - 1);
        for (std::size_t i = 0; i < n; ++i) extend(prev, i, end[i], next.items, cand, sub);
        return next;
    }

    // Parallel version. The work per parent is very uneven (for k = 2 the first item
    // has |L1|-1 partners, the last has none), so parents are split into small chunks
    // handed out dynamically. Each chunk has its own output buffer; concatenating the
    // buffers in chunk order keeps C_k sorted, exactly as in the sequential version.
    const std::size_t chunk = 16;
    const std::int64_t num_chunks = static_cast<std::int64_t>((n + chunk - 1) / chunk);
    std::vector<std::vector<item_t>> parts(static_cast<std::size_t>(num_chunks));

#pragma omp parallel num_threads(threads)
    {
        std::vector<item_t> cand(next.k), sub(next.k - 1), local;
#pragma omp for schedule(dynamic, 1)
        for (std::int64_t c = 0; c < num_chunks; ++c) {
            const std::size_t lo = static_cast<std::size_t>(c) * chunk;
            const std::size_t hi = std::min(n, lo + chunk);
            local.clear();
            for (std::size_t i = lo; i < hi; ++i) extend(prev, i, end[i], local, cand, sub);
            // One write per chunk: neighbouring vector headers in `parts` share cache
            // lines, so growing parts[c] element by element would cause false sharing.
            parts[static_cast<std::size_t>(c)].assign(local.begin(), local.end());
        }
    }

    std::vector<std::size_t> offset(parts.size() + 1, 0);
    for (std::size_t c = 0; c < parts.size(); ++c) offset[c + 1] = offset[c] + parts[c].size();
    next.items.resize(offset.back());

#pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
    for (std::int64_t c = 0; c < num_chunks; ++c) {
        const auto& part = parts[static_cast<std::size_t>(c)];
        std::copy(part.begin(), part.end(),
                  next.items.begin() + static_cast<std::ptrdiff_t>(offset[c]));
    }
    return next;
}

}  // namespace apriori
