// Candidate generation: apriori-gen from Agrawal & Srikant (1994), section 2.1.1.
#pragma once

#include "types.hpp"

namespace apriori {

// Builds the candidates C_k from the frequent (k-1)-itemsets L_{k-1}.
//   join : p, q in L_{k-1} that share their first k-2 items give p + {last item of q}.
//   prune: drop the candidate if one of its (k-1)-subsets is not in L_{k-1}.
// `prev` must be in lexicographic order; the result is too, whatever `threads` is.
// threads <= 1 runs plain sequential code (the baseline).
ItemsetTable apriori_gen(const ItemsetTable& prev, int threads);

}  // namespace apriori
