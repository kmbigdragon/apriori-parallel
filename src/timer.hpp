// Wall-clock time in seconds.
//
// omp_get_wtime() would be the usual choice, but with MinGW-w64 (MSYS2) its resolution
// is only 1 ms (omp_get_wtick() == 0.001), too coarse for the short passes of Apriori.
// steady_clock has 100 ns resolution there and is monotonic everywhere.
#pragma once

#include <chrono>

namespace apriori {

inline double wall_time() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

}  // namespace apriori
