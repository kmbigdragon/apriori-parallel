// Command-line front end: load a dataset, mine it, report statistics and itemsets.
//
// Example:  apriori -i data/raw/chess.dat -s 0.8 -a cd -t 8 -o chess_80.txt
// Run `apriori --help` for every option.

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "apriori.hpp"
#include "dataset.hpp"
#include "timer.hpp"

using namespace apriori;

namespace {

struct Args {
    std::string input;
    std::string output;
    std::string schedule;
    Options opt;
    bool json = false;
};

const char* kUsage =
    "Usage: apriori -i FILE (-s FRACTION | -c COUNT) [options]\n"
    "\n"
    "Mines all frequent itemsets with Apriori, sequentially or in parallel with OpenMP.\n"
    "\n"
    "  -i, --input FILE     transactions, one per line, items are integers (FIMI format)\n"
    "  -s, --support X      minimum support as a fraction of the transactions, 0 < X <= 1\n"
    "  -c, --count N        minimum support as a number of transactions\n"
    "  -a, --algo NAME      seq | cd | dd | atomic                         (default: cd)\n"
    "                         seq    sequential baseline\n"
    "                         cd     Count Distribution: split transactions, private counters\n"
    "                         dd     Data Distribution: split candidates, shared counters\n"
    "                         atomic split transactions, shared counters with omp atomic\n"
    "  -t, --threads N      number of OpenMP threads           (default: all available)\n"
    "      --schedule S     schedule of the loops over transactions (cd, atomic):\n"
    "                       static | dynamic | guided, optionally ',CHUNK'\n"
    "                       (default: OMP_SCHEDULE if set, otherwise dynamic,64)\n"
    "  -k, --max-k K        stop after itemsets of size K\n"
    "  -o, --output FILE    write the frequent itemsets to FILE ('-' = standard output)\n"
    "                       one per line: items, then the support in parentheses\n"
    "      --json           print the statistics as a single JSON object\n"
    "  -h, --help           show this help\n";

[[noreturn]] void usage_error(const std::string& msg) {
    std::fprintf(stderr, "apriori: %s\n\n%s", msg.c_str(), kUsage);
    std::exit(2);
}

long long parse_int(const std::string& s, const std::string& what, long long lo) {
    try {
        std::size_t used = 0;
        const long long v = std::stoll(s, &used);
        if (used == s.size() && v >= lo) return v;
    } catch (const std::exception&) {
    }
    usage_error("invalid value for " + what + ": '" + s + "'");
}

Args parse_args(int argc, char** argv) {
    Args a;
    a.opt.threads = omp_get_max_threads();
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage_error("missing value after " + arg);
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            std::fputs(kUsage, stdout);
            std::exit(0);
        } else if (arg == "-i" || arg == "--input") {
            a.input = value();
        } else if (arg == "-s" || arg == "--support") {
            const std::string v = value();
            try {
                a.opt.min_support = std::stod(v);
            } catch (const std::exception&) {
                usage_error("invalid support: '" + v + "'");
            }
            if (!(a.opt.min_support > 0.0 && a.opt.min_support <= 1.0))
                usage_error("--support must be in (0, 1]; use --count for an absolute value");
        } else if (arg == "-c" || arg == "--count") {
            a.opt.min_count = static_cast<count_t>(parse_int(value(), arg, 1));
        } else if (arg == "-a" || arg == "--algo") {
            const std::string v = value();
            if (!parse_strategy(v, a.opt.strategy)) usage_error("unknown algorithm '" + v + "'");
        } else if (arg == "-t" || arg == "--threads") {
            a.opt.threads = static_cast<int>(parse_int(value(), arg, 1));
        } else if (arg == "--schedule") {
            a.schedule = value();
        } else if (arg == "-k" || arg == "--max-k") {
            a.opt.max_k = static_cast<std::uint32_t>(parse_int(value(), arg, 1));
        } else if (arg == "-o" || arg == "--output") {
            a.output = value();
        } else if (arg == "--json") {
            a.json = true;
        } else {
            usage_error("unknown option '" + arg + "'");
        }
    }
    if (a.input.empty()) usage_error("no input file (-i)");
    if (a.opt.min_support == 0.0 && a.opt.min_count == 0) usage_error("give -s or -c");
    if (a.opt.strategy == Strategy::Sequential) a.opt.threads = 1;
    return a;
}

// Applies --schedule (or the default) to the schedule(runtime) loops.
void set_schedule(const std::string& spec) {
    if (spec.empty() && std::getenv("OMP_SCHEDULE") != nullptr) return;  // keep the env value
    const std::string s = spec.empty() ? "dynamic,64" : spec;
    const std::size_t comma = s.find(',');
    const std::string kind = s.substr(0, comma);
    const int chunk = comma == std::string::npos
                          ? 0
                          : static_cast<int>(parse_int(s.substr(comma + 1), "--schedule chunk", 1));
    if (kind == "static")
        omp_set_schedule(omp_sched_static, chunk);
    else if (kind == "dynamic")
        omp_set_schedule(omp_sched_dynamic, chunk);
    else if (kind == "guided")
        omp_set_schedule(omp_sched_guided, chunk);
    else
        usage_error("unknown schedule '" + kind + "'");
}

std::string schedule_string() {
    omp_sched_t kind;
    int chunk = 0;
    omp_get_schedule(&kind, &chunk);
    // The monotonic modifier may be OR-ed into the kind; strip it.
    const int base = static_cast<int>(kind) & 0xff;
    std::string name = base == omp_sched_static    ? "static"
                       : base == omp_sched_dynamic ? "dynamic"
                       : base == omp_sched_guided  ? "guided"
                                                   : "auto";
    if (chunk > 0) name += "," + std::to_string(chunk);
    return name;
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

// One itemset per line, original labels in increasing order, then "(support)".
void write_itemsets(const MiningResult& res, const std::string& path) {
    std::FILE* f = path == "-" ? stdout : std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::string buf;
    std::vector<item_t> labels;
    for (const auto& level : res.levels) {
        for (std::size_t i = 0; i < level.size(); ++i) {
            labels.clear();
            for (std::uint32_t j = 0; j < level.k; ++j) labels.push_back(res.label[level[i][j]]);
            std::sort(labels.begin(), labels.end());
            for (item_t x : labels) buf += std::to_string(x) + ' ';
            buf += '(' + std::to_string(level.support[i]) + ")\n";
            if (buf.size() > (1u << 20)) {
                std::fwrite(buf.data(), 1, buf.size(), f);
                buf.clear();
            }
        }
    }
    std::fwrite(buf.data(), 1, buf.size(), f);
    if (f != stdout) std::fclose(f);
}

void print_json(const Args& a, const MiningResult& res, double t_load) {
    std::printf(
        "{\"dataset\": \"%s\", \"algorithm\": \"%s\", \"threads\": %d, \"schedule\": \"%s\", ",
        json_escape(a.input).c_str(), strategy_name(a.opt.strategy), a.opt.threads,
        schedule_string().c_str());
    std::printf(
        "\"min_support\": %.10g, \"min_count\": %u, \"transactions\": %zu, \"items\": %zu, ",
        a.opt.min_count > 0
            ? static_cast<double>(res.min_count) / static_cast<double>(res.num_transactions)
            : a.opt.min_support,
        res.min_count, res.num_transactions, res.num_items);
    std::printf(
        "\"frequent_itemsets\": %zu, \"time_load\": %.6f, \"time_preprocess\": %.6f, "
        "\"time_total\": %.6f, \"levels\": [",
        res.total_frequent(), t_load, res.time_preprocess, res.time_total);
    for (std::size_t i = 0; i < res.stats.size(); ++i) {
        const LevelStats& s = res.stats[i];
        std::printf(
            "%s{\"k\": %u, \"candidates\": %zu, \"frequent\": %zu, \"time_gen\": %.6f, "
            "\"time_count\": %.6f}",
            i ? ", " : "", s.k, s.candidates, s.frequent, s.time_gen, s.time_count);
    }
    std::printf("]}\n");
}

void print_table(const Args& a, const MiningResult& res, double t_load) {
    std::printf("Apriori (OpenMP): algorithm %s, %d thread(s)", strategy_name(a.opt.strategy),
                a.opt.threads);
    if (a.opt.strategy == Strategy::CountDistribution || a.opt.strategy == Strategy::SharedAtomic)
        std::printf(", schedule %s", schedule_string().c_str());
    std::printf("\nDataset      : %s\n", a.input.c_str());
    std::printf("Transactions : %zu, distinct items: %zu\n", res.num_transactions, res.num_items);
    if (a.opt.min_count > 0)
        std::printf("Min support  : %u transactions\n", res.min_count);
    else
        std::printf("Min support  : %g -> %u transactions\n", a.opt.min_support, res.min_count);
    std::printf("\n%4s %12s %12s %10s %10s\n", "k", "|C_k|", "|L_k|", "gen (s)", "count (s)");
    for (const LevelStats& s : res.stats)
        std::printf("%4u %12zu %12zu %10.4f %10.4f\n", s.k, s.candidates, s.frequent, s.time_gen,
                    s.time_count);
    std::printf("\nFrequent itemsets: %zu\n", res.total_frequent());
    std::printf("Time (s)     : load %.4f | preprocess %.4f | mining total %.4f\n", t_load,
                res.time_preprocess, res.time_total);
}

}  // namespace

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    omp_set_dynamic(0);  // always use exactly the requested number of threads
    set_schedule(a.schedule);

    try {
        const double t0 = wall_time();
        const RawDataset data = load_fimi(a.input);
        const double t_load = wall_time() - t0;

        const MiningResult res = mine(data, a.opt);

        if (!a.output.empty()) write_itemsets(res, a.output);
        if (a.output == "-") return 0;  // itemsets went to stdout; keep it clean
        if (a.json)
            print_json(a, res, t_load);
        else
            print_table(a, res, t_load);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "apriori: %s\n", e.what());
        return 1;
    }
    return 0;
}
