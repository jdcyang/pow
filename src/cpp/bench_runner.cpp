// Benchmark runner for reproducing the Clarabel paper (Goulart & Chen)
// numerical results with the C++ port (clarabel-cpp).
//
// Usage:
//   bench_runner <problem.json> [problem2.json ...] [--time-limit SECONDS] [--tag NAME]
//
// For each problem: loads the conic problem from JSON (Clarabel.rs serde
// format), solves with Clarabel default settings except:
//   - verbose          = false
//   - time_limit       = --time-limit (default 300s, 1800s for SDPLIB)
// This matches the ClarabelBenchmarks repo's SOLVER_CONFIG[:Clarabel],
// which is empty (all defaults, presolve enabled).
// Prints one CSV row per problem to stdout:
//   name,n,m,nnzP,nnzA,status,obj_val,obj_val_dual,solve_time,iterations,r_prim,r_dual

#include "clarabel/clarabel.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

using namespace clarabel;

static std::string basename_noext(const std::string &path) {
    size_t slash = path.find_last_of('/');
    size_t dot = path.find_last_of('.');
    std::string name = (slash == std::string::npos) ? path : path.substr(slash + 1);
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        name = path.substr(slash == std::string::npos ? 0 : slash + 1,
                           dot - (slash == std::string::npos ? 0 : slash + 1));
    }
    return name;
}

int main(int argc, char **argv) {
    double time_limit = 300.0;
    bool chordal = true;
    std::vector<std::string> files;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--time-limit" && i + 1 < argc) {
            time_limit = std::stod(argv[++i]);
        } else if (a == "--no-chordal") {
            chordal = false;
        } else if (a == "--tag" && i + 1 < argc) {
            ++i; // tag handled by driver script; ignored here
        } else {
            files.push_back(a);
        }
    }

    std::printf("name,n,m,nnzP,nnzA,status,obj_val,obj_val_dual,solve_time,"
                "iterations,r_prim,r_dual\n");

    for (const auto &path : files) {
        std::string name = basename_noext(path);
        size_t n = 0, m = 0, nnzP = 0, nnzA = 0;
        try {
            DefaultSettings settings; // all defaults (as in ClarabelBenchmarks)
            settings.verbose = false;
            settings.time_limit = time_limit;
            settings.chordal_decomposition_enable = chordal;

            DefaultSolver solver = DefaultSolver::load_from_file(path, settings);
            solver.solve();
            const auto &sol = solver.solution;

            // dimensions (recover from solution / problem data where possible)
            n = sol.x.size();
            m = sol.z.size();

            std::printf("%s,%zu,%zu,%zu,%zu,%s,%.10e,%.10e,%.6f,%u,%.3e,%.3e\n",
                        name.c_str(), n, m, nnzP, nnzA, to_string(sol.status),
                        (double)sol.obj_val, (double)sol.obj_val_dual,
                        sol.solve_time, sol.iterations, (double)sol.r_prim,
                        (double)sol.r_dual);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "ERROR %s: %s\n", name.c_str(), e.what());
            std::printf("%s,%zu,%zu,0,0,Error,nan,nan,%.6f,0,nan,nan\n",
                        name.c_str(), n, m, time_limit);
        }
        std::fflush(stdout);
    }
    return 0;
}
