// Shared test helpers for solver-level tests.
#pragma once

#include "clarabel/clarabel.hpp"
#include <cmath>
#include <cstdio>

using clarabel::CscMatrix;
using clarabel::DefaultSettings;
using clarabel::DefaultSolver;
using clarabel::SolverStatus;
using clarabel::SupportedConeT;

namespace testutil {

inline int &failures() {
    static int f = 0;
    return f;
}

inline bool approx_eq(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

inline double vec_dist(const std::vector<double> &a, const std::vector<double> &b) {
    return clarabel::vecmath::dist(a, b);
}

inline int report(const char *name) {
    if (failures() == 0) {
        std::printf("%s: OK\n", name);
        return 0;
    }
    std::printf("%s: %d FAILURES\n", name, failures());
    return 1;
}

} // namespace testutil

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                            \
            ++testutil::failures();                                                                \
        }                                                                                          \
    } while (0)
