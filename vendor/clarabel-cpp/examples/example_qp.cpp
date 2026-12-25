// Port of Clarabel.rs examples/rust/example_qp.rs
#include "clarabel/clarabel.hpp"
#include <cstdio>

using namespace clarabel;

static void print_vec(const char *name, const std::vector<double> &v) {
    std::printf("%s = [", name);
    for (size_t i = 0; i < v.size(); ++i) {
        std::printf("%s%.6g", i ? ", " : "", v[i]);
    }
    std::printf("]\n");
}

int main() {
    // QP Example

    CscMatrix P{{6., 0.}, {0., 4.}};
    std::vector<double> q = {-1., -4.};

    CscMatrix A{{1., -2.}, // <-- LHS of equality constraint (lower bound)
                {1., 0.},  // <-- LHS of inequality constraint (upper bound)
                {0., 1.},  // <-- LHS of inequality constraint (upper bound)
                {-1., 0.}, // <-- LHS of inequality constraint (lower bound)
                {0., -1.}}; // <-- LHS of inequality constraint (lower bound)

    std::vector<double> b = {0., 1., 1., 1., 1.};

    std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(1),
                                         SupportedConeT::NonnegativeConeT(4)};

    DefaultSettings settings;

    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();

    print_vec("Solution(x)    ", solver.solution.x);
    print_vec("Multipliers (z)", solver.solution.z);
    print_vec("Slacks (s)     ", solver.solution.s);
    return 0;
}
