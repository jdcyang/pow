// Port of Clarabel.rs examples/rust/example_socp.rs
#include "clarabel/clarabel.hpp"
#include <cstdio>

using namespace clarabel;

int main() {
    // SOCP Example

    CscMatrix P{{0., 0.}, {0., 2.}};
    std::vector<double> q = {0., 0.};

    CscMatrix A{{0., 0.}, {-2., 0.}, {0., -1.}};
    std::vector<double> b = {1., -2., -2.};

    std::vector<SupportedConeT> cones = {SupportedConeT::SecondOrderConeT(3)};

    DefaultSettings settings;

    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();

    std::printf("Solution = [");
    for (size_t i = 0; i < solver.solution.x.size(); ++i) {
        std::printf("%s%.6g", i ? ", " : "", solver.solution.x[i]);
    }
    std::printf("]\n");
    return 0;
}
