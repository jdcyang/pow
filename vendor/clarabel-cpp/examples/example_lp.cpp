// Port of Clarabel.rs examples/rust/example_lp.rs
#include "clarabel/clarabel.hpp"

using namespace clarabel;

int main() {
    CscMatrix P = CscMatrix::zeros(2, 2);
    std::vector<double> q = {1., -1.};

    // a 2-d box constraint, separated into 4 inequalities: A = [I; -I]
    CscMatrix A{{1., 0.}, {0., 1.}, {-1., 0.}, {0., -1.}};
    std::vector<double> b = {1., 1., 1., 1.};

    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(4)};

    DefaultSettings settings;
    settings.equilibrate_enable = true;
    settings.max_iter = 50;

    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();
    return 0;
}
