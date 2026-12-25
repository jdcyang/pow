// Port of Clarabel.rs examples/rust/example_box.rs
#include "clarabel/clarabel.hpp"

using namespace clarabel;

int main() {
    size_t n = 200;

    CscMatrix P = CscMatrix::identity(n);

    // construct A = [I; -I]
    CscMatrix I1 = CscMatrix::identity(n);
    CscMatrix I2 = CscMatrix::identity(n);
    I2.negate();

    CscMatrix A = CscMatrix::vcat(I1, I2);

    std::vector<double> q(n, 1.0);
    std::vector<double> b(2 * n, 1.0);

    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(b.size())};

    DefaultSettings settings;
    settings.equilibrate_enable = true;
    settings.max_iter = 50;

    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();
    return 0;
}
