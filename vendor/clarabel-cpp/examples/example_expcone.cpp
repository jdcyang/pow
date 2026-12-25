// Port of Clarabel.rs examples/rust/example_expcone.rs
//
// Exponential Cone Example
// max  x
// s.t. y * exp(x / y) <= z
//      y == 1, z == exp(5)
#include "clarabel/clarabel.hpp"
#include <cmath>

using namespace clarabel;

int main() {
    CscMatrix P = CscMatrix::zeros(3, 3);
    std::vector<double> q = {-1., 0., 0.};

    CscMatrix A{
        {-1., 0., 0.}, {0., -1., 0.}, {0., 0., -1.}, {0., 1., 0.}, {0., 0., 1.},
    };
    std::vector<double> b = {0., 0., 0., 1., std::exp(5.0)};

    std::vector<SupportedConeT> cones = {SupportedConeT::ExponentialConeT(),
                                         SupportedConeT::ZeroConeT(2)};

    DefaultSettings settings;
    settings.verbose = true;

    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();
    return 0;
}
