// Port of Clarabel.rs examples/rust/example_powcone.rs
//
// Power Cone Example
//  max  x1^0.6 y^0.4 + x2^0.1
//  s.t. x1, y, x2 >= 0
//       x1 + 2y + 3x2 == 3
//  which is equivalent to
//  max z1 + z2
//  s.t. (x1, y, z1) in K_pow(0.6)
//       (x2, 1, z2) in K_pow(0.1)
//       x1 + 2y + 3x2 == 3
#include "clarabel/clarabel.hpp"

using namespace clarabel;

int main() {
    CscMatrix P = CscMatrix::zeros(6, 6);
    std::vector<double> q = {0., 0., -1., 0., 0., -1.};

    CscMatrix A{
        {-1., 0., 0., 0., 0., 0.}, {0., -1., 0., 0., 0., 0.},
        {0., 0., -1., 0., 0., 0.}, {0., 0., 0., -1., 0., 0.},
        {0., 0., 0., 0., -1., 0.}, {0., 0., 0., 0., 0., -1.},
        {1., 2., 0., 3., 0., 0.},  {0., 0., 0., 0., 1., 0.},
    };
    std::vector<double> b = {0., 0., 0., 0., 0., 0., 3., 1.};

    std::vector<SupportedConeT> cones = {
        SupportedConeT::PowerConeT(0.6), SupportedConeT::PowerConeT(0.1),
        SupportedConeT::ZeroConeT(1), SupportedConeT::ZeroConeT(1)};

    DefaultSettings settings;
    settings.verbose = true;
    settings.max_iter = 100;

    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();
    return 0;
}
