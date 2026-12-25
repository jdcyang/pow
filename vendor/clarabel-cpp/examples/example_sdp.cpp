// Port of Clarabel.rs examples/rust/example_sdp.rs
#include "clarabel/clarabel.hpp"
#include <cmath>

using namespace clarabel;

int main() {
    size_t n = 3;
    size_t nvec = (n * (n + 1)) >> 1;

    // SDP Example
    CscMatrix P = CscMatrix::zeros(nvec, nvec);
    std::vector<double> c = {1., 0., 1., 0., 0., 1.};

    double sqrt2 = std::sqrt(2.0);
    CscMatrix A{
        {-1., 0., 0., 0., 0., 0.},     {0., -sqrt2, 0., 0., 0., 0.},
        {0., 0., -1., 0., 0., 0.},     {0., 0., 0., -sqrt2, 0., 0.},
        {0., 0., 0., 0., -sqrt2, 0.},  {0., 0., 0., 0., 0., -1.},
        {1., 4., 3., 8., 10., 6.},
    };

    std::vector<double> b = {0., 0., 0., 0., 0., 0., 1.};

    std::vector<SupportedConeT> cones = {SupportedConeT::PSDTriangleConeT(n),
                                         SupportedConeT::ZeroConeT(1)};

    DefaultSettings settings;

    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();
    return 0;
}
