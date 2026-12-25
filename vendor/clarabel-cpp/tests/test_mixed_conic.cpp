// Port of Clarabel.rs tests/mixed_conic.rs
#include "test_common.hpp"

using namespace clarabel;

static void test_mixed_conic_feasible() {
    // solves a problem with a mix of symmetric and asymmetric
    // cones.  This exercises the barrier methods and unit
    // initializations of the symmetric cones
    size_t n = 3;
    CscMatrix P = CscMatrix::identity(3);
    std::vector<double> c = {1., 1., 1.};

    CscMatrix I = CscMatrix::identity(3);

    // put a 3 dimensional vector into the composition of multiple
    // cones, all with b = 0 on the RHS
    std::vector<SupportedConeT> cones = {
        SupportedConeT::ZeroConeT(3),
        SupportedConeT::NonnegativeConeT(3),
        SupportedConeT::SecondOrderConeT(3),
        SupportedConeT::PowerConeT(0.5),
        SupportedConeT::ExponentialConeT(),
    };

    CscMatrix A = CscMatrix::vcat(I, I);
    A = CscMatrix::vcat(A, A);
    A = CscMatrix::vcat(A, I); // produces 5 stacked copies of I

    std::vector<double> b(5 * n, 0.);

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(std::fabs(solver.info.cost_primal - 0.) <= 1e-8);

    // re-solve with min_switch_step_length so large that it
    // forces the solver to use the barrier method for
    // non-symmetric cones.  This hits some code paths that are
    // otherwise not tested
    DefaultSettings new_settings;
    new_settings.min_switch_step_length = 0.999;

    solver.update_settings(new_settings);
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(std::fabs(solver.info.cost_primal - 0.) <= 1e-8);
}

int main() {
    test_mixed_conic_feasible();
    return testutil::report("test_mixed_conic");
}
