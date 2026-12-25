// Port of Clarabel.rs examples/rust/example_callback.rs
//
// Shows how to use a custom termination function to halt the solver.
#include "clarabel/clarabel.hpp"
#include <cstdio>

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

    // custom termination function
    solver.set_termination_callback([](const DefaultInfo &info) {
        if (info.iterations < 3) {
            std::printf("tick\n");
            return false; // continue
        }
        std::printf("BOOM!\n");
        return true; // stop
    });
    solver.solve();

    // custom termination function that carries internal state
    auto counter = std::make_shared<int>(0);
    solver.set_termination_callback([counter](const DefaultInfo &info) {
        *counter += 1;
        std::printf("Iteration %u: counter = %d\n", info.iterations, *counter);
        if (*counter < 3) {
            return false; // continue
        }
        std::printf("BOOM!\n");
        return true; // stop
    });
    solver.solve();

    // turn it off and run again
    solver.unset_termination_callback();
    solver.solve();
    return 0;
}
