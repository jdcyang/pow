// Port of Clarabel.rs tests/json_io.rs
#include "test_common.hpp"

using namespace clarabel;

static void test_json_io() {
    CscMatrix P(1, 1, {0, 1}, {0}, {2.0});
    std::vector<double> q = {1.0};
    CscMatrix A(1, 1, {0, 1}, {0}, {-1.0});
    std::vector<double> b = {-2.0};
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(1)};

    DefaultSettings settings;
    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();

    // write the problem to a file
    std::string path = "/tmp/clarabel_test_json.json";
    solver.save_to_file(path);

    // read the problem from the file
    DefaultSolver solver2 = DefaultSolver::load_from_file(path);
    solver2.solve();
    CHECK(solver.solution.x == solver2.solution.x);

    // read the problem from the file with custom settings
    DefaultSettings settings2;
    settings2.max_iter = 1;
    DefaultSolver solver3 = DefaultSolver::load_from_file(path, settings2);
    solver3.solve();
    CHECK(solver3.solution.status == SolverStatus::MaxIterations);
}

int main() {
    test_json_io();
    return testutil::report("test_json_io");
}
