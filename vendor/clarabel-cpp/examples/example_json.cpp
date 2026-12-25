// Port of Clarabel.rs examples/rust/example_json.rs
//
// Save problem data to a JSON file and reload it.
#include "clarabel/clarabel.hpp"
#include <cstdio>

using namespace clarabel;

int main() {
    CscMatrix P{{6., 0.}, {0., 4.}};
    std::vector<double> q = {-1., -4.};
    CscMatrix A{{1., -2.}, {1., 0.}, {0., 1.}, {-1., 0.}, {0., -1.}};
    std::vector<double> b = {0., 1., 1., 1., 1.};

    std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(1),
                                         SupportedConeT::NonnegativeConeT(4)};

    DefaultSettings settings;
    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();

    // write the problem to a file
    std::string path = "/tmp/clarabel_example.json";
    solver.save_to_file(path);
    std::printf("problem written to %s\n", path.c_str());

    // read the problem back and solve again
    DefaultSolver solver2 = DefaultSolver::load_from_file(path);
    solver2.solve();

    std::printf("reloaded solution matches: %s\n",
                solver.solution.x == solver2.solution.x ? "yes" : "no");
    return 0;
}
