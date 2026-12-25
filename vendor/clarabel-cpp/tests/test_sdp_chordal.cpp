// Port of Clarabel.rs tests/sdp_chordal.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
sdp_chordal_data() {
    CscMatrix P(8, 8, {0, 0, 0, 0, 0, 0, 0, 0, 0}, {}, {});
    std::vector<double> q = {-1.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0};

    const double SQRT2 = std::sqrt(2.0);
    CscMatrix A(28, 8,                                     // m, n
                {0, 1, 4, 5, 8, 9, 10, 13, 16},            // colptr
                {24, 7, 10, 22, 8, 12, 15, 25, 9, 13, 18, 21, 26, 0, 23, 27}, // rowval
                {-1.0,   -SQRT2, -1.0,   -1.0,   -SQRT2, -SQRT2, -1.0,   -1.0,
                 -SQRT2, -SQRT2, -SQRT2, -1.0,   -1.0,   -1.0,   -1.0,   -1.0});

    std::vector<double> b = {
        0.0, 3.0, 2. * SQRT2, 2.0, SQRT2, SQRT2, 3.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,       0.0, 0.0,   0.0,   0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,       0.0, 0.0,   0.0,   0.0, 0.0,
    };

    std::vector<SupportedConeT> cones = {
        SupportedConeT::NonnegativeConeT(1),
        SupportedConeT::PSDTriangleConeT(6),
        SupportedConeT::PowerConeT(0.3333333333333333),
        SupportedConeT::PowerConeT(0.5),
    };

    return {P, q, A, b, cones};
}

static void test_sdp_chordal() {
    auto [P, c, A, b, cones] = sdp_chordal_data();

    DefaultSettings settings;
    settings.verbose = true;
    settings.chordal_decomposition_enable = true;
    settings.chordal_decomposition_compact = true;
    settings.chordal_decomposition_complete_dual = true;
    settings.chordal_decomposition_merge_method = "clique_graph";
    settings.max_iter = 50;

    for (bool compact : {false, true}) {
        for (bool complete_dual : {false, true}) {
            for (const char *merge_method : {"clique_graph", "parent_child", "none"}) {
                settings.chordal_decomposition_compact = compact;
                settings.chordal_decomposition_complete_dual = complete_dual;
                settings.chordal_decomposition_merge_method = merge_method;
                DefaultSolver solver(P, c, A, b, cones, settings);
                solver.solve();
                CHECK(solver.solution.status == SolverStatus::Solved);
            }
        }
    }
}

static void test_presolve_chordal_guard() {
    // presolve elimination + chordal decomposition is rejected loudly
    // (upstream latent defect: silent wrong answers or crashes)
    auto [P, c, A, b, cones] = sdp_chordal_data();

    // force an eliminable infinite bound in the leading NN cone
    b[0] = 1e30;

    DefaultSettings settings;
    settings.chordal_decomposition_enable = true;
    settings.presolve_enable = true;

    bool threw = false;
    try {
        DefaultSolver solver(P, c, A, b, cones, settings);
    } catch (const std::runtime_error &e) {
        threw = std::string(e.what()).find("presolve and chordal") != std::string::npos;
    }
    CHECK(threw);

    // with presolve disabled the guard must NOT fire and the solve
    // must run normally (the 1e30-scaled problem itself is badly
    // conditioned, so any normal terminal status is acceptable —
    // we only require a clean construction and termination)
    settings.presolve_enable = false;
    bool ok = true;
    try {
        DefaultSolver solver(P, c, A, b, cones, settings);
        solver.solve();
        ok = (solver.solution.status != SolverStatus::Unsolved &&
              solver.solution.status != SolverStatus::NumericalError);
    } catch (...) {
        ok = false;
    }
    CHECK(ok);
}

int main() {
    test_sdp_chordal();
    test_presolve_chordal_guard();
    return testutil::report("test_sdp_chordal");
}
