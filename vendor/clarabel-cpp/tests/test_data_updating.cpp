// Port of Clarabel.rs tests/data_updating.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>, DefaultSettings>
updating_test_data() {
    // huge values to ensure equilibration
    // scaling term is small and carries
    // through update
    CscMatrix P{{40000., 1.}, {1., 20000.}};
    std::vector<double> q = {10000., 10000.};

    // A = [I; -I]
    CscMatrix A0 = CscMatrix::identity(2);
    CscMatrix A1 = A0;
    A1.negate();
    CscMatrix A = CscMatrix::vcat(A1, A0);

    std::vector<double> b = {1., 1., 1., 1.};

    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(2),
                                         SupportedConeT::NonnegativeConeT(2)};

    DefaultSettings settings;
    settings.presolve_enable = false;
    settings.input_sparse_dropzeros = false;
    settings.equilibrate_enable = true;

    return {P, q, A, b, cones, settings};
}

template <typename F> static bool no_throw(F &&f) {
    try {
        f();
    } catch (...) {
        return false;
    }
    return true;
}

static void test_update_P_matrix_form() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);
    solver1.solve();

    CscMatrix P2 = P.to_triu();
    P2.nzval[0] = 100.;

    CHECK(no_throw([&] { solver1.update_P(P2); }));
    solver1.solve();

    DefaultSolver solver2(P2, q, A, b, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_P_vector_form() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);
    solver1.solve();

    CscMatrix P2 = P.to_triu();
    P2.nzval[0] = 100.;

    CHECK(no_throw([&] { solver1.update_P(std::span<const double>(P2.nzval)); }));
    solver1.solve();

    DefaultSolver solver2(P2, q, A, b, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_P_tuple() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);
    solver1.solve();

    std::pair<std::vector<size_t>, std::vector<double>> Pdata{{1, 2}, {3., 5.}};
    CHECK(no_throw([&] { solver1.update_P(Pdata); }));
    solver1.solve();

    double P00 = P.nzval[0];
    CscMatrix P2{{P00, 3.}, {0., 5.}};
    DefaultSolver solver2(P2, q, A, b, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_A_matrix_form() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);

    CscMatrix A2 = A;
    A2.nzval[2] = -1000.;

    // intention was to update the entry at position (1,1).  Did it work?
    CHECK(A2.get_entry(1, 1).value() == -1000.);

    CHECK(no_throw([&] { solver1.update_A(A2); }));
    solver1.solve();

    DefaultSolver solver2(P, q, A2, b, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_A_vector_form() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);
    solver1.solve();

    CscMatrix A2 = A;
    A2.nzval[2] = -1000.;
    CHECK(A2.get_entry(1, 1).value() == -1000.);

    CHECK(no_throw([&] { solver1.update_A(std::span<const double>(A2.nzval)); }));
    solver1.solve();

    DefaultSolver solver2(P, q, A2, b, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_A_tuple_form() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);
    solver1.solve();

    std::pair<std::vector<size_t>, std::vector<double>> Adata{{1, 2}, {0.5, -0.5}};
    CHECK(no_throw([&] { solver1.update_A(Adata); }));
    solver1.solve();

    CscMatrix A2 = A;
    A2.nzval[1] = 0.5;
    A2.nzval[2] = -0.5;
    DefaultSolver solver2(P, q, A2, b, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_q() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);
    solver1.solve();

    std::vector<double> q2 = q;
    q2[1] = 10.;

    CHECK(no_throw([&] { solver1.update_q(std::span<const double>(q2)); }));
    solver1.solve();

    DefaultSolver solver2(P, q2, A, b, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_q_tuple() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);
    solver1.solve();

    std::pair<std::vector<size_t>, std::vector<double>> qdata{{1}, {10.}};
    CHECK(no_throw([&] { solver1.update_q(qdata); }));
    solver1.solve();

    std::vector<double> q2 = q;
    q2[1] = 10.;
    DefaultSolver solver2(P, q2, A, b, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_b() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);
    solver1.solve();

    std::vector<double> b2 = b;
    b2[0] = 0.;

    CHECK(no_throw([&] { solver1.update_b(std::span<const double>(b2)); }));
    solver1.solve();

    DefaultSolver solver2(P, q, A, b2, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_b_tuple() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver1(P, q, A, b, cones, settings);
    solver1.solve();

    std::pair<std::vector<size_t>, std::vector<double>> bdata{{1, 3}, {0., 0.}};
    CHECK(no_throw([&] { solver1.update_b(bdata); }));
    solver1.solve();

    std::vector<double> b2 = {1., 0., 1., 0.};
    DefaultSolver solver2(P, q, A, b2, cones, settings);
    solver2.solve();

    CHECK(testutil::vec_dist(solver1.solution.x, solver2.solution.x) <= 1e-7);
}

static void test_update_noops() {
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();

    std::vector<double> empty;

    // apply no-op updates to check for crashes
    CHECK(no_throw([&] { solver.update_P(std::span<const double>(empty)); }));
    CHECK(no_throw([&] { solver.update_A(std::span<const double>(empty)); }));
    CHECK(no_throw([&] { solver.update_q(std::span<const double>(empty)); }));
    CHECK(no_throw([&] { solver.update_b(std::span<const double>(empty)); }));

    CscMatrix P2 = P.to_triu();
    CHECK(no_throw([&] { solver.update_data(P2, empty, A, b); }));
}

static void test_fail_on_presolve_enable() {
    auto [P, q, A, b0, cones, settings0] = updating_test_data();

    {
        // presolve enabled but nothing eliminated
        DefaultSettings settings = settings0;
        settings.presolve_enable = true;
        DefaultSolver solver(P, q, A, b0, cones, settings);
        CHECK(solver.is_data_update_allowed());
    }
    {
        // presolve disabled in settings
        std::vector<double> b = b0;
        b[0] = 1e40;
        DefaultSettings settings = settings0;
        settings.presolve_enable = false;
        DefaultSolver solver(P, q, A, b, cones, settings);
        CHECK(solver.is_data_update_allowed());
    }
    {
        // should be eliminated
        std::vector<double> b = b0;
        b[0] = 1e40;
        DefaultSettings settings = settings0;
        settings.presolve_enable = true;
        DefaultSolver solver(P, q, A, b, cones, settings);
        CHECK(!solver.is_data_update_allowed());

        std::vector<double> empty;
        // updates are rejected when presolve is active
        bool threw = false;
        try {
            solver.update_P(std::span<const double>(empty));
        } catch (const DataUpdateError &e) {
            threw = (e.kind == DataUpdateError::Kind::PresolveIsActive);
        }
        CHECK(threw);
        threw = false;
        try {
            solver.update_b(std::span<const double>(empty));
        } catch (const DataUpdateError &e) {
            threw = (e.kind == DataUpdateError::Kind::PresolveIsActive);
        }
        CHECK(threw);
    }
}

static void test_update_index_truncation() {
    // Rust's zip(indices, values) truncates to the shorter input;
    // mismatched lengths must not read out of bounds
    auto [P, q, A, b, cones, settings] = updating_test_data();
    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();

    std::pair<std::vector<size_t>, std::vector<double>> qdata{{0, 1}, {10.}};
    CHECK(no_throw([&] { solver.update_q(qdata); }));

    std::pair<std::vector<size_t>, std::vector<double>> bdata{{0, 1, 3}, {7., 8.}};
    CHECK(no_throw([&] { solver.update_b(bdata); }));
}

int main() {
    test_update_P_matrix_form();
    test_update_P_vector_form();
    test_update_P_tuple();
    test_update_A_matrix_form();
    test_update_A_vector_form();
    test_update_A_tuple_form();
    test_update_q();
    test_update_q_tuple();
    test_update_b();
    test_update_b_tuple();
    test_update_noops();
    test_update_index_truncation();
    test_fail_on_presolve_enable();
    return testutil::report("test_data_updating");
}
