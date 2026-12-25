// Port of Clarabel.rs tests/api_dimension_checks.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
api_dim_check_data() {
    CscMatrix P = CscMatrix::zeros(4, 4);
    std::vector<double> q(4, 0.);
    CscMatrix A = CscMatrix::zeros(6, 4);
    std::vector<double> b(6, 0.);
    std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(1),
                                         SupportedConeT::NonnegativeConeT(2),
                                         SupportedConeT::NonnegativeConeT(3)};
    return {P, q, A, b, cones};
}

// expect solver construction to throw SolverError
template <typename F> static bool construction_throws(F &&f) {
    try {
        f();
    } catch (const SolverError &) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

int main() {
    {
        // compatible dimensions: should work
        auto [P, q, A, b, cones] = api_dim_check_data();
        DefaultSettings settings;
        DefaultSolver solver(P, q, A, b, cones, settings);
        CHECK(true);
    }
    {
        auto [P0, q, A, b, cones] = api_dim_check_data();
        CscMatrix P = CscMatrix::zeros(3, 3);
        DefaultSettings settings;
        CHECK(construction_throws([&] { DefaultSolver s(P, q, A, b, cones, settings); }));
    }
    {
        auto [P, q, A0, b, cones] = api_dim_check_data();
        CscMatrix A = CscMatrix::zeros(5, 4);
        DefaultSettings settings;
        CHECK(construction_throws([&] { DefaultSolver s(P, q, A, b, cones, settings); }));
    }
    {
        auto [P, q, A0, b, cones] = api_dim_check_data();
        CscMatrix A = CscMatrix::zeros(6, 3);
        DefaultSettings settings;
        CHECK(construction_throws([&] { DefaultSolver s(P, q, A, b, cones, settings); }));
    }
    {
        auto [P0, q, A, b, cones] = api_dim_check_data();
        CscMatrix P = CscMatrix::zeros(4, 3);
        DefaultSettings settings;
        CHECK(construction_throws([&] { DefaultSolver s(P, q, A, b, cones, settings); }));
    }
    {
        auto [P, q, A, b, cones0] = api_dim_check_data();
        std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(1),
                                             SupportedConeT::NonnegativeConeT(2),
                                             SupportedConeT::NonnegativeConeT(4)};
        DefaultSettings settings;
        CHECK(construction_throws([&] { DefaultSolver s(P, q, A, b, cones, settings); }));
    }

    return testutil::report("test_api_dimension_checks");
}
