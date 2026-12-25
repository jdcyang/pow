// Port of Clarabel.rs tests/callbacks.rs (Rust-callback cases; the
// C-ABI callback variant is emulated with a state pointer)
#include "test_common.hpp"

using namespace clarabel;

static bool callback_r(const DefaultInfo &info) {
    // stop once iteration count reaches 3
    return info.iterations >= 3;
}

// emulates the C callback with user state pointer
struct CallbackState {
    int counter = -1;
};

static bool callback_with_state(const DefaultInfo &, CallbackState *state) {
    state->counter += 1;
    return state->counter >= 3;
}

static void test_callbacks() {
    CscMatrix P = CscMatrix::identity(1);
    std::vector<double> c = {0.};
    CscMatrix A = CscMatrix::identity(1);
    std::vector<double> b = {1.};
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(1)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);

    solver.set_termination_callback(callback_r);
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::CallbackTerminated);
    CHECK(solver.solution.iterations == 3);

    // turn it off and run again
    solver.unset_termination_callback();
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::Solved);

    // turn it back on with an immediate-termination callback
    solver.set_termination_callback([](const DefaultInfo &) { return true; });
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::CallbackTerminated);
    CHECK(solver.solution.iterations == 0);

    // stateful callback
    CallbackState state;
    solver.set_termination_callback(
        [&state](const DefaultInfo &info) { return callback_with_state(info, &state); });
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::CallbackTerminated);
}

static void test_throwing_callback_resolve() {
    // an exception escaping solve() must not poison the solver's
    // timers; a subsequent solve() must work normally
    CscMatrix P = CscMatrix::identity(1);
    std::vector<double> c = {0.};
    CscMatrix A = CscMatrix::identity(1);
    std::vector<double> b = {1.};
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(1)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);

    solver.set_termination_callback(
        [](const DefaultInfo &) -> bool { throw std::runtime_error("user callback boom"); });

    bool threw = false;
    try {
        solver.solve();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);

    // re-solve must work (would segfault before the timer guard fix)
    solver.unset_termination_callback();
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::Solved);
}

static void test_solver_is_movable() {
    CscMatrix P = CscMatrix::identity(1);
    std::vector<double> c = {0.};
    CscMatrix A = CscMatrix::identity(1);
    std::vector<double> b = {1.};
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(1)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::Solved);

    // move-construct and move-assign
    DefaultSolver moved(std::move(solver));
    moved.solve();
    CHECK(moved.solution.status == SolverStatus::Solved);

    DefaultSolver moved2 = std::move(moved);
    moved2.solve();
    CHECK(moved2.solution.status == SolverStatus::Solved);
}

int main() {
    test_callbacks();
    test_throwing_callback_resolve();
    test_solver_is_movable();
    return testutil::report("test_callbacks");
}
