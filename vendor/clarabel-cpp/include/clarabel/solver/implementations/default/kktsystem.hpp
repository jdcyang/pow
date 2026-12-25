// C++ port of Clarabel.rs src/solver/implementations/default/kktsystem.rs
//
// DefaultKKTSystem: owns the KKT matrix, the direct LDL KKT solver,
// the data maps and the work vectors for the default solver.
#pragma once

#include "clarabel/algebra/csc_matrix.hpp"
#include "clarabel/solver/core/kktsolvers/linearsolverinfo.hpp"
#include "clarabel/solver/implementations/default/variables.hpp"

#include <memory>
#include <vector>

namespace clarabel {

class CompositeCone;
struct DefaultProblemData;
struct DefaultSettings;
class DirectLDLKKTSolver;

/// Standard-form solver type implementing the KKTSystem trait
struct DefaultKKTSystem {
    // we only have direct / LDL based KKT solvers in this port
    std::unique_ptr<DirectLDLKKTSolver> kktsolver;

    // solution vector for constant part of KKT solves
    std::vector<FloatT> x1;
    std::vector<FloatT> z1;

    // solution vector for general KKT solves
    std::vector<FloatT> x2;
    std::vector<FloatT> z2;

    // work vectors for assembling/dissambling vectors
    std::vector<FloatT> workx;
    std::vector<FloatT> workz;
    std::vector<FloatT> work_conic;

    /// Create a new KKT system solver
    DefaultKKTSystem(const DefaultProblemData &data, const CompositeCone &cones,
                     const DefaultSettings &settings);
    ~DefaultKKTSystem();

    // movable (so that DefaultSolver is movable, like Rust's Solver);
    // defined out-of-line where DirectLDLKKTSolver is complete
    DefaultKKTSystem(DefaultKKTSystem &&) noexcept;
    DefaultKKTSystem &operator=(DefaultKKTSystem &&) noexcept;
    DefaultKKTSystem(const DefaultKKTSystem &) = delete;
    DefaultKKTSystem &operator=(const DefaultKKTSystem &) = delete;

    // update the linear solver with new cones, then solve for the
    // constant part of the RHS; returns true on success
    bool update(const DefaultProblemData &data, const CompositeCone &cones,
                const DefaultSettings &settings);

    // solve the KKT system for a Newton/centering step direction
    bool solve(DefaultVariables &lhs, const DefaultVariables &rhs, const DefaultProblemData &data,
               const DefaultVariables &variables, CompositeCone &cones,
               StepDirection step_direction, const DefaultSettings &settings);

    // compute an initial interior point via KKT solves
    bool solve_initial_point(DefaultVariables &variables, const DefaultProblemData &data,
                             const DefaultSettings &settings);

    // parametric update of the P / A block values
    void update_P(const CscMatrix &P);
    void update_A(const CscMatrix &A);

    LinearSolverInfo linear_solver_info() const;

private:
    bool solve_constant_rhs(const DefaultProblemData &data, const DefaultSettings &settings);
};

} // namespace clarabel
