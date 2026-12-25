// C++ port of Clarabel.rs src/solver/implementations/default/settings.rs
#pragma once

#include "clarabel/algebra/vecmath.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace clarabel {

// Error type for invalid settings
struct SettingsError : public std::runtime_error {
    enum class Kind { BadFieldValue, ImmutableSetting, LinearSolverProblem };
    Kind kind;
    std::string field;
    SettingsError(Kind k, std::string field_)
        : std::runtime_error("invalid setting: " + field_), kind(k), field(std::move(field_)) {}
};

// Standard-form solver settings (CoreSettings alias target)
struct DefaultSettings {
    // maximum number of iterations
    uint32_t max_iter = 200;
    // maximum run time (seconds)
    double time_limit = std::numeric_limits<double>::infinity();
    // verbose printing
    bool verbose = true;
    // maximum interior point step length
    FloatT max_step_fraction = 0.99;

    // absolute duality gap tolerance
    FloatT tol_gap_abs = 1e-8;
    // relative duality gap tolerance
    FloatT tol_gap_rel = 1e-8;
    // feasibility check tolerance (primal and dual)
    FloatT tol_feas = 1e-8;
    // absolute infeasibility tolerance (primal and dual)
    FloatT tol_infeas_abs = 1e-8;
    // relative infeasibility tolerance (primal and dual)
    FloatT tol_infeas_rel = 1e-8;
    // κ/τ tolerance
    FloatT tol_ktratio = 1e-6;

    // reduced absolute duality gap tolerance
    FloatT reduced_tol_gap_abs = 5e-5;
    // reduced relative duality gap tolerance
    FloatT reduced_tol_gap_rel = 5e-5;
    // reduced feasibility check tolerance (primal and dual)
    FloatT reduced_tol_feas = 1e-4;
    // reduced absolute infeasibility tolerance (primal and dual)
    FloatT reduced_tol_infeas_abs = 5e-12;
    // reduced relative infeasibility tolerance (primal and dual)
    FloatT reduced_tol_infeas_rel = 5e-5;
    // reduced κ/τ tolerance
    FloatT reduced_tol_ktratio = 1e-4;

    // enable data equilibration pre-scaling
    bool equilibrate_enable = true;
    // maximum equilibration scaling iterations
    uint32_t equilibrate_max_iter = 10;
    // minimum equilibration scaling allowed
    FloatT equilibrate_min_scaling = 1e-4;
    // maximum equilibration scaling allowed
    FloatT equilibrate_max_scaling = 1e+4;

    // line search backtracking
    FloatT linesearch_backtrack_step = 0.8;
    // minimum step size allowed for asymmetric cones with PrimalDual scaling
    FloatT min_switch_step_length = 1e-1;
    // minimum step size allowed for symmetric cones & asymmetric cones with Dual scaling
    FloatT min_terminate_step_length = 1e-4;

    // maximum solver threads for multithreaded KKT solvers (0 = auto)
    uint32_t max_threads = 0;

    // use a direct linear solver method (required true)
    bool direct_kkt_solver = true;
    // direct linear solver method (e.g. "qdldl", "auto")
    std::string direct_solve_method = "auto";

    // enable KKT static regularization
    bool static_regularization_enable = true;
    // KKT static regularization parameter
    FloatT static_regularization_constant = 1e-8;
    // additional regularization parameter w.r.t. the maximum abs diagonal term
    FloatT static_regularization_proportional =
        std::numeric_limits<FloatT>::epsilon() * std::numeric_limits<FloatT>::epsilon();

    // enable KKT dynamic regularization
    bool dynamic_regularization_enable = true;
    // KKT dynamic regularization threshold
    FloatT dynamic_regularization_eps = 1e-13;
    // KKT dynamic regularization shift
    FloatT dynamic_regularization_delta = 2e-7;

    // KKT direct solve with iterative refinement
    bool iterative_refinement_enable = true;
    // iterative refinement relative tolerance
    FloatT iterative_refinement_reltol = 1e-13;
    // iterative refinement absolute tolerance
    FloatT iterative_refinement_abstol = 1e-12;
    // iterative refinement maximum iterations
    uint32_t iterative_refinement_max_iter = 10;
    // iterative refinement stalling tolerance
    FloatT iterative_refinement_stop_ratio = 5.0;

    // enable presolve constraint reduction
    bool presolve_enable = true;

    // explicitly drop structural zeros from sparse data inputs
    // (disables parametric updating functionality)
    bool input_sparse_dropzeros = false;

    // enable chordal decomposition
    bool chordal_decomposition_enable = true;
    // chordal decomposition merge method ("none", "parent_child" or "clique_graph")
    std::string chordal_decomposition_merge_method = "clique_graph";
    // assemble decomposed system in "compact" form
    bool chordal_decomposition_compact = true;
    // complete PSD dual variables after decomposition
    bool chordal_decomposition_complete_dual = true;

    // checks that fields specified by strings contain valid options
    void validate() const;

    // check that this is a valid update to some previous settings object
    void validate_as_update(const DefaultSettings &prev) const;
};

} // namespace clarabel
