// C++ port of Clarabel.rs src/solver/implementations/default/info.rs
#pragma once

#include "clarabel/algebra/vecmath.hpp"
#include "clarabel/io/print_target.hpp"
#include "clarabel/solver/core/kktsolvers/linearsolverinfo.hpp"
#include "clarabel/solver/statuscodes.hpp"

#include <cstdint>
#include <memory>
#include <sstream>

namespace clarabel {

struct DefaultProblemData;
struct DefaultVariables;
struct DefaultResiduals;
struct DefaultSettings;
class Timers;
class CompositeCone;

// Internal information for monitoring solver progress and
// checking for termination.
struct DefaultInfo {
    // interior point path parameter μ
    FloatT mu = 0.0;
    // interior point path parameter reduction ratio σ
    FloatT sigma = 0.0;
    // step length for the current iteration
    FloatT step_length = 0.0;
    // number of iterations
    uint32_t iterations = 0;
    // primal objective value
    FloatT cost_primal = 0.0;
    // dual objective value
    FloatT cost_dual = 0.0;
    // primal residual
    FloatT res_primal = 0.0;
    // dual residual
    FloatT res_dual = 0.0;
    // primal infeasibility residual
    FloatT res_primal_inf = 0.0;
    // dual infeasibility residual
    FloatT res_dual_inf = 0.0;
    // absolute duality gap
    FloatT gap_abs = 0.0;
    // relative duality gap
    FloatT gap_rel = 0.0;
    // κ/τ ratio
    FloatT ktratio = 0.0;

    // previous iterate
    FloatT prev_cost_primal = 0.0;
    FloatT prev_cost_dual = 0.0;
    FloatT prev_res_primal = 0.0;
    FloatT prev_res_dual = 0.0;
    FloatT prev_gap_abs = 0.0;
    FloatT prev_gap_rel = 0.0;

    // solve time
    double solve_time = 0.0;
    // solver status
    SolverStatus status = SolverStatus::Unsolved;

    // linear solver information
    LinearSolverInfo linsolver;

    // target stream for printing
    PrintTarget stream;

    // reset internal data, particularly solve timers
    void reset(Timers &timers);

    // final convergence checks, e.g. for "almost" convergence cases
    void post_process(const DefaultResiduals &residuals, const DefaultSettings &settings);

    // compute final values before solver termination
    void finalize(Timers &timers);

    // update solver progress information
    void update(DefaultProblemData &data, const DefaultVariables &variables,
                const DefaultResiduals &residuals, const Timers &timers);

    // return true if termination conditions have been reached
    bool check_termination(const DefaultResiduals &residuals, const DefaultSettings &settings,
                           uint32_t iter);

    void save_prev_iterate(const DefaultVariables &variables, DefaultVariables &prev_variables);
    void reset_to_prev_iterate(DefaultVariables &variables,
                               const DefaultVariables &prev_variables);

    void save_scalars(FloatT mu, FloatT alpha, FloatT sigma, uint32_t iter) {
        this->mu = mu;
        this->step_length = alpha;
        this->sigma = sigma;
        this->iterations = iter;
    }

    SolverStatus get_status() const { return status; }
    void set_status(SolverStatus s) { status = s; }

    //--- InfoPrint ---
    std::ostream &print_target() { return stream.out(); }
    void print_configuration(const DefaultSettings &settings, const DefaultProblemData &data,
                             const CompositeCone &cones);
    void print_status_header(const DefaultSettings &settings);
    void print_status(const DefaultSettings &settings);
    void print_footer(const DefaultSettings &settings);

    //--- print target configuration ---
    void print_to_stdout() { stream = PrintTarget::stdout(); }
    void print_to_sink() { stream = PrintTarget::sink(); }
    void print_to_buffer(std::shared_ptr<std::ostringstream> buf) {
        stream = PrintTarget::to_buffer(std::move(buf));
    }
    void print_to_stream(std::ostream &s) { stream = PrintTarget::to_stream(s); }

private:
    void print_settings(const DefaultSettings &settings);
    void check_convergence_full(const DefaultResiduals &residuals,
                                const DefaultSettings &settings);
    void check_convergence_almost(const DefaultResiduals &residuals,
                                  const DefaultSettings &settings);
    void check_convergence(const DefaultResiduals &residuals, FloatT tol_gap_abs,
                           FloatT tol_gap_rel, FloatT tol_feas, FloatT tol_infeas_abs,
                           FloatT tol_infeas_rel, FloatT tol_ktratio, SolverStatus solved_status,
                           SolverStatus pinf_status, SolverStatus dinf_status);
    bool is_solved(FloatT tol_gap_abs, FloatT tol_gap_rel, FloatT tol_feas) const;
    bool is_primal_infeasible(const DefaultResiduals &residuals, FloatT tol_infeas_abs,
                              FloatT tol_infeas_rel) const;
    bool is_dual_infeasible(const DefaultResiduals &residuals, FloatT tol_infeas_abs,
                            FloatT tol_infeas_rel) const;
};

} // namespace clarabel
