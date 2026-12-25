// C++ port of Clarabel.rs src/solver/implementations/default/info.rs
#include "clarabel/solver/implementations/default/info.hpp"
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/residuals.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"
#include "clarabel/solver/implementations/default/variables.hpp"
#include "clarabel/timers/timers.hpp"

namespace clarabel {

void DefaultInfo::reset(Timers &timers) {
    status = SolverStatus::Unsolved;
    iterations = 0;
    solve_time = 0.0;

    timers.reset_timer("solve");
}

void DefaultInfo::post_process(const DefaultResiduals &residuals,
                               const DefaultSettings &settings) {
    // if there was an error or we ran out of time
    // or iterations, check for partial convergence
    if (is_errored(status) || status == SolverStatus::MaxIterations ||
        status == SolverStatus::MaxTime) {
        check_convergence_almost(residuals, settings);
    }
}

void DefaultInfo::finalize(Timers &timers) { solve_time = timers.total_time(); }

void DefaultInfo::update(DefaultProblemData &data, const DefaultVariables &variables,
                         const DefaultResiduals &residuals, const Timers &timers) {
    // optimality termination check should be computed w.r.t
    // the pre-homogenization x and z variables
    FloatT tauinv = 1.0 / variables.tau;

    // unscaled linear term norms
    FloatT normb = data.get_normb();
    FloatT normq = data.get_normq();

    // shortcuts for the equilibration matrices
    const auto &d = data.equilibration.d;
    const auto &e = data.equilibration.e;
    const auto &dinv = data.equilibration.dinv;
    const auto &einv = data.equilibration.einv;
    FloatT cinv = 1.0 / data.equilibration.c;

    // primal and dual costs.  dot products are invariant w.r.t
    // equilibration, but we still need to back out the overall
    // objective scaling term c
    FloatT xPx_tauinvsq_over2 = residuals.dot_xPx * tauinv * tauinv / 2.0;
    cost_primal = (residuals.dot_qx * tauinv + xPx_tauinvsq_over2) * cinv;
    cost_dual = (-residuals.dot_bz * tauinv - xPx_tauinvsq_over2) * cinv;

    // variables norms, undoing the equilibration.  Do not unscale
    // by τ yet because the infeasibility residuals are ratios of
    // terms that have no affine parts anyway
    FloatT normx = vecmath::norm_scaled(variables.x, d);
    FloatT normz = vecmath::norm_scaled(variables.z, e) * cinv;
    FloatT norms = vecmath::norm_scaled(variables.s, einv);

    // primal and dual infeasibility residuals
    res_primal_inf =
        (vecmath::norm_scaled(residuals.rx_inf, dinv) * cinv) / std::max(1.0, normz);
    res_dual_inf = std::max(vecmath::norm_scaled(residuals.Px, dinv) / std::max(1.0, normx),
                            vecmath::norm_scaled(residuals.rz_inf, einv) /
                                std::max(1.0, normx + norms));

    // now back out the τ scaling so we can normalize the
    // unscaled primal / dual errors
    normx *= tauinv;
    normz *= tauinv;
    norms *= tauinv;

    // primal and dual relative residuals
    res_primal =
        vecmath::norm_scaled(residuals.rz, einv) * tauinv / std::max(1.0, normb + normx + norms);
    res_dual = vecmath::norm_scaled(residuals.rx, dinv) * tauinv * cinv /
               std::max(1.0, normq + normx + normz);

    // absolute and relative gaps
    gap_abs = std::fabs(cost_primal - cost_dual);
    gap_rel = gap_abs / std::max(1.0, std::min(std::fabs(cost_primal), std::fabs(cost_dual)));

    // κ/τ ratio (scaled)
    ktratio = variables.kappa * tauinv;

    // solve time so far (includes setup)
    solve_time = timers.total_time();
}

bool DefaultInfo::check_termination(const DefaultResiduals &residuals,
                                    const DefaultSettings &settings, uint32_t iter) {
    // optimality or infeasibility
    check_convergence_full(residuals, settings);

    // poor progress
    if (status == SolverStatus::Unsolved && iter > 1 &&
        (res_dual > prev_res_dual || res_primal > prev_res_primal)) {
        // poor progress at high tolerance
        if (ktratio < std::numeric_limits<FloatT>::epsilon() * 100.0 &&
            (prev_gap_abs < settings.tol_gap_abs || prev_gap_rel < settings.tol_gap_rel)) {
            status = SolverStatus::InsufficientProgress;
        }

        // going backwards.  Stop immediately if residuals
        // diverge out of feasibility tolerance
        if (ktratio < 1.0) {
            if ((res_dual > settings.tol_feas * 100.0 && res_dual > prev_res_dual * 100.0) ||
                (res_primal > settings.tol_feas * 100.0 &&
                 res_primal > prev_res_primal * 100.0)) {
                status = SolverStatus::InsufficientProgress;
            }
        }
    }

    // time or iteration limits
    if (status == SolverStatus::Unsolved) {
        if (settings.max_iter == iterations) {
            status = SolverStatus::MaxIterations;
        } else if (solve_time > settings.time_limit) {
            status = SolverStatus::MaxTime;
        }
    }

    // return true if we settled on a final status
    return status != SolverStatus::Unsolved;
}

void DefaultInfo::save_prev_iterate(const DefaultVariables &variables,
                                    DefaultVariables &prev_variables) {
    prev_cost_primal = cost_primal;
    prev_cost_dual = cost_dual;
    prev_res_primal = res_primal;
    prev_res_dual = res_dual;
    prev_gap_abs = gap_abs;
    prev_gap_rel = gap_rel;

    prev_variables.copy_from(variables);
}

void DefaultInfo::reset_to_prev_iterate(DefaultVariables &variables,
                                        const DefaultVariables &prev_variables) {
    cost_primal = prev_cost_primal;
    cost_dual = prev_cost_dual;
    res_primal = prev_res_primal;
    res_dual = prev_res_dual;
    gap_abs = prev_gap_abs;
    gap_rel = prev_gap_rel;

    variables.copy_from(prev_variables);
}

void DefaultInfo::check_convergence_full(const DefaultResiduals &residuals,
                                         const DefaultSettings &settings) {
    check_convergence(residuals, settings.tol_gap_abs, settings.tol_gap_rel, settings.tol_feas,
                      settings.tol_infeas_abs, settings.tol_infeas_rel, settings.tol_ktratio,
                      SolverStatus::Solved, SolverStatus::PrimalInfeasible,
                      SolverStatus::DualInfeasible);
}

void DefaultInfo::check_convergence_almost(const DefaultResiduals &residuals,
                                           const DefaultSettings &settings) {
    check_convergence(residuals, settings.reduced_tol_gap_abs, settings.reduced_tol_gap_rel,
                      settings.reduced_tol_feas, settings.reduced_tol_infeas_abs,
                      settings.reduced_tol_infeas_rel, settings.reduced_tol_ktratio,
                      SolverStatus::AlmostSolved, SolverStatus::AlmostPrimalInfeasible,
                      SolverStatus::AlmostDualInfeasible);
}

void DefaultInfo::check_convergence(const DefaultResiduals &residuals, FloatT tol_gap_abs,
                                    FloatT tol_gap_rel, FloatT tol_feas, FloatT tol_infeas_abs,
                                    FloatT tol_infeas_rel, FloatT tol_ktratio,
                                    SolverStatus solved_status, SolverStatus pinf_status,
                                    SolverStatus dinf_status) {
    if (ktratio <= 1.0 && is_solved(tol_gap_abs, tol_gap_rel, tol_feas)) {
        status = solved_status;
    } else if (ktratio > 1000.0 / tol_ktratio) {
        if (is_primal_infeasible(residuals, tol_infeas_abs, tol_infeas_rel)) {
            status = pinf_status;
        } else if (is_dual_infeasible(residuals, tol_infeas_abs, tol_infeas_rel)) {
            status = dinf_status;
        }
    }
}

bool DefaultInfo::is_solved(FloatT tol_gap_abs, FloatT tol_gap_rel, FloatT tol_feas) const {
    return ((gap_abs < tol_gap_abs) || (gap_rel < tol_gap_rel)) && (res_primal < tol_feas) &&
           (res_dual < tol_feas);
}

bool DefaultInfo::is_primal_infeasible(const DefaultResiduals &residuals,
                                       FloatT tol_infeas_abs, FloatT tol_infeas_rel) const {
    return (residuals.dot_bz < -tol_infeas_abs) &&
           (res_primal_inf < -tol_infeas_rel * residuals.dot_bz);
}

bool DefaultInfo::is_dual_infeasible(const DefaultResiduals &residuals, FloatT tol_infeas_abs,
                                     FloatT tol_infeas_rel) const {
    return (residuals.dot_qx < -tol_infeas_abs) &&
           (res_dual_inf < -tol_infeas_rel * residuals.dot_qx);
}

} // namespace clarabel
