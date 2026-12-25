// C++ port of Clarabel.rs src/solver/implementations/default/solver.rs
// and the IPM main loop from src/solver/core/solver.rs
#include "clarabel/solver/implementations/default/solver.hpp"
#include "clarabel/solver/warm_start.hpp"

namespace clarabel {

constexpr const char *CLARABEL_VERSION = "0.11.1";

static void check_dimensions(const CscMatrix &P, std::span<const FloatT> q, const CscMatrix &A,
                             std::span<const FloatT> b,
                             const std::vector<SupportedConeT> &cone_types) {
    size_t m = b.size();
    size_t n = q.size();
    size_t p = 0;
    for (const auto &cone : cone_types) {
        p += cone.nvars();
    }

    if (m != A.nrows()) {
        throw SolverError("Bad input data: A and b incompatible dimensions");
    }
    if (p != m) {
        throw SolverError(
            "Bad input data: Constraint dimensions inconsistent with size of cones");
    }
    if (n != A.ncols()) {
        throw SolverError("Bad input data: A and q incompatible dimensions");
    }
    if (n != P.ncols()) {
        throw SolverError("Bad input data: P and q incompatible dimensions");
    }
    if (!P.is_square()) {
        throw SolverError("Bad input data: P not square");
    }
}

static void print_banner(std::ostream &out, bool is_verbose) {
    if (!is_verbose) {
        return;
    }
    out << "-------------------------------------------------------------\n";
    out << "           Clarabel.cpp v" << CLARABEL_VERSION
        << "  -  Clever Acronym                \n";
#ifndef NDEBUG
    out << "                  *** debug build ***                        \n";
#else
    out << "\n";
#endif
    out << "                   (c) Paul Goulart                          \n";
    out << "                University of Oxford, 2022                   \n";
    out << "-------------------------------------------------------------\n";
}

// validate dimensions and settings before any data structures are
// built (Rust performs these checks first in DefaultSolver::new)
static const CscMatrix &precheck(const CscMatrix &P, std::span<const FloatT> q,
                                 const CscMatrix &A, std::span<const FloatT> b,
                                 const std::vector<SupportedConeT> &cones,
                                 const DefaultSettings &settings) {
    check_dimensions(P, q, A, b, cones);
    settings.validate();
    return P;
}

// equilibrate problem data immediately on setup (before the KKT
// system is initialized), returning data for the member init chain.
static const DefaultProblemData &equilibrated(DefaultProblemData &data, const CompositeCone &cones,
                                              const DefaultSettings &settings) {
    data.equilibrate(cones, settings);
    return data;
}

DefaultSolver::DefaultSolver(const CscMatrix &P, std::span<const FloatT> q, const CscMatrix &A,
                             std::span<const FloatT> b,
                             const std::vector<SupportedConeT> &cones_,
                             const DefaultSettings &settings)
    : data(precheck(P, q, A, b, cones_, settings), q, A, b, cones_, settings),
      cones(data.cones),
      kktsystem(equilibrated(data, cones, settings), cones, settings),
      settings_(settings) {

    if (cones.numel() != data.m) {
        throw SolverError("cone dimensions inconsistent with problem data");
    }

    // user facing results go here (original, unreduced dimensions)
    solution = DefaultSolution(A.n, A.m);

    variables = DefaultVariables(data.n, data.m);
    residuals = DefaultResiduals(data.n, data.m);

    info.linsolver = kktsystem.linear_solver_info();

    // work variables for assembling step direction LHS/RHS
    step_rhs = DefaultVariables(data.n, data.m);
    step_lhs = DefaultVariables(data.n, data.m);
    prev_vars = DefaultVariables(data.n, data.m);
}

void DefaultSolver::update_settings(const DefaultSettings &settings) {
    settings.validate_as_update(settings_);
    settings_ = settings;
}

void DefaultSolver::solve() {
    // various initializations
    uint32_t iter = 0;
    // if an exception escapes solve() (e.g. a throwing user callback),
    // make sure the timer stack can't poison subsequent solve() calls
    Timers::StackGuard timer_guard(timers);
    (void)timer_guard;
    FloatT sigma = 1.0;
    FloatT alpha = 0.0;
    FloatT mu = 0.0;

    // solver release info, solver config,
    // problem dimensions, cone types etc
    timers.suspend();
    print_banner(info.print_target(), settings_.verbose);
    info.print_configuration(settings_, data, cones);
    info.print_status_header(settings_);
    timers.resume();

    info.reset(timers);

    timers.start_as_current("solve");

    // initialize variables to some reasonable starting point
    timers.start_as_current("default start");
    default_start();
    timers.stop_current();

    timers.start_as_current("IP iteration");

    // ----------
    // main loop
    // ----------

    ScalingStrategy scaling = cones.allows_primal_dual_scaling() ? ScalingStrategy::PrimalDual
                                                                 : ScalingStrategy::Dual;

    for (;;) {
        // update the residuals
        residuals.update(variables, data);

        // calculate duality gap (scaled)
        mu = variables.calc_mu(residuals, cones);

        // record scalar values from most recent iteration.
        // This captures μ at iteration zero.
        info.save_scalars(mu, alpha, sigma, iter);

        // convergence check and printing
        info.update(data, variables, residuals, timers);

        timers.suspend();
        info.print_status(settings_);
        timers.resume();

        // termination checks

        // user defined termination checks
        if (termination_callback && termination_callback(info)) {
            info.set_status(SolverStatus::CallbackTerminated);
            break;
        }
        // internal termination checks
        bool is_done = info.check_termination(residuals, settings_, iter);

        // check for termination due to slow progress and update strategy
        if (is_done) {
            auto checkpoint = strategy_checkpoint_insufficient_progress(scaling);
            if (checkpoint == StrategyCheckpoint::UpdateDual) {
                scaling = ScalingStrategy::Dual;
                continue;
            }
            break; // NoUpdate or Fail
        }

        // update the scalings
        timers.start_as_current("scale cones");
        bool is_scaling_success = variables.scale_cones(cones, mu, scaling);
        timers.stop_current();
        // check whether variables are interior points
        if (strategy_checkpoint_is_scaling_success(is_scaling_success, scaling) ==
            StrategyCheckpoint::Fail) {
            break;
        }

        // increment counter here because we only count
        // iterations that produce a KKT update
        iter += 1;

        // Update the KKT system and the constant parts of its solution.
        timers.start_as_current("kkt update");
        bool is_kkt_solve_success = kktsystem.update(data, cones, settings_);
        timers.stop_current();

        // calculate the affine step
        step_rhs.affine_step_rhs(residuals, variables, cones);

        timers.start_as_current("kkt solve");
        is_kkt_solve_success =
            is_kkt_solve_success &&
            kktsystem.solve(step_lhs, step_rhs, data, variables, cones, StepDirection::Affine,
                            settings_);
        timers.stop_current();

        // combined step only on affine step success
        if (is_kkt_solve_success) {
            // calculate step length and centering parameter
            alpha = get_step_length(StepDirection::Affine, scaling);
            sigma = centering_parameter(alpha);

            // make a reduced Mehrotra correction in the first iteration
            // to accommodate badly centred starting points
            FloatT m = iter > 1 ? 1.0 : alpha;

            // calculate the combined step and length
            step_rhs.combined_step_rhs(residuals, variables, cones, step_lhs, sigma, mu, m);

            timers.start_as_current("kkt solve");
            is_kkt_solve_success =
                kktsystem.solve(step_lhs, step_rhs, data, variables, cones,
                                StepDirection::Combined, settings_);
            timers.stop_current();
        }

        // check for numerical failure and update strategy
        {
            auto checkpoint = strategy_checkpoint_numerical_error(is_kkt_solve_success, scaling);
            if (checkpoint == StrategyCheckpoint::UpdateDual) {
                alpha = 0.0;
                scaling = ScalingStrategy::Dual;
                continue;
            }
            if (checkpoint == StrategyCheckpoint::Fail) {
                alpha = 0.0;
                break;
            }
        }

        // compute final step length and update the current iterate
        alpha = get_step_length(StepDirection::Combined, scaling);

        // check for undersized step and update strategy
        {
            auto checkpoint = strategy_checkpoint_small_step(alpha, scaling);
            if (checkpoint == StrategyCheckpoint::UpdateDual) {
                alpha = 0.0;
                scaling = ScalingStrategy::Dual;
                continue;
            }
            if (checkpoint == StrategyCheckpoint::Fail) {
                alpha = 0.0;
                break;
            }
        }

        // Copy previous iterate in case the next one is a dud
        info.save_prev_iterate(variables, prev_vars);

        variables.add_step(step_lhs, alpha);

    } // end loop

    timers.stop_current(); // end "IP iteration" timer
    timers.stop_current(); // end "solve" timer

    // Check if we actually took a final step.  If not, we need
    // to recapture the scalars and print one last line
    if (alpha == 0.0) {
        info.save_scalars(mu, alpha, sigma, iter);
        timers.suspend();
        info.print_status(settings_);
        timers.resume();
    }

    timers.start_as_current("post-process");
    // check for "almost" convergence case and then extract solution
    info.post_process(residuals, settings_);
    solution.post_process(data, variables, info, settings_);
    timers.stop_current();

    // halt timers
    info.finalize(timers);
    solution.finalize(info);

    info.print_footer(settings_);
}

//---------------- internals ----------------

void DefaultSolver::default_start() {
    if (warm_started_) {
        // warm start: variables were set by warm_start(); nothing to do
        return;
    }
    if (cones.is_symmetric()) {
        // set all scalings to identity (or zero for the zero cone)
        cones.set_identity_scaling();
        // refactor
        kktsystem.update(data, cones, settings_);
        // solve for primal/dual initial points via KKT
        kktsystem.solve_initial_point(variables, data, settings_);
        // fix up (z,s) so that they are in the cone
        variables.symmetric_initialization(cones);
    } else {
        // assigns unit (z,s) and zeros the primal variables
        variables.unit_initialization(cones);
    }
}

FloatT DefaultSolver::centering_parameter(FloatT alpha) const {
    FloatT t = 1.0 - alpha;
    return t * t * t;
}

FloatT DefaultSolver::get_step_length(StepDirection step_direction, ScalingStrategy scaling) {
    // step length to stay within the cones
    FloatT alpha = variables.calc_step_length(step_lhs, cones, settings_, step_direction);

    // additional barrier function limits for asymmetric cones
    if (!cones.is_symmetric() && step_direction == StepDirection::Combined &&
        scaling == ScalingStrategy::Dual) {
        FloatT alpha_init = alpha;
        alpha = backtrack_step_to_barrier(alpha_init);
    }
    return alpha;
}

FloatT DefaultSolver::backtrack_step_to_barrier(FloatT alpha_init) {
    FloatT step = settings_.linesearch_backtrack_step;
    FloatT alpha = alpha_init;

    for (int i = 0; i < 50; ++i) {
        FloatT barrier = variables.barrier(step_lhs, alpha, cones);
        if (barrier < 1.0) {
            return alpha;
        }
        alpha = step * alpha;
    }
    return alpha;
}

DefaultSolver::StrategyCheckpoint
DefaultSolver::strategy_checkpoint_insufficient_progress(ScalingStrategy scaling) {
    if (info.get_status() != SolverStatus::InsufficientProgress) {
        // there is no problem, so nothing to do
        return StrategyCheckpoint::NoUpdate;
    }

    // recover old iterate since "insufficient progress" often
    // involves actual degradation of results
    info.reset_to_prev_iterate(variables, prev_vars);

    // if problem is asymmetric, we can try to continue with the
    // dual-only strategy
    if (!cones.is_symmetric() && scaling == ScalingStrategy::PrimalDual) {
        info.set_status(SolverStatus::Unsolved);
        return StrategyCheckpoint::UpdateDual;
    }
    return StrategyCheckpoint::Fail;
}

DefaultSolver::StrategyCheckpoint
DefaultSolver::strategy_checkpoint_numerical_error(bool is_kkt_solve_success,
                                                   ScalingStrategy scaling) {
    // no update if kkt updates successfully
    if (is_kkt_solve_success) {
        return StrategyCheckpoint::NoUpdate;
    }
    // if problem is asymmetric, we can try to continue with the
    // dual-only strategy
    if (!cones.is_symmetric() && scaling == ScalingStrategy::PrimalDual) {
        return StrategyCheckpoint::UpdateDual;
    }
    // out of tricks.  Bail out with an error
    info.set_status(SolverStatus::NumericalError);
    return StrategyCheckpoint::Fail;
}

DefaultSolver::StrategyCheckpoint
DefaultSolver::strategy_checkpoint_small_step(FloatT alpha, ScalingStrategy scaling) {
    if (!cones.is_symmetric() && scaling == ScalingStrategy::PrimalDual &&
        alpha < settings_.min_switch_step_length) {
        return StrategyCheckpoint::UpdateDual;
    }
    if (alpha <= std::max(0.0, settings_.min_terminate_step_length)) {
        info.set_status(SolverStatus::InsufficientProgress);
        return StrategyCheckpoint::Fail;
    }
    return StrategyCheckpoint::NoUpdate;
}

DefaultSolver::StrategyCheckpoint
DefaultSolver::strategy_checkpoint_is_scaling_success(bool is_scaling_success,
                                                      ScalingStrategy) {
    if (is_scaling_success) {
        return StrategyCheckpoint::NoUpdate;
    }
    info.set_status(SolverStatus::NumericalError);
    return StrategyCheckpoint::Fail;
}

void DefaultSolver::warm_start(std::span<const FloatT> x, std::span<const FloatT> s,
                                std::span<const FloatT> z, std::optional<FloatT> mu0,
                                FloatT lambda) {
    if (data.is_presolved() || data.is_chordal_decomposed()) {
        throw SolverError(
            "warm starting is not supported when presolve or chordal decomposition "
            "has modified the problem structure");
    }
    if (x.size() != data.n || s.size() != data.m || z.size() != data.m) {
        throw SolverError("warm start point has incompatible dimensions");
    }
    if (lambda <= 0.0) {
        throw SolverError("warm start scaling ratio lambda must be positive");
    }

    // bring the previous solution into the internal equilibrated space
    // (inverse of DefaultVariables::unscale)
    const auto &eq = data.equilibration;
    std::vector<FloatT> xs(x.size()), ss(s.size()), zs(z.size());
    for (size_t i = 0; i < x.size(); ++i) {
        xs[i] = x[i] / eq.d[i];
    }
    for (size_t i = 0; i < s.size(); ++i) {
        ss[i] = s[i] * eq.e[i];
        zs[i] = z[i] * eq.c / eq.e[i];
    }

    // default smoothing parameter: residual infinity norm of the
    // previous solution w.r.t. the current data (paper, Theorem 4.1)
    FloatT mu = 0.0;
    if (mu0.has_value()) {
        mu = *mu0;
    } else {
        DefaultVariables tmpvars(data.n, data.m);
        vecmath::copy_from(tmpvars.x, std::span<const FloatT>(xs));
        vecmath::copy_from(tmpvars.s, std::span<const FloatT>(ss));
        vecmath::copy_from(tmpvars.z, std::span<const FloatT>(zs));
        tmpvars.tau = 1.0;
        tmpvars.kappa = 0.0;
        DefaultResiduals res(data.n, data.m);
        res.update(tmpvars, data);
        mu = std::max(vecmath::norm_inf(res.rx), vecmath::norm_inf(res.rz));
        // guard against an exactly zero residual (already optimal)
        mu = std::max(mu, 1e-12);
    }

    // apply the smoothing operator conewise
    std::vector<FloatT> s0(data.m), z0(data.m);
    warmstart::apply(cones, ss, zs, mu, lambda, s0, z0);

    // install the warm start point
    variables.x = std::move(xs);
    variables.s = std::move(s0);
    variables.z = std::move(z0);
    variables.tau = 1.0;
    variables.kappa = mu / lambda;
    warm_started_ = true;
}

} // namespace clarabel
