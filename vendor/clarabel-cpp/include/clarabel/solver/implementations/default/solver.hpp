// C++ port of Clarabel.rs src/solver/implementations/default/solver.rs
// and the IPM main loop from src/solver/core/solver.rs
#pragma once

#include "clarabel/solver/cones/compositecone.hpp"
#include "clarabel/solver/implementations/default/info.hpp"
#include "clarabel/solver/implementations/default/kktsystem.hpp"
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/residuals.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"
#include "clarabel/solver/implementations/default/solution.hpp"
#include "clarabel/solver/implementations/default/variables.hpp"
#include "clarabel/timers/timers.hpp"

#include <functional>
#include <memory>
#include <optional>

namespace clarabel {

// Error type returned by the DefaultSolver
struct SolverError : public std::runtime_error {
    explicit SolverError(const std::string &msg) : std::runtime_error(msg) {}
};

// Error type returned by user data update utilities
struct DataUpdateError : public std::runtime_error {
    enum class Kind {
        PresolveIsActive,
        DroppedStructuralZeros,
        ChordalDecompositionIsActive,
        BadFormat,
    };
    Kind kind;
    explicit DataUpdateError(Kind k) : std::runtime_error(message_for(k)), kind(k) {}
    explicit DataUpdateError(const SparseFormatError &e)
        : std::runtime_error(e.what()), kind(Kind::BadFormat) {}
    static const char *message_for(Kind k) {
        switch (k) {
        case Kind::PresolveIsActive:
            return "Data updates are not allowed when presolver is active";
        case Kind::DroppedStructuralZeros:
            return "Data updates are not allowed if structural zeros have been dropped";
        case Kind::ChordalDecompositionIsActive:
            return "Data updates are not allowed when chordal decomposition is active";
        case Kind::BadFormat:
            return "Data formatting error";
        }
        return "data update error";
    }
};

// Solver for problems in standard conic program form
class DefaultSolver {
public:
    DefaultProblemData data;
    CompositeCone cones;
    DefaultKKTSystem kktsystem;
    DefaultVariables variables;
    DefaultResiduals residuals;
    DefaultVariables step_lhs;
    DefaultVariables step_rhs;
    DefaultVariables prev_vars;
    DefaultInfo info;
    DefaultSolution solution;
    Timers timers;

    // user callback for termination: return true to terminate
    std::function<bool(const DefaultInfo &)> termination_callback;

private:
    DefaultSettings settings_;

public:
    // throws SolverError on bad input data or invalid settings
    DefaultSolver(const CscMatrix &P, std::span<const FloatT> q, const CscMatrix &A,
                  std::span<const FloatT> b, const std::vector<SupportedConeT> &cones,
                  const DefaultSettings &settings);

    // run the solver (IPM predictor-corrector main loop)
    void solve();

    //--- data updating (data_updating.rs) ---
    // Overwrites internal problem data with new data, avoiding new
    // memory allocations.  Throw DataUpdateError when presolving,
    // chordal decomposition or zero-dropping has modified the
    // problem structure (guarantee updates by setting presolve_enable
    // = false, chordal_decomposition_enable = false and
    // input_sparse_dropzeros = false in the settings).
    //
    // Each update accepts either:
    //  - a nonempty vector of values (overwrites all nonzero values,
    //    preserving the sparsity pattern), or
    //  - a CscMatrix (must match the original sparsity pattern), or
    //  - (indices, values) pair for selective updates, or
    //  - an empty vector, in which case no action is taken.
    void update_P(const CscMatrix &P);
    void update_P(std::span<const FloatT> nzvals);
    void update_P(const std::pair<std::vector<size_t>, std::vector<FloatT>> &index_values);
    void update_A(const CscMatrix &A);
    void update_A(std::span<const FloatT> nzvals);
    void update_A(const std::pair<std::vector<size_t>, std::vector<FloatT>> &index_values);
    void update_q(std::span<const FloatT> q);
    void update_q(const std::pair<std::vector<size_t>, std::vector<FloatT>> &index_values);
    void update_b(std::span<const FloatT> b);
    void update_b(const std::pair<std::vector<size_t>, std::vector<FloatT>> &index_values);
    void update_data(const CscMatrix &P, std::span<const FloatT> q, const CscMatrix &A,
                     std::span<const FloatT> b);

    // true if problem structure allows data updating
    bool is_data_update_allowed() const;

    //--- JSON read/write (json.rs) ---
    // Write the internal problem data (P, q, A, b, cones, settings)
    // to a JSON file, unscaled back to user data.
    void save_to_file(const std::string &path) const;
    // Load problem data from a JSON file previously saved with
    // save_to_file.  If settings are provided they override the
    // settings stored in the file.  Throws SolverError on I/O or
    // JSON parse errors.
    static DefaultSolver load_from_file(const std::string &path,
                                        std::optional<DefaultSettings> settings = std::nullopt);

    const DefaultSettings &settings() const { return settings_; }

    // update settings; throws SettingsError for immutable changes
    void update_settings(const DefaultSettings &settings);

    void set_termination_callback(std::function<bool(const DefaultInfo &)> callback) {
        termination_callback = std::move(callback);
    }
    void unset_termination_callback() { termination_callback = nullptr; }

    //--- warm starting (arXiv:2512.00693) ---
    // Warm start the solver from a previous solution (x, s, z) in the
    // ORIGINAL (unscaled, user) coordinates, using the cone smoothing
    // operator of Chen, Goulart & Jones.  Call solve() afterwards.
    // Requirements: the problem structure (dimensions, sparsity, cones)
    // must be identical to the problem the previous solution came from;
    // presolve and chordal decomposition must not be active.
    // mu0: smoothing parameter (default: residual norm of the previous
    // solution w.r.t. the current data, as recommended by the paper).
    // lambda: scaling ratio (default 1, as recommended by the paper).
    // Throws SolverError when warm starting is not allowed.
    void warm_start(std::span<const FloatT> x, std::span<const FloatT> s,
                    std::span<const FloatT> z, std::optional<FloatT> mu0 = std::nullopt,
                    FloatT lambda = 1.0);

    //--- print target configuration ---
    void print_to_stdout() { info.print_to_stdout(); }
    void print_to_sink() { info.print_to_sink(); }
    void print_to_buffer(std::shared_ptr<std::ostringstream> buf) {
        info.print_to_buffer(std::move(buf));
    }
    void print_to_stream(std::ostream &s) { info.print_to_stream(s); }

private:
    bool warm_started_ = false;
    // internals (port of IPSolverInternals)
    void default_start();
    FloatT centering_parameter(FloatT alpha) const;
    FloatT get_step_length(StepDirection step_direction, ScalingStrategy scaling);
    FloatT backtrack_step_to_barrier(FloatT alpha_init);

    // throws DataUpdateError if data updates are not allowed
    void check_data_update_allowed_throw() const;

    enum class StrategyCheckpoint {
        NoUpdate,
        Fail,
        UpdatePrimalDual,
        UpdateDual,
    };

    StrategyCheckpoint strategy_checkpoint_insufficient_progress(ScalingStrategy scaling);
    StrategyCheckpoint strategy_checkpoint_numerical_error(bool is_kkt_solve_success,
                                                           ScalingStrategy scaling);
    StrategyCheckpoint strategy_checkpoint_small_step(FloatT alpha, ScalingStrategy scaling);
    StrategyCheckpoint strategy_checkpoint_is_scaling_success(bool is_scaling_success,
                                                              ScalingStrategy scaling);
};

} // namespace clarabel
