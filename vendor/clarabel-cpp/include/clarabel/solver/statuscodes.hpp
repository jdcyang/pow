// C++ port of SolverStatus from Clarabel.rs src/solver/core/solver.rs
#pragma once

namespace clarabel {

// Status of solver at termination
enum class SolverStatus {
    // Problem is not solved (solver hasn't run)
    Unsolved = 0,
    // Solver terminated with a solution
    Solved,
    // Problem is primal infeasible (solution is a certificate)
    PrimalInfeasible,
    // Problem is dual infeasible (solution is a certificate)
    DualInfeasible,
    // Solver terminated with a solution (reduced accuracy)
    AlmostSolved,
    // Problem is primal infeasible (reduced accuracy)
    AlmostPrimalInfeasible,
    // Problem is dual infeasible (reduced accuracy)
    AlmostDualInfeasible,
    // Iteration limit reached
    MaxIterations,
    // Time limit reached
    MaxTime,
    // Solver terminated with a numerical error
    NumericalError,
    // Solver terminated due to lack of progress
    InsufficientProgress,
    // Solver terminated by user callback
    CallbackTerminated,
};

inline bool is_infeasible(SolverStatus s) {
    return s == SolverStatus::PrimalInfeasible || s == SolverStatus::DualInfeasible ||
           s == SolverStatus::AlmostPrimalInfeasible || s == SolverStatus::AlmostDualInfeasible;
}

inline bool is_errored(SolverStatus s) {
    return s == SolverStatus::NumericalError || s == SolverStatus::InsufficientProgress;
}

inline const char *to_string(SolverStatus s) {
    switch (s) {
    case SolverStatus::Unsolved:
        return "Unsolved";
    case SolverStatus::Solved:
        return "Solved";
    case SolverStatus::PrimalInfeasible:
        return "PrimalInfeasible";
    case SolverStatus::DualInfeasible:
        return "DualInfeasible";
    case SolverStatus::AlmostSolved:
        return "AlmostSolved";
    case SolverStatus::AlmostPrimalInfeasible:
        return "AlmostPrimalInfeasible";
    case SolverStatus::AlmostDualInfeasible:
        return "AlmostDualInfeasible";
    case SolverStatus::MaxIterations:
        return "MaxIterations";
    case SolverStatus::MaxTime:
        return "MaxTime";
    case SolverStatus::NumericalError:
        return "NumericalError";
    case SolverStatus::InsufficientProgress:
        return "InsufficientProgress";
    case SolverStatus::CallbackTerminated:
        return "CallbackTerminated";
    }
    return "Unknown";
}

} // namespace clarabel
