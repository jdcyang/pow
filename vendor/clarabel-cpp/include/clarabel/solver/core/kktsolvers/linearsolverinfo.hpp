// C++ port of LinearSolverInfo from Clarabel.rs src/solver/core/kktsolvers/mod.rs
#pragma once

#include <cstddef>
#include <string>

namespace clarabel {

struct LinearSolverInfo {
    // name of the linear solver that was used
    std::string name;
    // number of threads used by solver
    size_t threads = 0;
    // whether the solver used a direct factorisation method
    bool direct = true;
    // nnz in A for A = LDL^T
    size_t nnzA = 0;
    // nnz in L for A = LDL^T
    size_t nnzL = 0;
};

} // namespace clarabel
