// C++ port of Clarabel.rs src/solver/implementations/default/data_updating.rs
#include "clarabel/solver/implementations/default/solver.hpp"

namespace clarabel {

//---------------- internal update implementations ----------------

// full-values update: overwrite all nonzero values, preserving sparsity
static void update_matrix_values(CscMatrix &M, std::span<const FloatT> data,
                                 std::span<const FloatT> lscale, std::span<const FloatT> rscale,
                                 const FloatT *cscale) {
    if (data.empty()) {
        return;
    }
    if (data.size() != M.nzval.size()) {
        throw DataUpdateError(DataUpdateError::Kind::BadFormat);
    }

    vecmath::copy_from(M.nzval, data);

    // reapply original equilibration
    M.lrscale(lscale, rscale);
    if (cscale) {
        M.scale(*cscale);
    }
}

// selective update of values at given indices
static void update_matrix_indexed(CscMatrix &M,
                                  const std::pair<std::vector<size_t>, std::vector<FloatT>> &iv,
                                  std::span<const FloatT> lscale, std::span<const FloatT> rscale,
                                  const FloatT *cscale) {
    const auto &[indices, values] = iv;
    // Rust iterates zip(indices, values), truncating to the shorter
    size_t count = std::min(indices.size(), values.size());
    for (size_t k = 0; k < count; ++k) {
        size_t idx = indices[k];
        FloatT value = values[k];
        if (idx >= M.nzval.size()) {
            throw DataUpdateError(DataUpdateError::Kind::BadFormat);
        }
        auto [row, col] = M.index_to_coord(idx);
        if (cscale) {
            M.nzval[idx] = lscale[row] * rscale[col] * (*cscale) * value;
        } else {
            M.nzval[idx] = lscale[row] * rscale[col] * value;
        }
    }
}

static void update_vector_values(std::vector<FloatT> &v, std::span<const FloatT> data,
                                 std::span<const FloatT> vscale, const FloatT *cscale) {
    if (data.empty()) {
        return;
    }
    if (data.size() != v.size()) {
        throw DataUpdateError(DataUpdateError::Kind::BadFormat);
    }

    vecmath::copy_from(v, data);

    // reapply original equilibration
    vecmath::hadamard(v, vscale);

    if (cscale) {
        vecmath::scale(v, *cscale);
    }
}

static void update_vector_indexed(std::vector<FloatT> &v,
                                  const std::pair<std::vector<size_t>, std::vector<FloatT>> &iv,
                                  std::span<const FloatT> vscale, const FloatT *cscale) {
    const auto &[indices, values] = iv;
    // Rust iterates zip(indices, values), truncating to the shorter
    size_t count = std::min(indices.size(), values.size());
    for (size_t k = 0; k < count; ++k) {
        size_t idx = indices[k];
        FloatT value = values[k];
        if (idx >= v.size()) {
            throw DataUpdateError(DataUpdateError::Kind::BadFormat);
        }
        if (cscale) {
            v[idx] = value * vscale[idx] * (*cscale);
        } else {
            v[idx] = value * vscale[idx];
        }
    }
}

//---------------- DefaultSolver update methods ----------------

void DefaultSolver::update_P(const CscMatrix &Pnew) {
    check_data_update_allowed_throw();
    try {
        data.P.check_equal_sparsity(Pnew);
    } catch (const SparseFormatError &e) {
        throw DataUpdateError(e);
    }
    update_P(std::span<const FloatT>(Pnew.nzval));
}

void DefaultSolver::update_P(std::span<const FloatT> nzvals) {
    check_data_update_allowed_throw();
    const auto &d = data.equilibration.d;
    FloatT c = data.equilibration.c;
    update_matrix_values(data.P, nzvals, d, d, &c);
    // overwrite KKT data
    kktsystem.update_P(data.P);
}

void DefaultSolver::update_P(const std::pair<std::vector<size_t>, std::vector<FloatT>> &iv) {
    check_data_update_allowed_throw();
    const auto &d = data.equilibration.d;
    FloatT c = data.equilibration.c;
    update_matrix_indexed(data.P, iv, d, d, &c);
    kktsystem.update_P(data.P);
}

void DefaultSolver::update_A(const CscMatrix &Anew) {
    check_data_update_allowed_throw();
    try {
        data.A.check_equal_sparsity(Anew);
    } catch (const SparseFormatError &e) {
        throw DataUpdateError(e);
    }
    update_A(std::span<const FloatT>(Anew.nzval));
}

void DefaultSolver::update_A(std::span<const FloatT> nzvals) {
    check_data_update_allowed_throw();
    const auto &d = data.equilibration.d;
    const auto &e = data.equilibration.e;
    update_matrix_values(data.A, nzvals, e, d, nullptr);
    // overwrite KKT data
    kktsystem.update_A(data.A);
}

void DefaultSolver::update_A(const std::pair<std::vector<size_t>, std::vector<FloatT>> &iv) {
    check_data_update_allowed_throw();
    const auto &d = data.equilibration.d;
    const auto &e = data.equilibration.e;
    update_matrix_indexed(data.A, iv, e, d, nullptr);
    kktsystem.update_A(data.A);
}

void DefaultSolver::update_q(std::span<const FloatT> qnew) {
    check_data_update_allowed_throw();
    const auto &d = data.equilibration.d;
    FloatT c = data.equilibration.c;
    update_vector_values(data.q, qnew, d, &c);

    // flush unscaled norm; recalculated during solve
    data.clear_normq();
}

void DefaultSolver::update_q(const std::pair<std::vector<size_t>, std::vector<FloatT>> &iv) {
    check_data_update_allowed_throw();
    const auto &d = data.equilibration.d;
    FloatT c = data.equilibration.c;
    update_vector_indexed(data.q, iv, d, &c);
    data.clear_normq();
}

void DefaultSolver::update_b(std::span<const FloatT> bnew) {
    check_data_update_allowed_throw();
    const auto &e = data.equilibration.e;
    update_vector_values(data.b, bnew, e, nullptr);

    // flush unscaled norm; recalculated during solve
    data.clear_normb();
}

void DefaultSolver::update_b(const std::pair<std::vector<size_t>, std::vector<FloatT>> &iv) {
    check_data_update_allowed_throw();
    const auto &e = data.equilibration.e;
    update_vector_indexed(data.b, iv, e, nullptr);
    data.clear_normb();
}

void DefaultSolver::update_data(const CscMatrix &P, std::span<const FloatT> q, const CscMatrix &A,
                                std::span<const FloatT> b) {
    update_P(P);
    update_q(q);
    update_A(A);
    update_b(b);
}

bool DefaultSolver::is_data_update_allowed() const {
    if (data.is_presolved()) {
        return false;
    }
    if (data.is_dropped_zeros()) {
        return false;
    }
    if (data.is_chordal_decomposed()) {
        return false;
    }
    return true;
}

} // namespace clarabel

namespace clarabel {
void DefaultSolver::check_data_update_allowed_throw() const {
    if (data.is_presolved()) {
        throw DataUpdateError(DataUpdateError::Kind::PresolveIsActive);
    }
    if (data.is_dropped_zeros()) {
        throw DataUpdateError(DataUpdateError::Kind::DroppedStructuralZeros);
    }
    if (data.is_chordal_decomposed()) {
        throw DataUpdateError(DataUpdateError::Kind::ChordalDecompositionIsActive);
    }
}
} // namespace clarabel
