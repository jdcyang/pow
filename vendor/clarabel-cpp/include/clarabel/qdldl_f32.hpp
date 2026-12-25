// Float32 variant of QDLDLFactorisation for the mixed-precision KKT
// backend (mirrors CuClarabel's CUDSSDirectLDLSolverMixed).
//
// The permutation, elimination tree and factor structure are computed
// once from the (double) input matrix; all numeric factorization and
// triangular solves run in float.  Value updates are cast from double.
#pragma once

#include "clarabel/qdldl.hpp"

#include <vector>

namespace clarabel {

class QDLDLFactorisationF32 {
    struct Workspace {
        std::vector<size_t> etree;
        std::vector<size_t> Lnz;
        std::vector<size_t> iwork;
        std::vector<bool> bwork;
        std::vector<float> fwork;
        size_t positive_inertia = 0;

        // structure of the permuted upper triangle (shared with input),
        // numeric values in float
        size_t n = 0;
        std::vector<size_t> triu_colptr;
        std::vector<size_t> triu_rowval;
        std::vector<float> triu_nzval;

        std::vector<size_t> AtoPAPt;
        std::vector<int8_t> Dsigns;
        bool regularize_enable;
        float regularize_eps;
        float regularize_delta;
        size_t regularize_count = 0;
    };

    std::vector<size_t> perm;
    std::vector<size_t> iperm;

    // numeric factor L: structure + float values
    std::vector<size_t> L_colptr;
    std::vector<size_t> L_rowval;
    std::vector<float> L_nzval;
    std::vector<float> D;
    std::vector<float> Dinv;

    Workspace workspace;
    bool is_symbolic = false;

public:
    // create a new LDL^T factorisation in float.  Throws QDLDLError.
    explicit QDLDLFactorisationF32(const CscMatrix &Ain,
                                   const std::optional<QDLDLSettings> &opts = std::nullopt);

    size_t positive_inertia() const { return workspace.positive_inertia; }
    size_t regularize_count() const { return workspace.regularize_count; }

    // Solves Ax = b in place (x replaces b).  b is cast to float
    // internally and the solution written back in double.
    void solve(std::span<FloatT> b);

    // value updates (values are cast from double to float)
    void update_values(std::span<const size_t> indices, std::span<const FloatT> values);
    void scale_values(std::span<const size_t> indices, FloatT scale);
    void offset_values(std::span<const size_t> indices, FloatT offset,
                       std::span<const int8_t> signs);

    // numeric (re)factorization in float.  Throws QDLDLError.
    void refactor();

    size_t nnzA() const { return workspace.triu_colptr[workspace.n]; }
    size_t nnzL() const { return L_rowval.size(); }
    bool symbolic() const { return is_symbolic; }

    // is the current Dinv all finite?  (KKT layer success check)
    bool dinv_is_finite() const;

private:
    void refactor_impl(bool logical);
};

} // namespace clarabel
