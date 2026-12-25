// C++ port of Clarabel.rs src/solver/core/cones/psdtrianglecone.rs
#pragma once

#include "clarabel/algebra/dense_factorizations.hpp"
#include "clarabel/algebra/dense_matrix.hpp"
#include "clarabel/solver/cones/cone.hpp"
#include "clarabel/solver/cones/symmetric_common.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace clarabel {

// ------------------------------------
// Positive Semidefinite Cone (Scaled triangular form)
// ------------------------------------

namespace psd_internal {

struct PSDConeData {
    CholeskyEngine chol1;
    CholeskyEngine chol2;
    SVDEngine SVD;
    EigEngine Eig;
    std::vector<FloatT> lambda;
    std::vector<FloatT> lambda_isqrt;
    DenseMatrix R;
    DenseMatrix Rinv;
    DenseMatrix Hs;

    // workspace for various internal uses
    DenseMatrix workmat1;
    DenseMatrix workmat2;
    DenseMatrix workmat3;
    std::vector<FloatT> workvec;

    explicit PSDConeData(size_t n)
        : chol1(n), chol2(n), SVD({n, n}), Eig(n), lambda(n, 0.0), lambda_isqrt(n, 0.0),
          R(DenseMatrix::zeros(n, n)), Rinv(DenseMatrix::zeros(n, n)),
          Hs(DenseMatrix::zeros(triangular_number(n), triangular_number(n))),
          workmat1(DenseMatrix::zeros(n, n)), workmat2(DenseMatrix::zeros(n, n)),
          workmat3(DenseMatrix::zeros(n, n)), workvec(triangular_number(n), 0.0) {}
};

// y = α Rx X Rx' + β y  (T) or  y = α Rx' X Rx + β y (N),
// with x, y in svec form.  Rx is R (for W) or Rinv (for W^{-T}).
inline void mul_Wx_inner(MatrixShape is_transpose, std::span<FloatT> y, std::span<const FloatT> x,
                         FloatT alpha, FloatT beta, const DenseMatrix &Rx, DenseMatrix &workmat1,
                         DenseMatrix &workmat2, DenseMatrix &workmat3) {
    DenseMatrix &X = workmat1;
    DenseMatrix &Y = workmat2;
    DenseMatrix &tmp = workmat3;

    svec_to_mat(X, x);
    svec_to_mat(Y, y);

    if (is_transpose == MatrixShape::T) {
        // Y .= α*(R*X*R') + βY        #W^T*x,   or....
        // Y .= α*(Rinv*X*Rinv') + βY  #W^{-T}*x
        mul(tmp, X, adjoint(Rx), 1.0, 0.0);
        mul(Y, Rx, tmp, alpha, beta);
    } else {
        // Y .= α*(R'*X*R) + βY         #W*x
        // Y .= α*(Rinv'*X*Rinv) + βY   #W^{-1}*x
        mul(tmp, adjoint(Rx), X, 1.0, 0.0);
        mul(Y, tmp, Rx, alpha, beta);
    }
    mat_to_svec(y, Y);
}

inline FloatT step_length_psd_component(DenseMatrix &work_delta, EigEngine &engine,
                                        std::span<const FloatT> d,
                                        std::span<const FloatT> lambda_isqrt, FloatT alpha_max) {
    FloatT gamma;
    if (d.empty()) {
        gamma = std::numeric_limits<FloatT>::max();
    } else {
        svec_to_mat(work_delta, d);
        work_delta.lrscale(lambda_isqrt, lambda_isqrt);
        engine.eigvals(work_delta); // throws DenseFactorizationError (Rust: expect)
        gamma = vecmath::minimum(std::span<const FloatT>(engine.lambda));
    }

    if (gamma < 0.0) {
        return std::min(-1.0 / gamma, alpha_max);
    }
    return alpha_max;
}

// produce the upper triangular part of the symmetric Kronecker product of
// a symmetric matrix A with itself, i.e. triu(A ⊗_s A)
template <typename M> void skron(DenseMatrix &out, const SymmetricDense<M> &A) {
    // A is symmetric, so we can use the triu() method
    assert(A.is_triu_src());

    const FloatT sqrt2 = std::sqrt(2.0);
    size_t n = A.nrows();

    size_t col = 0;
    for (size_t l = 0; l < n; ++l) {
        for (size_t k = 0; k <= l; ++k) {
            size_t row = 0;
            bool kl_eq = (k == l);

            for (size_t j = 0; j < n; ++j) {
                FloatT Ajl = A(j, l);
                FloatT Ajk = A(j, k);

                for (size_t i = 0; i <= j; ++i) {
                    if (row > col) {
                        break;
                    }

                    bool ij_eq = (i == j);

                    if (!ij_eq && !kl_eq) {
                        out(row, col) = A(i, k) * Ajl + A(i, l) * Ajk;
                    } else if (ij_eq && !kl_eq) {
                        out(row, col) = sqrt2 * Ajl * Ajk;
                    } else if (!ij_eq && kl_eq) {
                        out(row, col) = sqrt2 * A(i, l) * Ajk;
                    } else {
                        out(row, col) = Ajl * Ajl;
                    }

                    ++row;
                } // end i
            } // end j
            ++col;
        } // end k
    } // end l
}

} // namespace psd_internal

class PSDTriangleCone : public Cone {
public:
    size_t n;     // matrix dimension, i.e. matrix is n x n
    size_t numel_; // total number of elements in (lower triangle of) the matrix
    psd_internal::PSDConeData data;

    explicit PSDTriangleCone(size_t n_) : n(n_), numel_(triangular_number(n_)), data(n_) {}

    size_t degree() const override { return n; }
    size_t numel() const override { return numel_; }
    bool is_symmetric() const override { return true; }
    bool is_sparse_expandable() const override { return false; }
    bool allows_primal_dual_scaling() const override { return true; }

    bool rectify_equilibration(std::span<FloatT> delta, std::span<const FloatT> e) const override {
        vecmath::copy_from(delta, e);
        vecmath::recip(delta);
        vecmath::scale(delta, vecmath::mean(e));
        return true; // scalar equilibration
    }

    // functions relating to unit vectors and cone initialization
    std::pair<FloatT, FloatT> margins(std::span<FloatT> z, PrimalOrDualCone) override {
        FloatT alpha;
        FloatT beta;

        if (z.empty()) {
            alpha = std::numeric_limits<FloatT>::max();
            beta = 0.0;
        } else {
            DenseMatrix &Z = data.workmat1;
            svec_to_mat(Z, std::span<const FloatT>(z));
            data.Eig.eigvals(Z); // throws DenseFactorizationError (Rust: expect)
            const std::vector<FloatT> &e = data.Eig.lambda;
            alpha = vecmath::minimum(std::span<const FloatT>(e));
            beta = 0.0;
            for (FloatT x : e) {
                beta += std::max(x, 0.0); // = sum(e[e .> 0])
            }
        }

        return {alpha, beta};
    }

    void scaled_unit_shift(std::span<FloatT> z, FloatT alpha, PrimalOrDualCone) override {
        // adds αI to the vectorized triangle,
        // at elements [1,3,6....n(n+1)/2]
        for (size_t k = 0; k < n; ++k) {
            z[triangular_index(k)] += alpha;
        }
    }

    void unit_initialization(std::span<FloatT> z, std::span<FloatT> s) override {
        vecmath::set(s, 0.0);
        vecmath::set(z, 0.0);
        scaled_unit_shift(s, 1.0, PrimalOrDualCone::PrimalCone);
        scaled_unit_shift(z, 1.0, PrimalOrDualCone::DualCone);
    }

    void set_identity_scaling() override {
        data.R.set_identity();
        data.Rinv.set_identity();
        data.Hs.set_identity();
    }

    bool update_scaling(std::span<const FloatT> s, std::span<const FloatT> z, FloatT,
                        ScalingStrategy) override {
        if (s.empty()) {
            // bail early on zero length cone
            return true;
        }

        psd_internal::PSDConeData &f = data;
        DenseMatrix &S = f.workmat1;
        DenseMatrix &Z = f.workmat2;
        svec_to_mat(S, s);
        svec_to_mat(Z, z);

        // compute Cholesky factors; bail if either factorization fails
        try {
            f.chol1.factor(S);
            f.chol2.factor(Z);
        } catch (const DenseFactorizationError &) {
            return false;
        }

        const DenseMatrix &L1 = f.chol1.L;
        const DenseMatrix &L2 = f.chol2.L;

        // SVD of L2'*L1
        DenseMatrix &tmp = f.workmat1;
        mul(tmp, adjoint(L2), L1, 1.0, 0.0);
        f.SVD.factor(tmp); // throws DenseFactorizationError (Rust: expect)

        // assemble λ (diagonal), R and Rinv
        vecmath::copy_from(std::span<FloatT>(f.lambda), std::span<const FloatT>(f.SVD.s));
        vecmath::copy_from(std::span<FloatT>(f.lambda_isqrt), std::span<const FloatT>(f.lambda));
        vecmath::sqrt(std::span<FloatT>(f.lambda_isqrt));
        vecmath::recip(std::span<FloatT>(f.lambda_isqrt));

        // f.R = L1*(f.SVD.V)*f.Λisqrt
        mul(f.R, L1, adjoint(f.SVD.Vt), 1.0, 0.0);
        f.R.rscale(std::span<const FloatT>(f.lambda_isqrt));

        // f.Rinv .= f.Λisqrt*(f.SVD.U)'*L2'
        mul(f.Rinv, adjoint(f.SVD.U), adjoint(L2), 1.0, 0.0);
        f.Rinv.lscale(std::span<const FloatT>(f.lambda_isqrt));

        // compute R*R^T (upper triangular part only)
        DenseMatrix &RRt = f.workmat1;
        vecmath::set(std::span<FloatT>(RRt.data), 0.0);
        syrk(RRt, f.R, 1.0, 0.0, MatrixTriangle::Triu);

        psd_internal::skron(f.Hs, symmetric(RRt, MatrixTriangle::Triu));

        return true;
    }

    bool Hs_is_diagonal() const override { return false; }

    void get_Hs(std::span<FloatT> Hsblock) const override {
        pack_triu(symmetric(data.Hs, MatrixTriangle::Triu), Hsblock);
    }

    void mul_Hs(std::span<FloatT> y, std::span<const FloatT> x, std::span<FloatT> work) override {
        // PJG: Why this way instead of Hs.sym() * x?
        mul_W(MatrixShape::N, work, x, 1.0, 0.0);       // work = Wx
        mul_W(MatrixShape::T, y, std::span<const FloatT>(work), 1.0, 0.0); // y = Wᵀwork = W^TWx
    }

    void affine_ds(std::span<FloatT> ds, std::span<const FloatT>) const override {
        vecmath::set(ds, 0.0);
        for (size_t k = 0; k < n; ++k) {
            ds[triangular_index(k)] = data.lambda[k] * data.lambda[k];
        }
    }

    void combined_ds_shift(std::span<FloatT> shift, std::span<FloatT> step_z,
                           std::span<FloatT> step_s, FloatT sigma_mu) override {
        combined_ds_shift_symmetric(*this, shift, step_z, step_s, sigma_mu);
    }

    void ds_from_dz_offset(std::span<FloatT> out, std::span<const FloatT> ds,
                           std::span<FloatT> work, std::span<const FloatT>) override {
        ds_from_dz_offset_symmetric(*this, out, ds, work);
    }

    std::pair<FloatT, FloatT> step_length(std::span<const FloatT> dz, std::span<const FloatT> ds,
                                          std::span<const FloatT>, std::span<const FloatT>,
                                          const DefaultSettings &, FloatT alpha_max) override {
        std::span<const FloatT> lambda_isqrt(data.lambda_isqrt);
        std::span<FloatT> d(data.workvec);

        // d = Δz̃ = WΔz
        psd_internal::mul_Wx_inner(MatrixShape::N, d, dz, 1.0, 0.0, data.R, data.workmat1,
                                   data.workmat2, data.workmat3);
        FloatT alpha_z =
            psd_internal::step_length_psd_component(data.workmat1, data.Eig, d, lambda_isqrt,
                                                    alpha_max);

        // d = Δs̃ = W^{-T}Δs
        psd_internal::mul_Wx_inner(MatrixShape::T, d, ds, 1.0, 0.0, data.Rinv, data.workmat1,
                                   data.workmat2, data.workmat3);
        FloatT alpha_s =
            psd_internal::step_length_psd_component(data.workmat1, data.Eig, d, lambda_isqrt,
                                                    alpha_max);

        return {alpha_z, alpha_s};
    }

    FloatT compute_barrier(std::span<const FloatT> z, std::span<const FloatT> s,
                           std::span<const FloatT> dz, std::span<const FloatT> ds,
                           FloatT alpha) override {
        FloatT barrier = 0.0;
        barrier -= logdet_barrier(z, dz, alpha);
        barrier -= logdet_barrier(s, ds, alpha);
        return barrier;
    }

    SupportedConeTag tag() const override { return SupportedConeTag::PSDTriangleCone; }

    //---------------------------------------------
    // operations supported by symmetric cones only

    // implements x = λ \ z for the SDP cone
    void lambda_inv_circ_op(std::span<FloatT> x, std::span<const FloatT> z) {
        DenseMatrix &X = data.workmat1;
        DenseMatrix &Z = data.workmat2;

        svec_to_mat(X, std::span<const FloatT>(x));
        svec_to_mat(Z, z);

        const std::vector<FloatT> &lambda = data.lambda;
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                X(i, j) = (2.0 * Z(i, j)) / (lambda[i] + lambda[j]);
            }
        }
        mat_to_svec(x, X);
    }

    void mul_W(MatrixShape is_transpose, std::span<FloatT> y, std::span<const FloatT> x,
               FloatT alpha, FloatT beta) {
        psd_internal::mul_Wx_inner(is_transpose, y, x, alpha, beta, data.R, data.workmat1,
                                   data.workmat2, data.workmat3);
    }

    void mul_Winv(MatrixShape is_transpose, std::span<FloatT> y, std::span<const FloatT> x,
                  FloatT alpha, FloatT beta) {
        psd_internal::mul_Wx_inner(is_transpose, y, x, alpha, beta, data.Rinv, data.workmat1,
                                   data.workmat2, data.workmat3);
    }

    // Jordan algebra operations
    void circ_op(std::span<FloatT> x, std::span<const FloatT> y, std::span<const FloatT> z) {
        DenseMatrix &Y = data.workmat1;
        DenseMatrix &Z = data.workmat2;
        DenseMatrix &X = data.workmat3;
        svec_to_mat(Y, y);
        svec_to_mat(Z, z);

        // X .= (Y*Z + Z*Y)/2
        // NB: works b/c Y and Z are both symmetric
        vecmath::set(std::span<FloatT>(X.data), 0.0); // X.sym_up() will assert is_triu
        syr2k(X, Y, Z, 0.5, 0.0, MatrixTriangle::Triu);
        mat_to_svec(x, symmetric(X, MatrixTriangle::Triu));
    }

    void inv_circ_op(std::span<FloatT>, std::span<const FloatT>, std::span<const FloatT>) {
        // X should be the solution to (YX + XY)/2 = Z.  For general arguments
        // this requires solution of a symmetric Sylvester equation; matching
        // the Rust code, which marks this unreachable!().
        throw std::logic_error("inv_circ_op is not implemented for the PSD cone");
    }

private:
    FloatT logdet_barrier(std::span<const FloatT> x, std::span<const FloatT> dx, FloatT alpha) {
        DenseMatrix &Q = data.workmat1;
        std::span<FloatT> q(data.workvec);
        vecmath::waxpby(q, 1.0, x, alpha, dx);
        svec_to_mat(Q, std::span<const FloatT>(q));

        try {
            data.chol1.factor(Q);
            return data.chol1.logdet();
        } catch (const DenseFactorizationError &) {
            return std::numeric_limits<FloatT>::infinity();
        }
    }
};

} // namespace clarabel
