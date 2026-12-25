// C++ port of Clarabel.rs src/solver/core/cones/socone.rs
#pragma once

#include "clarabel/solver/cones/cone.hpp"
#include "clarabel/solver/cones/symmetric_common.hpp"

#include <cmath>
#include <optional>
#include <vector>

namespace clarabel {

namespace soc_internal {

// residual: z0² - ||z1||²
inline FloatT soc_residual(std::span<const FloatT> z) {
    FloatT z1norm = vecmath::norm(z.subspan(1));
    return (z[0] - z1norm) * (z[0] + z1norm);
}

inline FloatT sqrt_soc_residual(std::span<const FloatT> z) {
    FloatT res = soc_residual(z);
    return res > 0.0 ? std::sqrt(res) : 0.0;
}

// residual at z + α·dz without storing the intermediate vector
inline FloatT soc_residual_shifted(std::span<const FloatT> z, std::span<const FloatT> dz,
                                   FloatT alpha) {
    FloatT x0 = z[0] + alpha * dz[0];
    FloatT x1norm = vecmath::norm_shifted(z.subspan(1), dz.subspan(1), alpha);
    return (x0 - x1norm) * (x0 + x1norm);
}

inline void circ_op(std::span<FloatT> x, std::span<const FloatT> y, std::span<const FloatT> z) {
    x[0] = vecmath::dot(y, z);
    FloatT y0 = y[0], z0 = z[0];
    vecmath::waxpby(x.subspan(1), y0, z.subspan(1), z0, y.subspan(1));
}

inline void inv_circ_op(std::span<FloatT> x, std::span<const FloatT> y,
                        std::span<const FloatT> z) {
    FloatT p = soc_residual(y);
    FloatT pinv = 1.0 / p;
    FloatT v = vecmath::dot(y.subspan(1), z.subspan(1));

    x[0] = (y[0] * z[0] - v) * pinv;

    FloatT c1 = pinv * (v / y[0] - z[0]);
    FloatT c2 = 1.0 / y[0];
    vecmath::waxpby(x.subspan(1), c1, y.subspan(1), c2, z.subspan(1));
}

// find the maximum step length α≥0 so that x + αy stays in the SOC
inline FloatT step_length_soc_component(std::span<const FloatT> x, std::span<const FloatT> y,
                                        FloatT alpha_max) {
    // upper bound the step length by the maximum allowable
    // step length for the scalar part of the cone
    if (x[0] >= 0.0 && y[0] < 0.0) {
        alpha_max = std::min(alpha_max, -x[0] / y[0]);
    }

    // assume that x is in the SOC, and find the minimum positive root
    // of the quadratic equation: ||x₁+αy₁||² = (x₀ + αy₀)²
    FloatT a = soc_residual(y); // NB: could be negative
    FloatT b = 2.0 * (x[0] * y[0] - vecmath::dot(x.subspan(1), y.subspan(1)));
    FloatT c = std::max(0.0, soc_residual(x)); // should be ≥ 0
    FloatT d = b * b - 4.0 * a * c;

    if (c < 0.0) {
        throw std::logic_error("starting point of line search not in SOC");
    }

    if ((a > 0.0 && b > 0.0) || d < 0.0) {
        // all negative roots / complex root pair -> infinite step length
        return alpha_max;
    } else if (a == 0.0) {
        // edge case with only one root: search direction is exactly on
        // the cone boundary; b can't be negative by self-duality
        return alpha_max;
    } else if (c == 0.0) {
        // edge case with one root at 0: the initial point is exactly on
        // the cone boundary; other root is -b/a
        return a >= 0.0 ? alpha_max : 0.0;
    }

    // a pair of real roots; choose the smallest positive one,
    // being cautious about cancellations (Goldberg, ACM CS 1991, §1.4)
    FloatT t = (b >= 0.0) ? (-b - std::sqrt(d)) : (-b + std::sqrt(d));

    FloatT r1 = (2.0 * c) / t;
    FloatT r2 = t / (2.0 * a);

    r1 = r1 < 0.0 ? std::numeric_limits<FloatT>::infinity() : r1;
    r2 = r2 < 0.0 ? std::numeric_limits<FloatT>::infinity() : r2;

    return std::min(alpha_max, std::min(r1, r2));
}

// use the fast product method from ECOS ECC paper
inline void soc_mul_W_inner(std::span<FloatT> y, std::span<const FloatT> x, FloatT alpha,
                            FloatT beta, std::span<const FloatT> w, FloatT eta) {
    FloatT zeta = vecmath::dot(w.subspan(1), x.subspan(1));
    FloatT c = x[0] + zeta / (1.0 + w[0]);

    y[0] = (alpha * eta) * (w[0] * x[0] + zeta) + beta * y[0];

    vecmath::axpby(y.subspan(1), alpha * eta * c, w.subspan(1), beta);
    vecmath::axpby(y.subspan(1), alpha * eta, x.subspan(1), 1.0);
}

// use the fast inverse product method from ECOS ECC paper
inline void soc_mul_Winv_inner(std::span<FloatT> y, std::span<const FloatT> x, FloatT alpha,
                               FloatT beta, std::span<const FloatT> w, FloatT eta) {
    FloatT zeta = vecmath::dot(w.subspan(1), x.subspan(1));
    FloatT c = -x[0] + zeta / (1.0 + w[0]);

    y[0] = (alpha / eta) * (w[0] * x[0] - zeta) + beta * y[0];

    vecmath::axpby(y.subspan(1), alpha / eta * c, w.subspan(1), beta);
    vecmath::axpby(y.subspan(1), alpha / eta, x.subspan(1), 1.0);
}

} // namespace soc_internal

struct SecondOrderConeSparseData {
    // vectors for rank 2 update representation of W²
    std::vector<FloatT> u;
    std::vector<FloatT> v;
    // additional scalar terms for rank-2 rep
    FloatT d = 1.0;

    explicit SecondOrderConeSparseData(size_t dim) : u(dim, 0.0), v(dim, 0.0) {}
};

class SecondOrderCone : public Cone {
public:
    size_t dim;
    // internal working variables for W and its products
    std::vector<FloatT> w;
    // scaled version of (s,z)
    std::vector<FloatT> lambda;
    FloatT eta = 0.0;
    std::optional<SecondOrderConeSparseData> sparse_data;

    explicit SecondOrderCone(size_t dim) : dim(dim), w(dim, 0.0), lambda(dim, 0.0) {
        constexpr size_t SOC_NO_EXPANSION_MAX_SIZE = 4;
        assert(dim >= 2);
        if (dim > SOC_NO_EXPANSION_MAX_SIZE) {
            sparse_data.emplace(dim);
        }
    }

    size_t degree() const override { return 1; } // e'*e = 1
    size_t numel() const override { return dim; }
    bool is_symmetric() const override { return true; }
    bool is_sparse_expandable() const override { return sparse_data.has_value(); }
    bool allows_primal_dual_scaling() const override { return true; }

    bool rectify_equilibration(std::span<FloatT> delta, std::span<const FloatT> e) const override {
        vecmath::copy_from(delta, e);
        vecmath::recip(delta);
        vecmath::scale(delta, vecmath::mean(e));
        return true; // scalar equilibration
    }

    std::pair<FloatT, FloatT> margins(std::span<FloatT> z, PrimalOrDualCone) override {
        FloatT alpha = z[0] - vecmath::norm(z.subspan(1));
        FloatT beta = std::max(0.0, alpha);
        return {alpha, beta};
    }

    void scaled_unit_shift(std::span<FloatT> z, FloatT alpha, PrimalOrDualCone) override {
        z[0] += alpha;
    }

    void unit_initialization(std::span<FloatT> z, std::span<FloatT> s) override {
        vecmath::set(s, 0.0);
        vecmath::set(z, 0.0);
        scaled_unit_shift(s, 1.0, PrimalOrDualCone::PrimalCone);
        scaled_unit_shift(z, 1.0, PrimalOrDualCone::DualCone);
    }

    void set_identity_scaling() override {
        vecmath::set(w, 0.0);
        w[0] = 1.0;
        eta = 1.0;

        if (sparse_data) {
            sparse_data->d = 0.5;
            vecmath::set(sparse_data->u, 0.0);
            sparse_data->u[0] = 0.70710678118654752440; // FRAC_1_SQRT_2
            vecmath::set(sparse_data->v, 0.0);
        }
    }

    bool update_scaling(std::span<const FloatT> s, std::span<const FloatT> z, FloatT,
                        ScalingStrategy) override {
        using namespace soc_internal;

        // first calculate the scaled vector w
        FloatT zscale = sqrt_soc_residual(z);
        FloatT sscale = sqrt_soc_residual(s);

        // fail if either s or z is not an interior point
        if (zscale == 0.0 || sscale == 0.0) {
            return false;
        }

        // the leading scalar term for W^TW
        eta = std::sqrt(sscale / zscale);

        // construct w and normalize
        vecmath::copy_from(w, s);
        vecmath::scale(w, 1.0 / sscale);
        w[0] += z[0] / zscale;
        vecmath::axpby(std::span<FloatT>(w).subspan(1), -1.0 / zscale, z.subspan(1), 1.0);

        FloatT wscale = sqrt_soc_residual(w);
        // fail if w is not an interior point
        if (wscale == 0.0) {
            return false;
        }
        vecmath::scale(w, 1.0 / wscale);

        // try to force badly scaled w to come out normalized
        FloatT w1sq = vecmath::sumsq(std::span<const FloatT>(w).subspan(1));
        w[0] = std::sqrt(1.0 + w1sq);

        // compute the scaling point λ.  Should satisfy λ = Wz = W⁻ᵀs
        FloatT gamma = 0.5 * wscale;
        lambda[0] = gamma;
        vecmath::waxpby(std::span<FloatT>(lambda).subspan(1), (gamma + z[0] / zscale) / sscale,
                        s.subspan(1), (gamma + s[0] / sscale) / zscale, z.subspan(1));
        vecmath::scale(std::span<FloatT>(lambda).subspan(1),
                       1.0 / (s[0] / sscale + z[0] / zscale + 2.0 * gamma));
        vecmath::scale(lambda, std::sqrt(sscale * zscale));

        // populate sparse expansion terms if allocated
        if (sparse_data) {
            FloatT alpha = 2.0 * w[0];

            // scalar d is the upper LH corner of the diagonal
            // term in the rank-2 update form of W^TW
            FloatT wsq = w[0] * w[0] + w1sq;
            FloatT wsqinv = 1.0 / wsq;
            sparse_data->d = 0.5 * wsqinv;

            // the vectors for the rank two update representation of W^TW
            FloatT u0 = std::sqrt(wsq - sparse_data->d);
            FloatT u1 = alpha / u0;
            FloatT v0 = 0.0;
            FloatT v1 = std::sqrt(2.0 * (2.0 + wsqinv) / (2.0 * wsq - wsqinv));

            sparse_data->u[0] = u0;
            vecmath::axpby(std::span<FloatT>(sparse_data->u).subspan(1), u1,
                           std::span<const FloatT>(w).subspan(1), 0.0);
            sparse_data->v[0] = v0;
            vecmath::axpby(std::span<FloatT>(sparse_data->v).subspan(1), v1,
                           std::span<const FloatT>(w).subspan(1), 0.0);
        }

        return true;
    }

    bool Hs_is_diagonal() const override { return is_sparse_expandable(); }

    void get_Hs(std::span<FloatT> Hsblock) const override {
        if (sparse_data) {
            // For sparse form, return the diagonal D block from the
            // sparse representation of W^TW (not the two entries at the
            // bottom right of the block)
            vecmath::set(Hsblock, eta * eta);
            Hsblock[0] *= sparse_data->d;
        } else {
            // for dense form, H = η²(2wwᵀ - J), J = diag(1,-I),
            // packed into dense triu form

            // 2*w[0]² - 1, avoiding bad cancellations
            const FloatT SQRT2 = std::sqrt(2.0);
            Hsblock[0] = (SQRT2 * w[0] - 1.0) * (SQRT2 * w[0] + 1.0);

            size_t hidx = 1;
            for (size_t col = 1; col < dim; ++col) {
                FloatT wcol = w[col];
                for (size_t row = 0; row <= col; ++row) {
                    Hsblock[hidx] = 2.0 * w[row] * wcol;
                    hidx += 1;
                }
                // go back to add the offset term from J
                Hsblock[hidx - 1] += 1.0;
            }
            vecmath::scale(Hsblock, eta * eta);
        }
    }

    void mul_Hs(std::span<FloatT> y, std::span<const FloatT> x, std::span<FloatT>) override {
        FloatT c = vecmath::dot(w, x) * 2.0;
        vecmath::copy_from(y, x);
        y[0] = -x[0];
        vecmath::axpby(y, c, std::span<const FloatT>(w), 1.0);
        vecmath::scale(y, eta * eta);
    }

    void affine_ds(std::span<FloatT> ds, std::span<const FloatT>) const override {
        soc_internal::circ_op(ds, std::span<const FloatT>(lambda),
                              std::span<const FloatT>(lambda));
    }

    void combined_ds_shift(std::span<FloatT> shift, std::span<FloatT> step_z,
                           std::span<FloatT> step_s, FloatT sigma_mu) override {
        combined_ds_shift_symmetric(*this, shift, step_z, step_s, sigma_mu);
    }

    void ds_from_dz_offset(std::span<FloatT> out, std::span<const FloatT> ds, std::span<FloatT>,
                           std::span<const FloatT> z) override {
        using namespace soc_internal;
        // out = Wᵀ(λ \ ds).  Below is equivalent but a little more stable

        FloatT resz = soc_residual(z);

        FloatT l1ds1 = vecmath::dot(std::span<const FloatT>(lambda).subspan(1), ds.subspan(1));
        FloatT w1ds1 = vecmath::dot(std::span<const FloatT>(w).subspan(1), ds.subspan(1));

        vecmath::scalarop_from(out, [](FloatT zi) { return -zi; }, z);
        out[0] = z[0];

        FloatT c = lambda[0] * ds[0] - l1ds1;
        vecmath::scale(out, c / resz);

        out[0] += eta * w1ds1;
        for (size_t i = 1; i < out.size(); ++i) {
            out[i] += eta * (ds[i] + w1ds1 / (1.0 + w[0]) * w[i]);
        }

        vecmath::scale(out, 1.0 / lambda[0]);
    }

    std::pair<FloatT, FloatT> step_length(std::span<const FloatT> dz, std::span<const FloatT> ds,
                                          std::span<const FloatT> z, std::span<const FloatT> s,
                                          const DefaultSettings &,
                                          FloatT alpha_max) override {
        FloatT alpha_z = soc_internal::step_length_soc_component(z, dz, alpha_max);
        FloatT alpha_s = soc_internal::step_length_soc_component(s, ds, alpha_max);
        return {alpha_z, alpha_s};
    }

    FloatT compute_barrier(std::span<const FloatT> z, std::span<const FloatT> s,
                           std::span<const FloatT> dz, std::span<const FloatT> ds,
                           FloatT alpha) override {
        FloatT res_s = soc_internal::soc_residual_shifted(s, ds, alpha);
        FloatT res_z = soc_internal::soc_residual_shifted(z, dz, alpha);

        if (res_s > 0.0 && res_z > 0.0) {
            return -logsafe(res_s * res_z) * 0.5;
        }
        return std::numeric_limits<FloatT>::infinity();
    }

    SupportedConeTag tag() const override { return SupportedConeTag::SecondOrderCone; }

    //---------------------------------------------
    // operations supported by symmetric cones only

    void lambda_inv_circ_op(std::span<FloatT> x, std::span<const FloatT> z) {
        soc_internal::inv_circ_op(x, std::span<const FloatT>(lambda), z);
    }

    void mul_W(MatrixShape, std::span<FloatT> y, std::span<const FloatT> x, FloatT alpha,
               FloatT beta) {
        // symmetric, so ignore transpose
        soc_internal::soc_mul_W_inner(y, x, alpha, beta, w, eta);
    }

    void mul_Winv(MatrixShape, std::span<FloatT> y, std::span<const FloatT> x, FloatT alpha,
                  FloatT beta) {
        soc_internal::soc_mul_Winv_inner(y, x, alpha, beta, w, eta);
    }

    // Jordan algebra operations
    void circ_op(std::span<FloatT> x, std::span<const FloatT> y, std::span<const FloatT> z) {
        soc_internal::circ_op(x, y, z);
    }

    void inv_circ_op(std::span<FloatT> x, std::span<const FloatT> y, std::span<const FloatT> z) {
        soc_internal::inv_circ_op(x, y, z);
    }
};

} // namespace clarabel
