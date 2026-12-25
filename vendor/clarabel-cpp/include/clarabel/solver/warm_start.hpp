// Warm starting via the smoothing operator of
//   Chen, Goulart & Jones, "A warmstarting technique for general
//   conic optimization in interior point methods", arXiv:2512.00693.
//
// The smoothing operator for a cone K with ν-log-homogeneous
// self-concordant barrier f and parameter μ > 0 is
//
//   S_{K,μ}(c) := argmin_s { (1/2)||s - c||^2 + μ f(s) }
//
// which has analytic solutions for the nonnegative, second-order and
// positive-semidefinite cones.  Given a previous solution (x*, s*, z*),
// smoothing parameter μ0 and scaling ratio λ > 0, the warm start is
// (Algorithm 1 of the paper):
//
//   c  = s* - λ z*
//   s0 = S_{K,μ0}(c)
//   z0 = (s0 - c) / λ
//   x0 = x*
#pragma once

#include "clarabel/algebra/dense_factorizations.hpp"
#include "clarabel/algebra/dense_matrix.hpp"
#include "clarabel/algebra/vecmath.hpp"
#include "clarabel/solver/cones/compositecone.hpp"

#include <cmath>
#include <optional>
#include <span>

namespace clarabel::warmstart {

// Nonnegative cone: per-component positive root of s^2 - c s - μ = 0
inline void smoothing_nn(std::span<const FloatT> c, FloatT mu, std::span<FloatT> out) {
    for (size_t i = 0; i < c.size(); ++i) {
        out[i] = 0.5 * (c[i] + std::sqrt(c[i] * c[i] + 4.0 * mu));
    }
}

// Second-order cone.  With f(s) = -(1/2)ln(s0^2 - ||s1||^2) (LHSCB ν = 1),
// the optimality conditions of the smoothing operator are
//   s0 - c0 - μ s0/r = 0,  s1 - c1 + μ s1/r = 0,  r = s0^2 - ||s1||^2,
// giving s0 = ρ/(ρ-1)·c0, s1 = ρ/(ρ+1)·c1 with ρ = r/μ satisfying
//   p(ρ) = ρ^4 - Aρ^3 - (2 + 2B)ρ^2 - Aρ + 1 = 0,
//   A = (c0^2 - ||c1||^2)/μ,  B = (c0^2 + ||c1||^2)/μ,
// whose unique root ρ > 1 is found by bracketing + Newton.
inline void smoothing_soc(std::span<const FloatT> c, FloatT mu, std::span<FloatT> out) {
    assert(c.size() >= 2);
    FloatT c0 = c[0];
    FloatT n1sq = vecmath::sumsq(c.subspan(1));

    // degenerate: no tangential part -> scalar quadratic in s0
    if (n1sq == 0.0) {
        out[0] = 0.5 * (c0 + std::sqrt(c0 * c0 + 4.0 * mu));
        vecmath::set(out.subspan(1), 0.0);
        return;
    }
    // degenerate: c0 = 0 -> r = μ, s1 = c1/2, s0 = sqrt(μ + ||c1||^2/4)
    if (c0 == 0.0) {
        out[0] = std::sqrt(mu + 0.25 * n1sq);
        for (size_t i = 1; i < c.size(); ++i) {
            out[i] = 0.5 * c[i];
        }
        return;
    }

    FloatT A = (c0 * c0 - n1sq) / mu;
    FloatT B = (c0 * c0 + n1sq) / mu;

    auto p = [&](FloatT rho) {
        FloatT r2 = rho * rho;
        return r2 * r2 - A * rho * r2 - (2.0 + 2.0 * B) * r2 - A * rho + 1.0;
    };
    auto dp = [&](FloatT rho) {
        FloatT r2 = rho * rho;
        return 4.0 * rho * r2 - 3.0 * A * r2 - 2.0 * (2.0 + 2.0 * B) * rho - A;
    };

    // The quartic is palindromic (p(ρ) = ρ⁴·p(1/ρ)), so its two real
    // roots are a reciprocal pair.  Solve for the unique root ρ' > 1.
    // For c0 > 0 the FOC needs r > μ (use ρ = ρ'); for c0 < 0 it needs
    // r < μ (use ρ = 1/ρ').
    FloatT lo = 1.0, hi = 2.0;
    while (p(hi) < 0.0) {
        hi *= 2.0;
        if (hi > 1e15) {
            break;
        }
    }
    FloatT rho = 0.5 * (lo + hi);
    for (int iter = 0; iter < 200; ++iter) {
        if (p(rho) > 0.0) {
            hi = rho;
        } else {
            lo = rho;
        }
        // Newton step, kept inside the bracket
        FloatT step = p(rho) / dp(rho);
        FloatT next = rho - step;
        if (next <= lo || next >= hi) {
            next = 0.5 * (lo + hi);
        }
        if (std::fabs(next - rho) <= 1e-14 * rho) {
            rho = next;
            break;
        }
        rho = next;
    }

    // The quartic can have two reciprocal root pairs, of which only one
    // gives the actual minimizer (the other is introduced by the
    // squaring step in its derivation).  Evaluate the smoothing
    // objective for both candidates (the > 1 root and its reciprocal)
    // and keep the better one; candidates outside the cone are rejected.
    auto make_point = [&](FloatT r, std::vector<FloatT> &pt) {
        pt[0] = r / (r - 1.0) * c0;
        FloatT s1scale = r / (r + 1.0);
        for (size_t i = 1; i < c.size(); ++i) {
            pt[i] = s1scale * c[i];
        }
    };
    auto residual = [&](const std::vector<FloatT> &pt) {
        FloatT r2 = pt[0] * pt[0];
        for (size_t i = 1; i < pt.size(); ++i) {
            r2 -= pt[i] * pt[i];
        }
        return r2;
    };
    auto objective = [&](const std::vector<FloatT> &pt, FloatT r2) {
        FloatT d2 = 0.0;
        for (size_t i = 0; i < pt.size(); ++i) {
            d2 += (pt[i] - c[i]) * (pt[i] - c[i]);
        }
        return 0.5 * d2 - 0.5 * mu * std::log(r2);
    };

    std::vector<FloatT> p1(c.size()), p2(c.size());
    make_point(rho, p1);
    make_point(1.0 / rho, p2);
    FloatT r1 = residual(p1), r2 = residual(p2);
    // valid points lie in the (positive) second-order cone:
    // r > 0 AND s0 > 0 — the sign-symmetric counterpart is excluded
    bool ok1 = r1 > 0.0 && p1[0] > 0.0;
    bool ok2 = r2 > 0.0 && p2[0] > 0.0;
    const std::vector<FloatT> *best = nullptr;
    if (ok1 && ok2) {
        best = (objective(p1, r1) <= objective(p2, r2)) ? &p1 : &p2;
    } else if (ok1) {
        best = &p1;
    } else if (ok2) {
        best = &p2;
    }
    if (best) {
        vecmath::copy_from(out, std::span<const FloatT>(*best));
    } else {
        // fallback: the > 1 root (should not happen)
        vecmath::copy_from(out, std::span<const FloatT>(p1));
    }
}

// Robust symmetric eigensolver (cyclic Jacobi sweeps) returning
// correctly paired eigenvalues and orthonormal eigenvectors.
// Used instead of EigEngine because the small-matrix (2x2/3x3)
// analytic paths do not guarantee eigenvalue/eigenvector pairing
// order, which this application requires.
inline void jacobi_eigen(DenseMatrix &A, std::vector<FloatT> &lambda, DenseMatrix &V) {
    size_t n = A.nrows();
    V = DenseMatrix::identity(n);
    lambda.assign(n, 0.0);

    for (int sweep = 0; sweep < 100; ++sweep) {
        FloatT off = 0.0;
        for (size_t j = 0; j < n; ++j) {
            for (size_t i = 0; i < j; ++i) {
                off += A(i, j) * A(i, j);
            }
        }
        if (off < 1e-30) {
            break;
        }
        for (size_t p = 0; p + 1 < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                if (A(p, q) == 0.0) {
                    continue;
                }
                FloatT theta = (A(q, q) - A(p, p)) / (2.0 * A(p, q));
                FloatT t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                FloatT cs = 1.0 / std::sqrt(t * t + 1.0);
                FloatT sn = t * cs;
                // rotate rows/cols p,q
                for (size_t k = 0; k < n; ++k) {
                    FloatT akp = A(k, p), akq = A(k, q);
                    A(k, p) = cs * akp - sn * akq;
                    A(k, q) = sn * akp + cs * akq;
                }
                for (size_t k = 0; k < n; ++k) {
                    FloatT apk = A(p, k), aqk = A(q, k);
                    A(p, k) = cs * apk - sn * aqk;
                    A(q, k) = sn * apk + cs * aqk;
                }
                for (size_t k = 0; k < n; ++k) {
                    FloatT vkp = V(k, p), vkq = V(k, q);
                    V(k, p) = cs * vkp - sn * vkq;
                    V(k, q) = sn * vkp + cs * vkq;
                }
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        lambda[i] = A(i, i);
    }
}

// PSD cone (svec-packed): eigendecompose mat(c) = Q D Q', then apply the
// scalar shrinkage e_i = (d_i + sqrt(d_i^2 + 4μ))/2 per eigenvalue and
// repack.  Work buffers are internal; the cone dimension is inferred
// from the packed length.
inline void smoothing_psd(std::span<const FloatT> c, FloatT mu, std::span<FloatT> out,
                          DenseMatrix &workmat, DenseMatrix &workQ, EigEngine &) {
    // infer n from packed length n(n+1)/2
    size_t n = 1;
    while (triangular_number(n) < c.size()) {
        ++n;
    }
    assert(triangular_number(n) == c.size());

    workmat.resize(n, n);
    svec_to_mat(workmat, c);

    std::vector<FloatT> lambda;
    jacobi_eigen(workmat, lambda, workQ);

    // S = Q diag(e_i) Q^T with e_i = (d_i + sqrt(d_i^2 + 4μ))/2
    DenseMatrix S = DenseMatrix::zeros(n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            FloatT acc = 0.0;
            for (size_t k = 0; k < n; ++k) {
                FloatT di = lambda[k];
                FloatT ei = 0.5 * (di + std::sqrt(di * di + 4.0 * mu));
                acc += workQ(j, k) * ei * workQ(i, k);
            }
            S(j, i) = acc;
        }
    }

    // repack upper triangle into svec form
    mat_to_svec(out, S);
}

// Zero cone: passthrough (no valid barrier; keep previous point)
inline void passthrough(std::span<const FloatT> src, std::span<FloatT> out) {
    vecmath::copy_from(out, src);
}

// Apply the smoothing operator conewise across a composite cone.
// c := s* - λ z* is computed here from the previous solution;
// s0 and z0 are written to the output spans.
inline void apply(CompositeCone &cones, std::span<const FloatT> s_prev,
                  std::span<const FloatT> z_prev, FloatT mu0, FloatT lambda,
                  std::span<FloatT> s0, std::span<FloatT> z0) {
    // scratch buffers for PSD cones (lazily sized per cone)
    DenseMatrix workmat, workQ;
    EigEngine eig(0);

    const auto &ranges = cones.cone_ranges();
    for (size_t k = 0; k < cones.size(); ++k) {
        auto [f, l] = ranges[k];
        std::span<const FloatT> sp = s_prev.subspan(f, l - f);
        std::span<const FloatT> zp = z_prev.subspan(f, l - f);
        std::span<FloatT> so = s0.subspan(f, l - f);

        // c = s* - λ z*
        std::vector<FloatT> cbuf(l - f);
        for (size_t i = 0; i < cbuf.size(); ++i) {
            cbuf[i] = sp[i] - lambda * zp[i];
        }

        switch (cones[k].tag()) {
        case SupportedConeTag::ZeroCone:
            passthrough(sp, so);
            break;
        case SupportedConeTag::NonnegativeCone:
            smoothing_nn(cbuf, mu0, so);
            break;
        case SupportedConeTag::SecondOrderCone:
            smoothing_soc(cbuf, mu0, so);
            break;
        case SupportedConeTag::PSDTriangleCone:
            smoothing_psd(cbuf, mu0, so, workmat, workQ, eig);
            break;
        default:
            // nonsymmetric cones (exp/pow/genpow): passthrough —
            // the paper computes these numerically via damped Newton;
            // passthrough keeps the previous point (still a valid start)
            passthrough(sp, so);
            break;
        }

        // z0 = (s0 - c) / λ
        for (size_t i = f; i < l; ++i) {
            z0[i] = (s0[i] - (s_prev[i] - lambda * z_prev[i])) / lambda;
        }
    }
}

} // namespace clarabel::warmstart
