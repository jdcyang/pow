// C++ port of Clarabel.rs src/solver/implementations/default/residuals.rs
#include "clarabel/solver/implementations/default/residuals.hpp"
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/variables.hpp"

namespace clarabel {

void DefaultResiduals::update(const DefaultVariables &variables, const DefaultProblemData &data) {
    // various products used multiple times
    FloatT qx = vecmath::dot(data.q, variables.x);
    FloatT bz = vecmath::dot(data.b, variables.z);
    FloatT sz = vecmath::dot(variables.s, variables.z);

    // Px = P*x, P treated as symmetric (stored triu)
    data.P.symv(MatrixTriangle::Triu, Px, variables.x, 1.0, 0.0);

    FloatT xPx = vecmath::dot(variables.x, std::span<const FloatT>(Px));

    // partial residual calc so we can check primal/dual
    // infeasibility conditions

    // rx_inf = -A'*z
    data.A.gemv_T(rx_inf, variables.z, -1.0, 0.0);

    // rz_inf = A*x + s
    vecmath::copy_from(rz_inf, std::span<const FloatT>(variables.s));
    data.A.gemv(rz_inf, variables.x, 1.0, 1.0);

    // complete the residuals
    // rx = rx_inf - Px - qτ
    vecmath::waxpby(rx, -1.0, std::span<const FloatT>(Px), -variables.tau,
                    std::span<const FloatT>(data.q));
    vecmath::axpby(rx, 1.0, std::span<const FloatT>(rx_inf), 1.0);

    // rz = rz_inf - bτ
    vecmath::waxpby(rz, 1.0, std::span<const FloatT>(rz_inf), -variables.tau,
                    std::span<const FloatT>(data.b));

    // rτ = qx + bz + κ + xPx/τ
    rtau = qx + bz + variables.kappa + xPx / variables.tau;

    // save local versions
    dot_qx = qx;
    dot_bz = bz;
    dot_sz = sz;
    dot_xPx = xPx;
}

} // namespace clarabel
