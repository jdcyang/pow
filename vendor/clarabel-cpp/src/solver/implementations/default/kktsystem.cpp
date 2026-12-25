// C++ port of Clarabel.rs src/solver/implementations/default/kktsystem.rs
#include "clarabel/solver/implementations/default/kktsystem.hpp"

#include "clarabel/solver/cones/compositecone.hpp"
#include "clarabel/solver/core/kktsolvers/quasidef.hpp"
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

#include <algorithm>
#include <stdexcept>

namespace clarabel {

DefaultKKTSystem::DefaultKKTSystem(const DefaultProblemData &data, const CompositeCone &cones,
                                   const DefaultSettings &settings) {
    size_t m = data.m;
    size_t n = data.n;

    // here we allow scope for different KKT solvers, e.g.
    // direct vs indirect, different QR based direct methods
    // etc.   For now, we only have direct / LDL based
    if (!settings.direct_kkt_solver) {
        throw std::logic_error("Indirect and other solve strategies not yet supported.");
    }
    kktsolver = std::make_unique<DirectLDLKKTSolver>(data.P, data.A, cones, m, n, settings);

    // the LHS constant part of the reduced solve
    x1.assign(n, 0.0);
    z1.assign(m, 0.0);

    // the LHS for other solves
    x2.assign(n, 0.0);
    z2.assign(m, 0.0);

    // workspace compatible with (x,z)
    workx.assign(n, 0.0);
    workz.assign(m, 0.0);

    // additional conic workspace vector compatible with s and z
    work_conic.assign(m, 0.0);
}

DefaultKKTSystem::~DefaultKKTSystem() = default;
DefaultKKTSystem::DefaultKKTSystem(DefaultKKTSystem &&) noexcept = default;
DefaultKKTSystem &DefaultKKTSystem::operator=(DefaultKKTSystem &&) noexcept = default;

LinearSolverInfo DefaultKKTSystem::linear_solver_info() const {
    return kktsolver->linear_solver_info();
}

bool DefaultKKTSystem::update(const DefaultProblemData &data, const CompositeCone &cones,
                              const DefaultSettings &settings) {
    // update the linear solver with new cones
    bool is_success = kktsolver->update(cones, settings);

    if (!is_success) {
        return is_success;
    }

    // calculate KKT solution for constant terms
    return solve_constant_rhs(data, settings);
}

bool DefaultKKTSystem::solve(DefaultVariables &lhs, const DefaultVariables &rhs,
                             const DefaultProblemData &data, const DefaultVariables &variables,
                             CompositeCone &cones, StepDirection step_direction,
                             const DefaultSettings &settings) {
    // solve for (x1,z1)
    // -----------
    vecmath::copy_from(workx, rhs.x);

    // compute the vector c in the step equation HₛΔz + Δs = -c,
    // with shortcut in affine case
    std::span<FloatT> ds_const_term(work_conic);

    if (step_direction == StepDirection::Affine) {
        vecmath::copy_from(ds_const_term, variables.s);
    } else {
        cones.ds_from_dz_offset(ds_const_term, rhs.s, lhs.z, variables.z);
    }

    vecmath::waxpby(workz, 1.0, std::span<const FloatT>(ds_const_term), -1.0, rhs.z);

    // ---------------------------------------------------
    // this solves the variable part of reduced KKT system
    kktsolver->setrhs(workx, workz);
    bool is_success = kktsolver->solve(std::span<FloatT>(x1), std::span<FloatT>(z1), settings);
    if (!is_success) {
        return false;
    }

    // solve for Δτ.
    // -----------
    // Numerator first
    std::span<FloatT> xi(workx);
    vecmath::axpby(xi, 1.0 / variables.tau, variables.x, 0.0);

    FloatT two = 2.0;
    FloatT tau_num = rhs.tau - rhs.kappa / variables.tau + vecmath::dot(data.q, x1) +
                     vecmath::dot(data.b, z1) +
                     two * data.P.quad_form(MatrixTriangle::Triu, xi, x1);

    // offset ξ for the quadratic form in the denominator
    std::span<FloatT> xi_minus_x2 = xi; // alias to ξ, same as workx
    vecmath::axpby(xi_minus_x2, -1.0, x2, 1.0);

    FloatT tau_den =
        variables.kappa / variables.tau - vecmath::dot(data.q, x2) - vecmath::dot(data.b, z2);
    tau_den += data.P.quad_form(MatrixTriangle::Triu, xi_minus_x2, xi_minus_x2) -
               data.P.quad_form(MatrixTriangle::Triu, x2, x2);

    // solve for (Δx,Δz)
    // -----------
    lhs.tau = tau_num / tau_den;
    vecmath::waxpby(lhs.x, 1.0, x1, lhs.tau, x2);
    vecmath::waxpby(lhs.z, 1.0, z1, lhs.tau, z2);

    // solve for Δs
    // -------------
    //  compute the linear term HₛΔz, where Hs = WᵀW for symmetric
    //  cones and Hs = μH(z) for asymmetric cones
    cones.mul_Hs(lhs.s, lhs.z, workz);
    vecmath::axpby(lhs.s, -1.0, std::span<const FloatT>(ds_const_term),
                   -1.0); // lhs.s = -(lhs.s+Δs_const_term);

    // solve for Δκ
    // --------------
    lhs.kappa = -(rhs.kappa + variables.kappa * lhs.tau) / variables.tau;

    // we don't check the validity of anything
    // after the KKT solve, so just return is_success
    // without further validation
    return is_success;
}

bool DefaultKKTSystem::solve_initial_point(DefaultVariables &variables,
                                           const DefaultProblemData &data,
                                           const DefaultSettings &settings) {
    bool is_success;

    if (data.P.nnz() == 0) {
        // LP initialization
        // solve with [0;b] as a RHS to get (x,-s) initializers
        // zero out any sparse cone variables at end
        std::fill(workx.begin(), workx.end(), 0.0);
        vecmath::copy_from(workz, data.b);
        kktsolver->setrhs(workx, workz);
        is_success =
            kktsolver->solve(std::span<FloatT>(variables.x), std::span<FloatT>(variables.s),
                             settings);
        vecmath::negate(variables.s);

        if (!is_success) {
            return is_success;
        }

        // solve with [-q;0] as a RHS to get z initializer
        // zero out any sparse cone variables at end
        vecmath::axpby(workx, -1.0, data.q, 0.0);
        std::fill(workz.begin(), workz.end(), 0.0);

        kktsolver->setrhs(workx, workz);
        is_success = kktsolver->solve(std::nullopt, std::span<FloatT>(variables.z), settings);
    } else {
        // QP initialization
        vecmath::scalarop_from(workx, [](FloatT q) { return -q; },
                               std::span<const FloatT>(data.q));
        vecmath::copy_from(workz, data.b);
        kktsolver->setrhs(workx, workz);
        is_success =
            kktsolver->solve(std::span<FloatT>(variables.x), std::span<FloatT>(variables.z),
                             settings);
        vecmath::scalarop_from(variables.s, [](FloatT z) { return -z; },
                               std::span<const FloatT>(variables.z));
    }
    return is_success;
}

bool DefaultKKTSystem::solve_constant_rhs(const DefaultProblemData &data,
                                          const DefaultSettings &settings) {
    vecmath::axpby(workx, -1.0, data.q, 0.0); // workx = -q
    kktsolver->setrhs(workx, data.b);
    return kktsolver->solve(std::span<FloatT>(x2), std::span<FloatT>(z2), settings);
}

void DefaultKKTSystem::update_P(const CscMatrix &P) { kktsolver->update_P(P); }

void DefaultKKTSystem::update_A(const CscMatrix &A) { kktsolver->update_A(A); }

} // namespace clarabel
