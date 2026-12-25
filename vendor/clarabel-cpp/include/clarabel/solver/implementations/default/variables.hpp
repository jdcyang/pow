// C++ port of Clarabel.rs src/solver/implementations/default/variables.rs
#pragma once

#include "clarabel/algebra/vecmath.hpp"
#include "clarabel/solver/cones/cone.hpp"

#include <vector>

namespace clarabel {

struct DefaultProblemData;
struct DefaultResiduals;
struct DefaultSettings;
class CompositeCone;

// step direction marker
enum class StepDirection { Affine, Combined };

// Variables type for the default problem format
struct DefaultVariables {
    // scaled primal variables
    std::vector<FloatT> x;
    // slack variables
    std::vector<FloatT> s;
    // scaled dual variables
    std::vector<FloatT> z;
    // homogenization scalar τ
    FloatT tau = 1.0;
    // homogenization scalar κ
    FloatT kappa = 1.0;

    DefaultVariables() = default;
    DefaultVariables(size_t n, size_t m) : x(n, 0.0), s(m, 0.0), z(m, 0.0) {}

    // compute the scaled duality gap
    FloatT calc_mu(const DefaultResiduals &residuals, const CompositeCone &cones) const;

    // compute the KKT RHS for a pure Newton step
    void affine_step_rhs(const DefaultResiduals &residuals, const DefaultVariables &variables,
                         const CompositeCone &cones);

    // compute the KKT RHS for an interior point centering step
    void combined_step_rhs(const DefaultResiduals &residuals, const DefaultVariables &variables,
                           CompositeCone &cones, DefaultVariables &step, FloatT sigma, FloatT mu,
                           FloatT m);

    // maximum step length possible in the given step direction
    // without violating a cone boundary
    FloatT calc_step_length(const DefaultVariables &step, CompositeCone &cones,
                            const DefaultSettings &settings, StepDirection step_direction) const;

    // update the variables in the given step direction, scaled by α
    void add_step(const DefaultVariables &step, FloatT alpha);

    // bring the variables into the interior of the cone constraints
    void symmetric_initialization(CompositeCone &cones);

    // initialize all conic variables to unit values
    void unit_initialization(CompositeCone &cones);

    void copy_from(const DefaultVariables &src);

    // apply NT scaling to a collection of cones
    bool scale_cones(CompositeCone &cones, FloatT mu, ScalingStrategy scaling_strategy) const;

    // compute the barrier function
    FloatT barrier(const DefaultVariables &step, FloatT alpha, CompositeCone &cones) const;

    // rescale variables, e.g. to renormalize iterates in a homogeneous embedding
    void rescale();

    // undo equilibration scaling (used in solution post processing)
    void unscale(const DefaultProblemData &data, bool is_infeasible);

    std::pair<size_t, size_t> dims() const { return {x.size(), s.size()}; }
};

} // namespace clarabel
