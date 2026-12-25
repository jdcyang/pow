// C++ port of Clarabel.rs src/solver/implementations/default/solution.rs
#include "clarabel/solver/implementations/default/solution.hpp"
#include "clarabel/solver/chordal/chordal_info.hpp"
#include "clarabel/solver/implementations/default/info.hpp"
#include "clarabel/solver/implementations/default/presolver.hpp"
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/variables.hpp"

namespace clarabel {

void DefaultSolution::post_process(DefaultProblemData &data, DefaultVariables &variables,
                                   const DefaultInfo &info, const DefaultSettings &settings) {
    status = info.status;
    bool infeas = is_infeasible(info.status);

    if (infeas) {
        obj_val = std::numeric_limits<FloatT>::quiet_NaN();
        obj_val_dual = std::numeric_limits<FloatT>::quiet_NaN();
    } else {
        obj_val = info.cost_primal;
        obj_val_dual = info.cost_dual;
    }

    iterations = info.iterations;
    r_prim = info.res_primal;
    r_dual = info.res_dual;

    // unscale the variables to get a solution
    // to the internal problem as we solved it
    variables.unscale(data, infeas);

    // unwind the chordal decomp and presolve, in the
    // reverse of the order in which they were applied
    DefaultVariables tmpvars;
    const DefaultVariables *vars = &variables;
    if (data.chordal_info) {
        tmpvars = data.chordal_info->decomp_reverse(variables, data.cones, settings);
        vars = &tmpvars;
    }

    if (data.presolver) {
        data.presolver->reverse_presolve(*this, *vars);
    } else {
        vecmath::copy_from(x, std::span<const FloatT>(vars->x));
        vecmath::copy_from(z, std::span<const FloatT>(vars->z));
        vecmath::copy_from(s, std::span<const FloatT>(vars->s));
    }
}

void DefaultSolution::finalize(const DefaultInfo &info) { solve_time = info.solve_time; }

} // namespace clarabel
