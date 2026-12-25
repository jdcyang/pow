// C++ port of Clarabel.rs src/solver/implementations/default/solution.rs
#pragma once

#include "clarabel/algebra/vecmath.hpp"
#include "clarabel/solver/statuscodes.hpp"

#include <cstdint>
#include <limits>
#include <vector>

namespace clarabel {

struct DefaultProblemData;
struct DefaultVariables;
struct DefaultInfo;
struct DefaultSettings;

// Solution type for the default problem format
struct DefaultSolution {
    // primal solution
    std::vector<FloatT> x;
    // dual solution (in dual cone)
    std::vector<FloatT> z;
    // vector of slacks (in primal cone)
    std::vector<FloatT> s;
    // final solver status
    SolverStatus status = SolverStatus::Unsolved;
    // primal objective value
    FloatT obj_val = std::numeric_limits<FloatT>::quiet_NaN();
    // dual objective value
    FloatT obj_val_dual = std::numeric_limits<FloatT>::quiet_NaN();
    // solve time in seconds
    double solve_time = 0.0;
    // number of iterations
    uint32_t iterations = 0;
    // primal residual
    FloatT r_prim = std::numeric_limits<FloatT>::quiet_NaN();
    // dual residual
    FloatT r_dual = std::numeric_limits<FloatT>::quiet_NaN();

    DefaultSolution() = default;
    DefaultSolution(size_t n, size_t m) : x(n, 0.0), z(m, 0.0), s(m, 0.0) {}

    // compute solution from the Variables at solver termination
    void post_process(DefaultProblemData &data, DefaultVariables &variables,
                      const DefaultInfo &info, const DefaultSettings &settings);

    void finalize(const DefaultInfo &info);
};

} // namespace clarabel
