// C++ port of Clarabel.rs src/solver/implementations/default/problemdata.rs
#pragma once

#include "clarabel/algebra/csc_matrix.hpp"
#include "clarabel/solver/cones/supportedcone.hpp"
#include "clarabel/solver/implementations/default/equilibration.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

#include <memory>
#include <optional>

namespace clarabel {

class Presolver;
class ChordalInfo;
class CompositeCone;

// Data type for the default problem format:
//   min  1/2 x'Px + q'x
//   s.t. Ax + s = b, s ∈ K
struct DefaultProblemData {
    CscMatrix P;                       // objective quadratic term (triu)
    std::vector<FloatT> q;             // objective linear term
    CscMatrix A;                       // constraint matrix
    std::vector<FloatT> b;             // constraint rhs
    std::vector<SupportedConeT> cones; // cones in the problem
    size_t n = 0;                      // number of variables
    size_t m = 0;                      // number of constraints
    DefaultEquilibrationData equilibration;

    // unscaled inf norms of linear terms.  Cleared during data
    // updating to allow for multiple updates, then recalculated
    // during solve if needed
    std::optional<FloatT> normq;
    std::optional<FloatT> normb;

    std::unique_ptr<Presolver> presolver;
    size_t dropped_zeros = 0; // number of eliminated structural zeros

    std::unique_ptr<ChordalInfo> chordal_info;

    DefaultProblemData(const CscMatrix &P, std::span<const FloatT> q, const CscMatrix &A,
                       std::span<const FloatT> b, const std::vector<SupportedConeT> &cones,
                       const DefaultSettings &settings);
    ~DefaultProblemData();
    DefaultProblemData(DefaultProblemData &&) noexcept;
    DefaultProblemData &operator=(DefaultProblemData &&) noexcept;
    DefaultProblemData(const DefaultProblemData &) = delete;

    FloatT get_normq();
    FloatT get_normb();
    void clear_normq() { normq = std::nullopt; }
    void clear_normb() { normb = std::nullopt; }

    // data updating not supported following presolve reduction
    bool is_presolved() const { return presolver != nullptr; }
    // data updating not supported if structural zeros eliminated
    bool is_dropped_zeros() const { return dropped_zeros != 0; }
    bool is_chordal_decomposed() const { return chordal_info != nullptr; }

    // Ruiz equilibration (ProblemData::equilibrate)
    void equilibrate(const CompositeCone &cones, const DefaultSettings &settings);
};

// presolve: returns nullptr if disabled or no reduction
std::unique_ptr<Presolver> try_presolver(const CscMatrix &A, std::span<const FloatT> b,
                                         const std::vector<SupportedConeT> &cones,
                                         const DefaultSettings &settings);

// chordal decomposition: returns nullptr if disabled or no decomp
std::unique_ptr<ChordalInfo> try_chordal_info(const CscMatrix &A, std::span<const FloatT> b,
                                              const std::vector<SupportedConeT> &cones,
                                              const DefaultSettings &settings);

} // namespace clarabel
