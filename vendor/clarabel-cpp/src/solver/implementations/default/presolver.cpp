// C++ port of Clarabel.rs src/solver/implementations/default/presolver.rs
#include "clarabel/solver/implementations/default/presolver.hpp"
#include "clarabel/solver/implementations/default/solution.hpp"
#include "clarabel/solver/implementations/default/variables.hpp"

namespace clarabel {

static std::pair<std::optional<PresolverRowReductionIndex>, size_t>
make_reduction_map(const std::vector<SupportedConeT> &cones, std::span<const FloatT> b,
                   FloatT infbound) {
    // assume we keep everything initially
    std::vector<bool> keep_logical(b.size(), true);
    size_t mreduced = b.size();

    // only try to reduce nn cones.  Make a slight contraction
    // so that we are firmly "less than" here
    infbound = (1.0 - std::numeric_limits<FloatT>::epsilon() * 10.0) * infbound;

    // we loop through b and remove any entries that are both
    // infinite and in a nonnegative cone
    size_t idx = 0; // index into the b vector

    for (const auto &cone : cones) {
        size_t numel_cone = cone.nvars();

        if (cone.tag == SupportedConeTag::NonnegativeCone) {
            for (size_t k = 0; k < numel_cone; ++k) {
                if (b[idx] > infbound) {
                    keep_logical[idx] = false;
                    mreduced -= 1;
                }
                ++idx;
            }
        } else {
            // skip this cone
            idx += numel_cone;
        }
    }

    if (mreduced < b.size()) {
        return {PresolverRowReductionIndex{std::move(keep_logical)}, mreduced};
    }
    return {std::nullopt, mreduced};
}

Presolver::Presolver(const CscMatrix &, std::span<const FloatT> b,
                     const std::vector<SupportedConeT> &cones, const DefaultSettings &)
    : init_cones(cones), mfull(b.size()) {
    infbound = get_infinity();
    auto [map, mred] = make_reduction_map(cones, b, static_cast<FloatT>(infbound));
    reduce_map = std::move(map);
    mreduced = mred;
}

std::pair<CscMatrix, std::vector<FloatT>> Presolver::reduce_A_b(const CscMatrix &A,
                                                                std::span<const FloatT> b) const {
    const auto &map = *reduce_map;
    CscMatrix Ared = A.select_rows(map.keep_logical);
    std::vector<FloatT> bred = vecmath::select(b, map.keep_logical);
    return {std::move(Ared), std::move(bred)};
}

std::vector<SupportedConeT>
Presolver::reduce_cones(const std::vector<SupportedConeT> &cones) const {
    const auto &map = *reduce_map;

    // assume that we will end up with the same number of cones,
    // despite small possibility that some will be eliminated
    std::vector<SupportedConeT> cones_new;
    cones_new.reserve(cones.size());

    auto keep_iter = map.keep_logical.begin();

    for (const auto &cone : cones) {
        size_t numel_cone = cone.nvars();

        if (cone.tag == SupportedConeTag::NonnegativeCone) {
            size_t nkeep = 0;
            for (size_t k = 0; k < numel_cone; ++k, ++keep_iter) {
                if (*keep_iter) {
                    ++nkeep;
                }
            }
            if (nkeep > 0) {
                cones_new.push_back(SupportedConeT::NonnegativeConeT(nkeep));
            }
        } else {
            // skip this cone
            keep_iter += static_cast<ptrdiff_t>(numel_cone);
            cones_new.push_back(cone);
        }
    }

    return cones_new;
}

std::tuple<CscMatrix, std::vector<FloatT>, std::vector<SupportedConeT>>
Presolver::presolve(const CscMatrix &A, std::span<const FloatT> b,
                    const std::vector<SupportedConeT> &cones) const {
    auto [A_new, b_new] = reduce_A_b(A, b);
    auto cones_new = reduce_cones(cones);
    return {std::move(A_new), std::move(b_new), std::move(cones_new)};
}

void Presolver::reverse_presolve(DefaultSolution &solution,
                                 const DefaultVariables &variables) const {
    vecmath::copy_from(solution.x, std::span<const FloatT>(variables.x));

    const auto &map = *reduce_map;
    size_t ctr = 0;

    for (size_t idx = 0; idx < map.keep_logical.size(); ++idx) {
        if (map.keep_logical[idx]) {
            solution.s[idx] = variables.s[ctr];
            solution.z[idx] = variables.z[ctr];
            ++ctr;
        } else {
            solution.s[idx] = static_cast<FloatT>(infbound);
            solution.z[idx] = 0.0;
        }
    }
}

} // namespace clarabel
