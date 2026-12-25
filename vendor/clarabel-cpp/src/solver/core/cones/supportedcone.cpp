// C++ port of Clarabel.rs src/solver/core/cones/supportedcone.rs
#include "clarabel/solver/cones/supportedcone.hpp"
#include "clarabel/solver/cones/individual_cones.hpp"

namespace clarabel {

ConePtr make_cone(const SupportedConeT &cone) {
    switch (cone.tag) {
    case SupportedConeTag::ZeroCone:
        return std::make_unique<ZeroCone>(cone.dim);
    case SupportedConeTag::NonnegativeCone:
        return std::make_unique<NonnegativeCone>(cone.dim);
    case SupportedConeTag::SecondOrderCone:
        return std::make_unique<SecondOrderCone>(cone.dim);
    case SupportedConeTag::PSDTriangleCone:
        return std::make_unique<PSDTriangleCone>(cone.dim);
    case SupportedConeTag::ExponentialCone:
        return std::make_unique<ExponentialCone>();
    case SupportedConeTag::PowerCone:
        return std::make_unique<PowerCone>(cone.alpha);
    case SupportedConeTag::GenPowerCone:
        return std::make_unique<GenPowerCone>(cone.genpow_alpha, cone.genpow_dim2);
    default:
        throw std::invalid_argument("cone type not yet ported");
    }
}

// rollup a subsequence of nonnegative cones or SOC/PSD singletons
std::vector<SupportedConeT>
SupportedConeT::new_collapsed(const std::vector<SupportedConeT> &cones) {
    std::vector<SupportedConeT> newcones;
    newcones.reserve(cones.size());

    size_t i = 0;
    size_t n = cones.size();
    while (i < n) {
        const SupportedConeT &cone = cones[i];
        size_t nv = cone.nvars();
        bool collapsible_start =
            cone.tag == SupportedConeTag::NonnegativeCone ||
            (cone.tag == SupportedConeTag::SecondOrderCone && cone.dim == 1) ||
            (cone.tag == SupportedConeTag::PSDTriangleCone && cone.dim == 1);

        if (nv == 0) {
            ++i;
            continue;
        }

        if (!collapsible_start) {
            newcones.push_back(cone);
            ++i;
            continue;
        }

        // collapse a run
        size_t total_dim = 0;
        while (i < n) {
            const SupportedConeT &next = cones[i];
            bool collapsible_next =
                next.tag == SupportedConeTag::NonnegativeCone ||
                (next.tag == SupportedConeTag::SecondOrderCone && next.dim == 1) ||
                (next.tag == SupportedConeTag::PSDTriangleCone && next.dim == 1);
            // skip empty cones; stop at a non-collapsible cone
            if (next.nvars() != 0 && collapsible_next) {
                total_dim += next.nvars();
            } else if (next.nvars() != 0) {
                break;
            }
            ++i;
        }
        newcones.push_back(SupportedConeT::NonnegativeConeT(total_dim));
    }

    return newcones;
}

} // namespace clarabel
