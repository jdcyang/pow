// C++ port of Clarabel.rs src/solver/chordal/sparsity_pattern.rs
#include "clarabel/solver/chordal/sparsity_pattern.hpp"
#include "clarabel/solver/chordal/merge.hpp"

#include <stdexcept>

namespace clarabel {

SparsityPattern::SparsityPattern(const CscMatrix &L, std::vector<size_t> ordering_,
                                 size_t orig_index_, const std::string &merge_method)
    : ordering(std::move(ordering_)), orig_index(orig_index_) {
    sntree = SuperNodeTree(L);

    // clique merging only if more than one clique present
    if (sntree.n_cliques > 1) {
        if (merge_method == "none") {
            NoMergeStrategy strategy;
            strategy.merge_cliques(sntree);
        } else if (merge_method == "parent_child") {
            ParentChildMergeStrategy strategy;
            strategy.merge_cliques(sntree);
        } else if (merge_method == "clique_graph") {
            CliqueGraphMergeStrategy strategy;
            strategy.merge_cliques(sntree);
        } else {
            throw std::invalid_argument("Unrecognized merge strategy");
        }
    }

    // reorder vertices in supernodes to have consecutive order
    // necessary for equal column structure for psd completion
    sntree.reorder_snode_consecutively(ordering);

    // for each clique determine the number of entries of the block
    // represented by that clique
    sntree.calculate_block_dimensions();
}

} // namespace clarabel
