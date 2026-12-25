// C++ port of Clarabel.rs src/solver/chordal/sparsity_pattern.rs
#pragma once

#include "clarabel/solver/chordal/supernode_tree.hpp"

#include <string>

namespace clarabel {

// Struct to hold clique and sparsity data for a constraint
struct SparsityPattern {
    SuperNodeTree sntree;
    std::vector<size_t> ordering;
    size_t orig_index = 0; // original index of the cone being decomposed

    SparsityPattern() = default;
    SparsityPattern(const CscMatrix &L, std::vector<size_t> ordering, size_t orig_index,
                    const std::string &merge_method);
};

} // namespace clarabel
