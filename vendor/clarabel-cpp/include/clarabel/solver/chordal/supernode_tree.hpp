// C++ port of Clarabel.rs src/solver/chordal/supernode_tree.rs
#pragma once

#include "clarabel/algebra/csc_matrix.hpp"
#include "clarabel/solver/chordal/vertex_set.hpp"

#include <limits>
#include <optional>
#include <vector>

namespace clarabel {

// this value used to mark root nodes, i.e. ones with no parent
constexpr size_t NO_PARENT = std::numeric_limits<size_t>::max();
// when cliques are merged, their vertices are marked thusly
constexpr size_t INACTIVE_NODE = std::numeric_limits<size_t>::max() - 1;

// A structure to represent and analyse the sparsity pattern of an LDL
// factor matrix L.
struct SuperNodeTree {
    // vertices of supernodes stored in one array (also called residuals)
    std::vector<VertexSet> snode;
    // post order of supernodal elimination tree
    std::vector<size_t> snode_post;
    // parent of each supernode
    std::vector<size_t> snode_parent;
    // children of each supernode
    std::vector<VertexSet> snode_children;
    // post ordering of the vertices in elim tree σ(j) = v
    std::vector<size_t> post;
    // vertices of clique separators
    std::vector<VertexSet> separators;

    // sizes of submatrices defined by each clique, sorted by post-ordering.
    // Only populated after a post-merging call to calculate_block_dimensions()
    std::optional<std::vector<size_t>> nblk;

    // number of nonempty supernodes / cliques in tree
    size_t n_cliques = 0;

    SuperNodeTree() = default;
    explicit SuperNodeTree(const CscMatrix &L);

    size_t get_post_order(size_t i) const { return snode_post[i]; }
    const VertexSet &get_snode(size_t i) const { return snode[snode_post[i]]; }
    const VertexSet &get_separators(size_t i) const { return separators[snode_post[i]]; }
    size_t get_clique_parent(size_t clique_index) const {
        return snode_parent[snode_post[clique_index]];
    }

    // the block sizes are stored in post order; should only be called
    // after block sizes are populated
    size_t get_nblk(size_t i) const { return (*nblk)[i]; }
    size_t get_overlap(size_t i) const { return separators[snode_post[i]].len(); }

    VertexSet get_clique(size_t i) const {
        size_t c = snode_post[i];
        return vertex_set_union(snode[c], separators[c]);
    }

    std::pair<size_t, size_t> get_decomposed_dim_and_overlaps() const;

    // Reorder the vertices in each supernode (and separator) to have
    // consecutive order, needed for equal column structure in the psd
    // completion of the dual variable.  Also modifies `ordering`, which maps
    // the vertices in the tree back to the actual locations in the original
    // (not reordered) data.
    void reorder_snode_consecutively(std::vector<size_t> &ordering);

    void calculate_block_dimensions();
};

// post ordering of a tree given parent and children structures.
// `post` is resized to `nc` entries (truncated if nc < parent.size()).
void post_order(std::vector<size_t> &post, const std::vector<size_t> &parent,
                std::vector<VertexSet> &children, size_t nc);

} // namespace clarabel
