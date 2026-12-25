// C++ port of Clarabel.rs src/solver/chordal/supernode_tree.rs
#include "clarabel/solver/chordal/supernode_tree.hpp"

#include <algorithm>
#include <cassert>
#include <numeric>

namespace clarabel {

// -------------------------
// internal utilities (file-local, mirroring supernode_tree.rs)

static size_t find_parent_direct(const CscMatrix &L, size_t v) {
    if (v == L.nrows() - 1) {
        return NO_PARENT;
    }
    return L.rowval[L.colptr[v]];
}

static std::vector<size_t> parent_from_L(const CscMatrix &L) {
    std::vector<size_t> parent(L.ncols());
    for (size_t i = 0; i < parent.size(); ++i) {
        parent[i] = find_parent_direct(L, i);
    }
    return parent;
}

// higher-order neighbors of v: row indices of column v of L
static std::pair<const size_t *, size_t> find_higher_order_neighbors(const CscMatrix &L, size_t v) {
    const size_t *begin = L.rowval.data() + L.colptr[v];
    return {begin, L.colptr[v + 1] - L.colptr[v]};
}

static std::vector<VertexSet> find_separators(const CscMatrix &L,
                                              const std::vector<VertexSet> &snode) {
    std::vector<VertexSet> separators = new_vertex_sets(snode.size());

    for (size_t idx = 0; idx < snode.size(); ++idx) {
        const VertexSet &sn = snode[idx];
        VertexSet &sep = separators[idx];
        size_t vrep = *std::min_element(sn.begin(), sn.end());
        auto [adjplus, nadj] = find_higher_order_neighbors(L, vrep);
        for (size_t k = 0; k < nadj; ++k) {
            size_t neighbor = adjplus[k];
            if (!sn.contains(neighbor)) {
                sep.insert(neighbor);
            }
        }
    }
    return separators;
}

static std::vector<size_t> higher_degree(const CscMatrix &L) {
    std::vector<size_t> degree(L.ncols(), 0);
    for (size_t v = 0; v + 1 < L.ncols(); ++v) {
        degree[v] = L.colptr[v + 1] - L.colptr[v];
    }
    return degree;
}

static std::vector<VertexSet> children_from_parent(const std::vector<size_t> &parent) {
    std::vector<VertexSet> children = new_vertex_sets(parent.size());
    for (size_t i = 0; i < parent.size(); ++i) {
        if (parent[i] != NO_PARENT) {
            children[parent[i]].insert(i);
        }
    }
    return children;
}

void post_order(std::vector<size_t> &post, const std::vector<size_t> &parent,
                std::vector<VertexSet> &children, size_t nc) {
    std::vector<size_t> order(parent.size(), nc + 1);

    // there should always be a root
    auto root_it = std::find(parent.begin(), parent.end(), NO_PARENT);
    assert(root_it != parent.end());

    std::vector<size_t> stack;
    stack.reserve(parent.size());
    stack.push_back(static_cast<size_t>(root_it - parent.begin()));

    post.resize(parent.size());
    std::iota(post.begin(), post.end(), size_t{0});

    size_t i = nc;

    while (!stack.empty()) {
        size_t v = stack.back();
        stack.pop_back();
        order[v] = i;
        i -= 1;

        // children sorted for consistency with the COSMO implementation
        children[v].sort();
        for (size_t c : children[v]) {
            stack.push_back(c);
        }
    }

    std::stable_sort(post.begin(), post.end(),
                     [&](size_t x, size_t y) { return order[x] < order[y]; });

    if (nc != parent.size()) {
        post.resize(nc);
    }
}

static std::pair<std::vector<size_t>, std::vector<ptrdiff_t>>
pothen_sun(const std::vector<size_t> &parent, const std::vector<size_t> &post,
           const std::vector<size_t> &degree) {
    size_t n = parent.size();

    // if snode_index[v] < 0 then v is a rep vertex, otherwise v ∈ supernode[snode_index[v]]
    std::vector<ptrdiff_t> snode_index(n, -1);
    std::vector<size_t> snode_parent(n, NO_PARENT);

    std::vector<VertexSet> children = new_vertex_sets(n);

    // find the root
    size_t root_index =
        static_cast<size_t>(std::find(parent.begin(), parent.end(), NO_PARENT) - parent.begin());

    // go through parents of vertices in post_order
    for (size_t v : post) {
        if (parent[v] == NO_PARENT) {
            children[root_index].insert(v);
        } else {
            children[parent[v]].insert(v);
        }

        // parent is not the root.
        if (parent[v] != NO_PARENT) {
            if (degree[v] - 1 == degree[parent[v]] && snode_index[parent[v]] == -1) {
                // Case A: v is a representative vertex
                if (snode_index[v] < 0) {
                    snode_index[parent[v]] = static_cast<ptrdiff_t>(v);
                    snode_index[v] -= 1;
                }
                // Case B: v is not representative vertex, add to sn_ind[v] instead
                else {
                    snode_index[parent[v]] = snode_index[v];
                    snode_index[static_cast<size_t>(snode_index[v])] -= 1;
                }
            } else if (snode_index[v] < 0) {
                snode_parent[v] = v;
            } else {
                snode_parent[static_cast<size_t>(snode_index[v])] =
                    static_cast<size_t>(snode_index[v]);
            }
        }

        // k: rep vertex of the snd that v belongs to
        ptrdiff_t k = (snode_index[v] < 0) ? static_cast<ptrdiff_t>(v) : snode_index[v];

        // loop over v's children
        const VertexSet &v_children = children[v];
        if (!v_children.empty()) {
            for (size_t w : v_children) {
                size_t l = (snode_index[w] < 0) ? w : static_cast<size_t>(snode_index[w]);
                if (l != static_cast<size_t>(k)) {
                    snode_parent[l] = static_cast<size_t>(k);
                }
            }
        }
    } // loop over vertices

    // representative vertices
    std::vector<size_t> repr_vertex;
    for (size_t i = 0; i < n; ++i) {
        if (snode_index[i] < 0) {
            repr_vertex.push_back(i);
        }
    }

    // vertices that are the parent of representative vertices
    std::vector<size_t> repr_parent;
    repr_parent.reserve(repr_vertex.size());
    for (size_t i : repr_vertex) {
        repr_parent.push_back(snode_parent[i]);
    }

    // resize and reset snode_parent to take into account that all
    // non-representative arrays are removed from the parent structure
    snode_parent.assign(repr_vertex.size(), NO_PARENT);

    for (size_t i = 0; i < repr_parent.size(); ++i) {
        auto rpidx = std::find(repr_vertex.begin(), repr_vertex.end(), repr_parent[i]);
        if (rpidx != repr_vertex.end()) {
            snode_parent[i] = static_cast<size_t>(rpidx - repr_vertex.begin());
        } else {
            snode_parent[i] = NO_PARENT;
        }
    }

    return {snode_parent, snode_index};
}

static std::pair<std::vector<VertexSet>, std::vector<size_t>>
find_supernodes(const std::vector<size_t> &parent, const std::vector<size_t> &post,
                const std::vector<size_t> &degree) {
    std::vector<VertexSet> snode = new_vertex_sets(parent.size());

    auto [snode_parent, snode_index] = pothen_sun(parent, post, degree);

    for (size_t i = 0; i < snode_index.size(); ++i) {
        if (snode_index[i] < 0) {
            snode[i].insert(i);
        } else {
            snode[static_cast<size_t>(snode_index[i])].insert(i);
        }
    }

    // retain nonempty supernodes
    std::vector<VertexSet> nonempty;
    nonempty.reserve(snode.size());
    for (auto &s : snode) {
        if (!s.empty()) {
            nonempty.push_back(std::move(s));
        }
    }
    return {nonempty, snode_parent};
}

// -------------------------
// SuperNodeTree

SuperNodeTree::SuperNodeTree(const CscMatrix &L) {
    std::vector<size_t> parent = parent_from_L(L);
    std::vector<VertexSet> children = children_from_parent(parent);
    post.assign(parent.size(), 0);
    post_order(post, parent, children, parent.size());

    std::vector<size_t> degree = higher_degree(L);
    auto [sn, sn_parent] = find_supernodes(parent, post, degree);
    snode = std::move(sn);
    snode_parent = std::move(sn_parent);

    snode_children = children_from_parent(snode_parent);
    snode_post.assign(snode_parent.size(), 0);
    post_order(snode_post, snode_parent, snode_children, snode_parent.size());

    // separators are found in all cases here (unlike COSMO which defers until
    // after merging for the clique graph case).  They are later modified in
    // the clique-graph merge case in the call to split_cliques.
    separators = find_separators(L, snode);

    // nblk will be allocated to the length of the *post-merging* supernode
    // count in calculate_block_dimensions()
    nblk = std::nullopt;

    // number of cliques / nonempty supernodes.  decrements as supernodes merge
    n_cliques = snode.size();
}

std::pair<size_t, size_t> SuperNodeTree::get_decomposed_dim_and_overlaps() const {
    size_t dim = 0;
    size_t overlaps = 0;
    for (size_t i = 0; i < n_cliques; ++i) {
        dim += triangular_number(get_nblk(i));
        overlaps += triangular_number(get_overlap(i));
    }
    return {dim, overlaps};
}

void SuperNodeTree::reorder_snode_consecutively(std::vector<size_t> &ordering) {
    // determine permutation vector p and permute the vertices in each snode
    std::vector<size_t> p(post.size(), 0);

    size_t k = 0;
    for (size_t i : snode_post) {
        VertexSet &sn = snode[i];
        size_t n = sn.len();
        size_t j = 0;
        for (size_t v : sn) {
            p[j + k] = v;
            ++j;
        }
        std::sort(p.begin() + static_cast<ptrdiff_t>(k), p.begin() + static_cast<ptrdiff_t>(k + n));

        // assign k..(k+n) to the set snode, dropping the previous values
        sn.clear();
        for (size_t x = k; x < k + n; ++x) {
            sn.insert(x);
        }

        k += n;
    }

    // permute the separators as well
    std::vector<size_t> p_inv = invperm(p);

    for (VertexSet &sp : separators) {
        // use a scratch buffer before flushing the separator set and
        // repopulating (Rust reuses p here; the result is the same)
        std::vector<size_t> tmp(sp.len());
        size_t idx = 0;
        for (size_t x : sp) {
            tmp[idx] = p_inv[x];
            ++idx;
        }
        sp.clear();
        for (size_t v : tmp) {
            sp.insert(v);
        }
    }

    // ipermute using p_inv rather than permute using p
    std::vector<size_t> tmp_ordering = ordering; // allocate a copy
    ipermute(ordering, tmp_ordering, p_inv);
}

void SuperNodeTree::calculate_block_dimensions() {
    size_t n = n_cliques;
    std::vector<size_t> nblk_new(n, 0);

    for (size_t i = 0; i < n; ++i) {
        size_t c = snode_post[i];
        nblk_new[i] = separators[c].len() + snode[c].len();
    }
    nblk = std::move(nblk_new);
}

} // namespace clarabel
