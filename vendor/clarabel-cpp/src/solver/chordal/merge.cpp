// C++ port of Clarabel.rs src/solver/chordal/merge/
// {mod,nomerge,parent_child,clique_graph,disjoint_set_union}.rs
#include "clarabel/solver/chordal/merge.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <stdexcept>

namespace clarabel {

// ------------------- DisjointSetUnion -------------------

DisjointSetUnion::DisjointSetUnion(size_t n) : parents(n), ranks(n, 0) {
    std::iota(parents.begin(), parents.end(), size_t{0});
}

void DisjointSetUnion::do_union(size_t x, size_t y) {
    size_t r = root(x);
    size_t s = root(y);

    if (r == s) {
        return;
    }

    if (ranks[r] > ranks[s]) {
        parents[s] = r;
    } else if (ranks[r] < ranks[s]) {
        parents[r] = s;
    } else {
        parents[r] = s;
        ranks[s] += 1;
    }
}

bool DisjointSetUnion::in_same_set(size_t x, size_t y) { return root(x) == root(y); }

size_t DisjointSetUnion::root(size_t x) {
    size_t parent = x;
    while (parent != parents[x]) {
        parents[x] = parents[parents[x]]; // path compression
        parent = parents[x];
    }
    return parent;
}

// ------------------- shared utilities (merge/mod.rs) -------------------

void set_union_into_indexed(std::vector<VertexSet> &sets, size_t c1, size_t c2) {
    if (c1 == c2) {
        return;
    }
    VertexSet &target = sets[c1];
    const VertexSet &source = sets[c2];
    for (size_t el : source) {
        target.insert(el);
    }
}

void MergeStrategy::merge_cliques(SuperNodeTree &t) {
    initialise(t);

    while (!is_done()) {
        // find merge candidates
        auto cand = traverse(t);
        if (!cand) {
            break; // bail if no candidates
        }

        // evaluate whether to merge the candidates
        bool do_merge = evaluate(t, *cand);
        if (do_merge) {
            merge_two_cliques(t, *cand);
        }

        // update strategy information after the merge
        update_strategy(t, *cand, do_merge);

        if (t.n_cliques == 1) {
            break;
        }
    }
    post_process_merge(t);
}

// ------------------- NoMergeStrategy -------------------

void NoMergeStrategy::initialise(SuperNodeTree &) {
    // no-op
}

bool NoMergeStrategy::is_done() const { return true; }

std::optional<std::pair<size_t, size_t>> NoMergeStrategy::traverse(const SuperNodeTree &) {
    throw std::logic_error("unreachable");
}

bool NoMergeStrategy::evaluate(const SuperNodeTree &, std::pair<size_t, size_t>) {
    throw std::logic_error("unreachable");
}

void NoMergeStrategy::merge_two_cliques(SuperNodeTree &, std::pair<size_t, size_t>) const {
    throw std::logic_error("unreachable");
}

void NoMergeStrategy::update_strategy(const SuperNodeTree &, std::pair<size_t, size_t>, bool) {
    throw std::logic_error("unreachable");
}

void NoMergeStrategy::post_process_merge(SuperNodeTree &) {
    // no-op
}

// ------------------- ParentChildMergeStrategy -------------------

// utilities (parent_child.rs)

// Given two cliques `c1` and `c2` in the tree `t`, return the parent clique first.
static std::pair<size_t, size_t> determine_parent(const SuperNodeTree &t, size_t c1, size_t c2) {
    if (t.snode_children[c1].contains(c2)) {
        return {c1, c2};
    }
    return {c2, c1};
}

// (snode dim, separator dim) of a clique, not passed through the post ordering
static std::pair<size_t, size_t> clique_dim(const SuperNodeTree &t, size_t i) {
    return {t.snode[i].len(), t.separators[i].len()};
}

// Compute the amount of fill-in created by merging two cliques with the
// respective supernode and separator dimensions.
static size_t fill_in(size_t dim_clique_snode, size_t dim_clique_sep, size_t dim_parent_snode,
                      size_t dim_parent_sep) {
    size_t dim_parent = dim_parent_snode + dim_parent_sep;
    size_t dim_clique = dim_clique_snode + dim_clique_sep;

    return (dim_parent - dim_clique_sep) * (dim_clique - dim_clique_sep);
}

ParentChildMergeStrategy::ParentChildMergeStrategy() : t_fill(8), t_size(8) {}

void ParentChildMergeStrategy::initialise(SuperNodeTree &t) {
    // start with node that has second highest order
    clique_index = t.snode.size() - 2;
}

bool ParentChildMergeStrategy::is_done() const { return stop; }

// Traverse tree `t` in descending topological order and return parent and
// clique (root has highest order).
std::optional<std::pair<size_t, size_t>> ParentChildMergeStrategy::traverse(const SuperNodeTree &t) {
    size_t c = t.snode_post[clique_index];
    return std::make_pair(t.snode_parent[c], c);
}

bool ParentChildMergeStrategy::evaluate(const SuperNodeTree &t, std::pair<size_t, size_t> cand) {
    if (stop) {
        return false;
    }

    auto [parent, child] = cand;

    auto [dim_parent_snode, dim_parent_sep] = clique_dim(t, parent);
    auto [dim_clique_snode, dim_clique_sep] = clique_dim(t, child);

    size_t fill = fill_in(dim_clique_snode, dim_clique_sep, dim_parent_snode, dim_parent_sep);
    size_t max_snode = std::max(dim_clique_snode, dim_parent_snode);

    return fill <= t_fill || max_snode <= t_size;
}

void ParentChildMergeStrategy::merge_two_cliques(SuperNodeTree &t,
                                                 std::pair<size_t, size_t> cand) const {
    // determine which clique is the parent
    auto [p, ch] = determine_parent(t, cand.first, cand.second);

    // merge child's vertex sets into parent's vertex set
    set_union_into_indexed(t.snode, p, ch);
    t.snode[ch].clear();
    t.separators[ch].clear();

    // update parent structure
    for (size_t grandch : t.snode_children[ch]) {
        t.snode_parent[grandch] = p;
    }
    t.snode_parent[ch] = INACTIVE_NODE;

    // update children structure
    t.snode_children[p].shift_remove(ch); // preserves order
    set_union_into_indexed(t.snode_children, p, ch);
    t.snode_children[ch].clear();

    // decrement number of cliques in tree
    t.n_cliques -= 1;
}

void ParentChildMergeStrategy::update_strategy(const SuperNodeTree &, std::pair<size_t, size_t>,
                                               bool) {
    // try to merge last node of order 0, then stop
    if (clique_index == 0) {
        stop = true;
    }
    // otherwise decrement node index
    else {
        clique_index -= 1;
    }
}

void ParentChildMergeStrategy::post_process_merge(SuperNodeTree &t) {
    // the merging creates empty supernodes and separators, recalculate a
    // post order for the supernodes (shrinks to length t.n_cliques)
    post_order(t.snode_post, t.snode_parent, t.snode_children, t.n_cliques);
}

// ------------------- CliqueGraphMergeStrategy -------------------

namespace {

// Given two cliques `c_a` and `c_b` return a value for their edge weight.
int64_t edge_metric(const VertexSet &c_a, const VertexSet &c_b, EdgeWeightMethod edge_weight) {
    int64_t n_1 = static_cast<int64_t>(c_a.len());
    int64_t n_2 = static_cast<int64_t>(c_b.len());

    // merged block size
    int64_t n_m = static_cast<int64_t>(union_dim(c_a, c_b));

    switch (edge_weight) {
    case EdgeWeightMethod::Cubic:
        return n_1 * n_1 * n_1 + n_2 * n_2 * n_2 - n_m * n_m * n_m;
    }
    return 0;
}

// Compute the edge weight between all cliques specified by the edges (rows, cols).
std::vector<FloatT> compute_weights(const std::vector<size_t> &rows,
                                    const std::vector<size_t> &cols,
                                    const std::vector<VertexSet> &snode,
                                    EdgeWeightMethod edge_weight) {
    std::vector<FloatT> weights(rows.size(), 0.0);

    for (size_t k = 0; k < rows.size(); ++k) {
        const VertexSet &c_1 = snode[rows[k]];
        const VertexSet &c_2 = snode[cols[k]];
        weights[k] = static_cast<FloatT>(edge_metric(c_1, c_2, edge_weight));
    }
    return weights;
}

// Check if s1 ∩ s2 == s3.
bool inter_equal(const VertexSet &s1, const VertexSet &s2, const VertexSet &s3) {
    size_t dim = 0;

    size_t len_s1 = s1.len();
    size_t len_s2 = s2.len();
    size_t len_s3 = s3.len();

    // maximum possible intersection size
    size_t max_intersect = len_s1 + len_s2;

    // abort if there's no way the intersection can be the same
    if (max_intersect < len_s3) {
        return false;
    }

    const VertexSet &sa = len_s1 < len_s2 ? s1 : s2;
    const VertexSet &sb = len_s1 < len_s2 ? s2 : s1;

    for (size_t e : sa) {
        if (sb.contains(e)) {
            dim += 1;
            if (dim > len_s3) {
                return false;
            }
            if (!s3.contains(e)) {
                return false;
            }
        }
        max_intersect -= 1;
        if (max_intersect < len_s3) {
            return false;
        }
    }
    return dim == len_s3;
}

// Find the separator graph H given a separator and the relevant index-subset
// of cliques.  Represented by a hash table key: clique_ind --> edges to other
// clique indices.
std::unordered_map<size_t, std::vector<size_t>>
separator_graph(const std::vector<size_t> &clique_ind, const VertexSet &separator,
                const std::vector<VertexSet> &snd) {
    std::unordered_map<size_t, std::vector<size_t>> H;

    size_t nindex = clique_ind.size();

    for (size_t i = 0; i < nindex; ++i) {
        for (size_t j = i + 1; j < nindex; ++j) {
            size_t ca = clique_ind[i];
            size_t cb = clique_ind[j];
            // if intersect_dim(snd[ca], snd[cb]) > length(separator)
            if (!inter_equal(snd[ca], snd[cb], separator)) {
                H[ca].push_back(cb);
                H[cb].push_back(ca);
            }
        }
    }
    // add unconnected cliques
    for (size_t v : clique_ind) {
        if (H.find(v) == H.end()) {
            H.emplace(v, std::vector<size_t>{});
        }
    }
    return H;
}

// Depth first search on a HashMap `H`.
void DFS_hashtable(VertexSet &component, size_t v, std::unordered_map<size_t, bool> &visited,
                   const std::unordered_map<size_t, std::vector<size_t>> &H) {
    visited[v] = true;
    component.insert(v);
    for (size_t n : H.at(v)) {
        if (!visited[n]) {
            DFS_hashtable(component, n, visited, H);
        }
    }
}

// Find connected components in undirected separator graph represented by `H`.
std::vector<VertexSet> find_components(const std::unordered_map<size_t, std::vector<size_t>> &H,
                                       const std::vector<size_t> &clique_ind) {
    std::unordered_map<size_t, bool> visited;
    visited.reserve(clique_ind.size());
    for (size_t v : clique_ind) {
        visited[v] = false;
    }

    std::vector<VertexSet> components;
    for (size_t v : clique_ind) {
        if (!visited[v]) {
            VertexSet component;
            DFS_hashtable(component, v, visited, H);
            components.push_back(std::move(component));
        }
    }
    return components;
}

// Check whether the `pair` of cliques are in different `components`.
bool is_unconnected(std::pair<size_t, size_t> pair, const std::vector<VertexSet> &components) {
    size_t component_ind = 0;
    for (size_t i = 0; i < components.size(); ++i) {
        if (components[i].contains(pair.first)) {
            component_ind = i;
            break;
        }
    }
    return !components[component_ind].contains(pair.second);
}

// Compute the reduced clique graph (union of all clique trees) given an
// initial clique tree defined by its supernodes and separator sets.
// Algorithm of Habib and Stacho (2009).
std::pair<std::vector<size_t>, std::vector<size_t>>
compute_reduced_clique_graph(std::vector<VertexSet> &separators,
                             const std::vector<VertexSet> &snode) {
    // loop over separators by decreasing cardinality (stable sort)
    std::stable_sort(separators.begin(), separators.end(),
                     [](const VertexSet &a, const VertexSet &b) { return a.len() > b.len(); });

    std::vector<size_t> rows;
    std::vector<size_t> cols;

    for (const VertexSet &separator : separators) {
        // find cliques that contain the separator
        std::vector<size_t> clique_indices;
        for (size_t i = 0; i < snode.size(); ++i) {
            if (separator.is_subset(snode[i])) {
                clique_indices.push_back(i);
            }
        }

        // Compute the separator graph to analyse connectivity.
        auto H = separator_graph(clique_indices, separator, snode);

        // find the connected components of H
        auto components = find_components(H, clique_indices);

        // for each pair of cliques that contain the separator, add an edge to
        // the reduced clique tree if they are in unconnected components
        size_t ncliques = clique_indices.size();

        for (size_t i = 0; i < ncliques; ++i) {
            for (size_t j = i + 1; j < ncliques; ++j) {
                auto pair = std::make_pair(clique_indices[i], clique_indices[j]);
                if (is_unconnected(pair, components)) {
                    rows.push_back(std::max(pair.first, pair.second));
                    cols.push_back(std::min(pair.first, pair.second));
                }
            }
        }
    }

    return {rows, cols};
}

// Given a list of edges, return an adjacency hash-table.
std::unordered_map<size_t, VertexSet> compute_adjacency_table(const CscMatrix &edges,
                                                              size_t num_vertices) {
    std::unordered_map<size_t, VertexSet> table;
    table.reserve(num_vertices);

    for (size_t i = 0; i < num_vertices; ++i) {
        table.emplace(i, VertexSet());
    }

    for (size_t col = 0; col < num_vertices; ++col) {
        for (size_t k = edges.colptr[col]; k < edges.colptr[col + 1]; ++k) {
            size_t row = edges.rowval[k];
            table.at(row).insert(col);
            table.at(col).insert(row);
        }
    }
    return table;
}

// Check whether `edge` is permissible for a merge. An edge is permissible if
// for every common neighbor N, C_1 ∩ N == C_2 ∩ N or if no common neighbors
// exist.
bool ispermissible(std::pair<size_t, size_t> edge,
                   const std::unordered_map<size_t, VertexSet> &adjacency_table,
                   const std::vector<VertexSet> &snode) {
    auto [c_1, c_2] = edge;

    const VertexSet &a1 = adjacency_table.at(c_1);
    const VertexSet &a2 = adjacency_table.at(c_2);

    // common neighbors, iterating a1 in insertion order
    for (size_t neighbor : a1) {
        if (!a2.contains(neighbor)) {
            continue;
        }
        // NB: the Rust code compares intersection ITERATORS elementwise
        // (order sensitive); we reproduce that exactly.
        std::vector<size_t> int1;
        std::vector<size_t> int2;
        for (size_t v : snode[c_1]) {
            if (snode[neighbor].contains(v)) {
                int1.push_back(v);
            }
        }
        for (size_t v : snode[c_2]) {
            if (snode[neighbor].contains(v)) {
                int2.push_back(v);
            }
        }
        if (int1 != int2) {
            return false;
        }
    }
    return true;
}

// Find the matrix indices (i, j) of the first maximum element among the
// elements stored in A.nzval.  NB: Rust's findmax uses max_by_key, which
// returns the LAST of equal maxima; we reproduce that here.
std::pair<size_t, size_t> max_elem(const CscMatrix &A) {
    assert(!A.nzval.empty());
    size_t ind = 0;
    for (size_t i = 1; i < A.nzval.size(); ++i) {
        if (A.nzval[ind] <= A.nzval[i]) {
            ind = i;
        }
    }
    return A.index_to_coord(ind);
}

// iterate over the nonzeros of the connectivity matrix E which represents the
// clique graph and replace the value by |C_i ∩ C_j|
void clique_intersections(CscMatrix &E, const std::vector<VertexSet> &snd) {
    for (size_t col = 0; col < E.ncols(); ++col) {
        for (size_t j = E.colptr[col]; j < E.colptr[col + 1]; ++j) {
            size_t row = E.rowval[j];
            E.nzval[j] = static_cast<FloatT>(intersect_dim(snd[row], snd[col]));
        }
    }
}

// Kruskal's algorithm to find a maximum weight spanning tree from the clique
// intersection graph.  Entries of E included in the spanning tree are
// marked with a negative value.
void kruskal(CscMatrix &E, size_t num_cliques) {
    size_t num_initial_cliques = E.ncols();
    DisjointSetUnion connected_c(num_initial_cliques);

    auto [I0, J0, V0] = E.findnz();

    // sort the weights and edges from maximum to minimum value
    std::vector<size_t> p(V0.size());
    sortperm_rev(p, V0);

    std::vector<size_t> I(p.size());
    std::vector<size_t> J(p.size());
    permute(I, I0, p);
    permute(J, J0, p);

    size_t num_edges_found = 0;

    // iterate through edges (I -- J) with decreasing weight
    for (size_t k = 0; k < I.size(); ++k) {
        size_t row = I[k];
        size_t col = J[k];
        if (!connected_c.in_same_set(row, col)) {
            connected_c.do_union(row, col);
            // indicate an edge in the MST with a negative value in E
            E.nzval[p[k]] = -1.0;
            num_edges_found += 1;
            // break when all cliques are connected in one tree
            if (num_edges_found >= (num_cliques - 1)) {
                break;
            }
        }
    }
}

// Find all the cliques connected to `c` which are given by the nonzeros in
// `(c, 1:c-1)` and `(c+1:n, c)`.
std::vector<size_t> find_neighbors(const CscMatrix &edges, size_t c) {
    std::vector<size_t> neighbors;
    size_t n = edges.ncols();
    // find all nonzero columns in row c up to column c
    if (c > 0) {
        for (size_t col = 0; col < c; ++col) {
            FloatT val = edges.get_entry(c, col).value_or(0.0);
            if (val != 0.0) {
                neighbors.push_back(col);
            }
        }
    }
    // find all nonzero entries in column c below c
    if (c < (n - 1)) {
        for (size_t k = edges.colptr[c]; k < edges.colptr[c + 1]; ++k) {
            neighbors.push_back(edges.rowval[k]);
        }
    }
    return neighbors;
}

void assign_children(std::vector<size_t> &snode_parent, std::vector<VertexSet> &snode_children,
                     size_t c, const CscMatrix &edges) {
    std::vector<size_t> stack{c};

    while (!stack.empty()) {
        size_t cc = stack.back();
        stack.pop_back();
        std::vector<size_t> neighbors = find_neighbors(edges, cc);

        for (size_t n : neighbors) {
            // conditions that there is an edge in the MST and that n is not
            // the parent of c
            FloatT val = edges.get_entry(std::max(cc, n), std::min(cc, n)).value_or(0.0);
            if (val == -1.0 && snode_parent[cc] != n) {
                snode_parent[n] = cc;
                snode_children[cc].insert(n);
                stack.push_back(n);
            }
        }
    }
}

// Given the maximum weight spanning tree represented by `E`, determine a
// parent structure `snd_par` for the clique tree.
void determine_parent_cliques(std::vector<size_t> &snode_parent,
                              std::vector<VertexSet> &snode_children,
                              const std::vector<VertexSet> &cliques, const std::vector<size_t> &post,
                              const CscMatrix &E) {
    // vertex with highest order
    size_t v = post.back();
    size_t c = 0;

    // Find clique that contains that vertex
    for (size_t k = 0; k < cliques.size(); ++k) {
        if (cliques[k].contains(v)) {
            // set that clique to the root
            snode_parent[k] = NO_PARENT;
            c = k;
            break;
        }
    }

    // assign children to cliques along the MST defined by E
    assign_children(snode_parent, snode_children, c, E);
}

// Traverse the clique tree in descending topological order and split the
// clique sets into supernodes and separators.
void split_cliques(std::vector<VertexSet> &snode, std::vector<VertexSet> &separators,
                   const std::vector<size_t> &snode_parent, const std::vector<size_t> &snode_post,
                   size_t num_cliques) {
    for (size_t j = 0; j + 1 < num_cliques; ++j) {
        size_t c_ind = snode_post[j];
        size_t p_ind = snode_parent[c_ind];

        // find intersection of clique with parent
        VertexSet &sep = separators[c_ind];
        sep.clear();
        for (size_t v : snode[c_ind]) {
            if (snode[p_ind].contains(v)) {
                sep.insert(v);
            }
        }

        VertexSet tmp;
        for (size_t s : snode[c_ind]) {
            if (!sep.contains(s)) {
                tmp.insert(s);
            }
        }
        snode[c_ind] = std::move(tmp);
    }
}

} // namespace

void CliqueGraphMergeStrategy::initialise(SuperNodeTree &t) {
    // this merge strategy is clique-graph based: we give up the tree
    // structure and add the separators to the supernodes.  The supernodes then
    // represent the full clique.  After clique merging a new clique tree is
    // computed in post_process_merge.

    for (size_t i = 0; i < t.snode.size(); ++i) {
        for (size_t s : t.separators[i]) {
            t.snode[i].insert(s);
        }
    }

    for (size_t i = 0; i < t.snode_parent.size(); ++i) {
        t.snode_parent[i] = INACTIVE_NODE;
        t.snode_children[i] = VertexSet();
    }

    // compute the edges and intersections of cliques in the reduced clique graph
    auto [rows, cols] = compute_reduced_clique_graph(t.separators, t.snode);

    std::vector<FloatT> weights = compute_weights(rows, cols, t.snode, edge_weight);

    edges = CscMatrix::new_from_triplets(t.n_cliques, t.n_cliques, rows, cols, weights);
    p.assign(edges.nnz(), 0);
    adjacency_table = compute_adjacency_table(edges, t.n_cliques);
}

bool CliqueGraphMergeStrategy::is_done() const { return stop; }

std::optional<std::pair<size_t, size_t>>
CliqueGraphMergeStrategy::traverse(const SuperNodeTree &t) {
    // find edge with highest weight, if permissible return cliques
    auto edge = max_elem(edges);

    if (ispermissible(edge, adjacency_table, t.snode)) {
        return edge;
    }

    // sort the weights in edges.nzval to find the permutation p
    p.assign(edges.nzval.size(), 0);
    sortperm_rev(p, edges.nzval);

    // try edges with decreasing weight and check if the edge is permissible
    for (size_t k = 1; k < edges.nzval.size(); ++k) {
        auto e = edges.index_to_coord(p[k]);
        if (ispermissible(e, adjacency_table, t.snode)) {
            return e;
        }
    }

    return std::nullopt;
}

bool CliqueGraphMergeStrategy::evaluate(const SuperNodeTree &, std::pair<size_t, size_t> cand) {
    auto [c1, c2] = cand;

    std::optional<FloatT> entry = edges.get_entry(c1, c2);
    assert(entry.has_value());
    bool do_merge = *entry >= 0.0;

    if (!do_merge) {
        stop = true;
    }
    return do_merge;
}

void CliqueGraphMergeStrategy::merge_two_cliques(SuperNodeTree &t,
                                                 std::pair<size_t, size_t> cand) const {
    auto [c1, c2] = cand;

    // merge clique c2 into c1
    set_union_into_indexed(t.snode, c1, c2);
    t.snode[c2].clear();

    // decrement number of mergeable / nonempty cliques in graph
    t.n_cliques -= 1;
}

void CliqueGraphMergeStrategy::update_strategy(const SuperNodeTree &t,
                                               std::pair<size_t, size_t> cand, bool do_merge) {
    if (!do_merge) {
        return;
    }

    // After a merge operation update the information of the strategy
    auto [c_1_ind, c_removed] = cand;

    size_t n = edges.ncols();

    const VertexSet &c_1 = t.snode[c_1_ind];
    const VertexSet &neighbors = adjacency_table.at(c_1_ind);

    // neighbors exclusive to the removed clique (and not c1)
    // order preserving removal for consistency with Julia
    VertexSet new_neighbors = adjacency_table.at(c_removed);
    for (size_t e : neighbors) {
        new_neighbors.shift_remove(e);
    }
    new_neighbors.shift_remove(c_1_ind);

    // recalculate edge values of all of c_1's neighbors
    for (size_t n_ind : neighbors) {
        if (n_ind != c_removed) {
            const VertexSet &neighbor = t.snode[n_ind];
            size_t row = std::max(c_1_ind, n_ind);
            size_t col = std::min(c_1_ind, n_ind);
            FloatT val = static_cast<FloatT>(edge_metric(c_1, neighbor, edge_weight));
            edges.set_entry(row, col, val);
        }
    }

    // point edges exclusive to removed clique to surviving clique 1
    for (size_t n_ind : new_neighbors) {
        const VertexSet &neighbor = t.snode[n_ind];
        size_t row = std::max(c_1_ind, n_ind);
        size_t col = std::min(c_1_ind, n_ind);
        FloatT val = static_cast<FloatT>(edge_metric(c_1, neighbor, edge_weight));
        edges.set_entry(row, col, val);
    }

    // overwrite the weight to any removed edges that still contain a link to
    // c_removed
    for (size_t row = c_removed + 1; row < n; ++row) {
        edges.set_entry(row, c_removed, 0.0);
    }
    for (size_t col = 0; col < c_removed; ++col) {
        edges.set_entry(c_removed, col, 0.0);
    }
    edges.dropzeros();

    // update adjacency table in a similar manner
    for (size_t new_neighbor : new_neighbors) {
        adjacency_table.at(c_1_ind).insert(new_neighbor);
        adjacency_table.at(new_neighbor).insert(c_1_ind);
    }

    adjacency_table.erase(c_removed);

    for (auto &[key, set] : adjacency_table) {
        set.shift_remove(c_removed);
    }
}

void CliqueGraphMergeStrategy::post_process_merge(SuperNodeTree &t) {
    // since for now we have a graph, not a tree, a post ordering or a parent
    // structure does not make sense. Therefore just number the non-empty
    // supernodes in t.snode
    t.snode_post.clear();
    for (size_t i = 0; i < t.snode.size(); ++i) {
        if (!t.snode[i].empty()) {
            t.snode_post.push_back(i);
        }
    }
    t.snode_parent.assign(t.snode.size(), INACTIVE_NODE);

    // recompute a clique tree from the clique graph
    if (t.n_cliques > 1) {
        clique_tree_from_graph(t);
    }

    // kept for consistency with COSMO
    for (auto &s : t.snode) {
        s.sort();
    }
    for (auto &s : t.separators) {
        s.sort();
    }
}

void CliqueGraphMergeStrategy::clique_tree_from_graph(SuperNodeTree &t) {
    // a clique tree is a maximum weight spanning tree of the clique graph,
    // where the edge weight is the cardinality of the intersection between
    // two cliques.  Compute intersection value for each edge in the clique graph.
    clique_intersections(edges, t.snode);

    // find a maximum weight spanning tree of the clique graph using Kruskal's algorithm
    kruskal(edges, t.n_cliques);

    // determine the root clique of the clique tree (it can be any clique, but
    // we use the clique that contains the vertex with the highest order)
    determine_parent_cliques(t.snode_parent, t.snode_children, t.snode, t.post, edges);

    // recompute a postorder for the supernodes (NB: snode_post will shrink to
    // the possibly reduced length n_cliques after the merge)
    post_order(t.snode_post, t.snode_parent, t.snode_children, t.n_cliques);

    // Clear the (graph) separators.  They will be rebuilt in split_cliques.
    for (auto &set : t.separators) {
        set.clear();
    }

    // split clique sets back into separators and supernodes
    split_cliques(t.snode, t.separators, t.snode_parent, t.snode_post, t.n_cliques);
}

} // namespace clarabel
