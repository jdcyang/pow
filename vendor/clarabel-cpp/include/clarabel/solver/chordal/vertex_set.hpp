// C++ port of the indexmap::IndexSet<usize> usage in Clarabel.rs
// src/solver/chordal (type VertexSet in mod.rs).
//
// Insertion-ordered set of vertex indices with vector storage.
// Sets here are small (clique vertices), so linear lookup is fine
// and exactly reproduces IndexSet iteration-order semantics.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace clarabel {

class VertexSet {
  public:
    std::vector<size_t> elems; // unique, in insertion order

    VertexSet() = default;

    size_t len() const { return elems.size(); }
    bool empty() const { return elems.empty(); }
    void clear() { elems.clear(); }

    bool contains(size_t v) const {
        return std::find(elems.begin(), elems.end(), v) != elems.end();
    }

    // insert if absent; returns true if newly inserted
    bool insert(size_t v) {
        if (contains(v)) {
            return false;
        }
        elems.push_back(v);
        return true;
    }

    // remove, preserving order (IndexSet::shift_remove)
    bool shift_remove(size_t v) {
        auto it = std::find(elems.begin(), elems.end(), v);
        if (it == elems.end()) {
            return false;
        }
        elems.erase(it);
        return true;
    }

    // sort the insertion order (IndexSet::sort)
    void sort() { std::sort(elems.begin(), elems.end()); }

    size_t operator[](size_t i) const { return elems[i]; }

    // IndexSet::extend
    template <typename Range> void extend(const Range &r) {
        for (size_t v : r) {
            insert(v);
        }
    }

    bool is_subset(const VertexSet &other) const {
        for (size_t v : elems) {
            if (!other.contains(v)) {
                return false;
            }
        }
        return true;
    }

    // order-independent set equality (IndexSet PartialEq)
    bool set_equal(const VertexSet &other) const {
        return len() == other.len() && is_subset(other);
    }

    using const_iterator = std::vector<size_t>::const_iterator;
    const_iterator begin() const { return elems.begin(); }
    const_iterator end() const { return elems.end(); }
};

// allocate n empty vertex sets (new_vertex_sets in supernode_tree.rs)
inline std::vector<VertexSet> new_vertex_sets(size_t n) { return std::vector<VertexSet>(n); }

// union in first-set-then-new-elements order (IndexSet::union)
inline VertexSet vertex_set_union(const VertexSet &a, const VertexSet &b) {
    VertexSet out;
    for (size_t v : a) {
        out.insert(v);
    }
    for (size_t v : b) {
        out.insert(v);
    }
    return out;
}

// intersection in first-set iteration order (IndexSet::intersection)
inline VertexSet vertex_set_intersection(const VertexSet &a, const VertexSet &b) {
    VertexSet out;
    for (size_t v : a) {
        if (b.contains(v)) {
            out.insert(v);
        }
    }
    return out;
}

// |a ∩ b|  (intersect_dim in clique_graph.rs)
inline size_t intersect_dim(const VertexSet &a, const VertexSet &b) {
    const VertexSet &sa = a.len() < b.len() ? a : b;
    const VertexSet &sb = a.len() < b.len() ? b : a;
    size_t dim = 0;
    for (size_t v : sa) {
        if (sb.contains(v)) {
            ++dim;
        }
    }
    return dim;
}

// |a ∪ b|  (union_dim in clique_graph.rs)
inline size_t union_dim(const VertexSet &a, const VertexSet &b) {
    return a.len() + b.len() - intersect_dim(a, b);
}

} // namespace clarabel
