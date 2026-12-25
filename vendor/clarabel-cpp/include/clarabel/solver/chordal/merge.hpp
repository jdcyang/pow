// C++ port of Clarabel.rs src/solver/chordal/merge/{mod,nomerge,parent_child,
// clique_graph,disjoint_set_union}.rs
#pragma once

#include "clarabel/solver/chordal/supernode_tree.hpp"

#include <optional>
#include <unordered_map>

namespace clarabel {

// disjoint set union type for clique graph merge (disjoint_set_union.rs)
class DisjointSetUnion {
  public:
    std::vector<size_t> parents;
    std::vector<size_t> ranks;

    explicit DisjointSetUnion(size_t n);

    void do_union(size_t x, size_t y); // `union` in Rust
    bool in_same_set(size_t x, size_t y);
    size_t root(size_t x);
};

// sets[c1] = union(sets[c1], sets[c2])  (set_union_into_indexed in merge/mod.rs)
void set_union_into_indexed(std::vector<VertexSet> &sets, size_t c1, size_t c2);

enum class EdgeWeightMethod { Cubic = 1 };

// All merge strategies implement this interface (MergeStrategy trait).
class MergeStrategy {
  public:
    virtual ~MergeStrategy() = default;

    // default merge loop, shared by all strategies
    void merge_cliques(SuperNodeTree &t);

  protected:
    virtual void initialise(SuperNodeTree &t) = 0;
    virtual bool is_done() const = 0;
    virtual std::optional<std::pair<size_t, size_t>> traverse(const SuperNodeTree &t) = 0;
    virtual bool evaluate(const SuperNodeTree &t, std::pair<size_t, size_t> cand) = 0;
    virtual void merge_two_cliques(SuperNodeTree &t, std::pair<size_t, size_t> cand) const = 0;
    virtual void update_strategy(const SuperNodeTree &t, std::pair<size_t, size_t> cand,
                                 bool do_merge) = 0;
    virtual void post_process_merge(SuperNodeTree &t) = 0;
};

class NoMergeStrategy : public MergeStrategy {
  protected:
    void initialise(SuperNodeTree &t) override;
    bool is_done() const override;
    std::optional<std::pair<size_t, size_t>> traverse(const SuperNodeTree &t) override;
    bool evaluate(const SuperNodeTree &t, std::pair<size_t, size_t> cand) override;
    void merge_two_cliques(SuperNodeTree &t, std::pair<size_t, size_t> cand) const override;
    void update_strategy(const SuperNodeTree &t, std::pair<size_t, size_t> cand,
                         bool do_merge) override;
    void post_process_merge(SuperNodeTree &t) override;
};

class ParentChildMergeStrategy : public MergeStrategy {
  public:
    ParentChildMergeStrategy();

  protected:
    void initialise(SuperNodeTree &t) override;
    bool is_done() const override;
    std::optional<std::pair<size_t, size_t>> traverse(const SuperNodeTree &t) override;
    bool evaluate(const SuperNodeTree &t, std::pair<size_t, size_t> cand) override;
    void merge_two_cliques(SuperNodeTree &t, std::pair<size_t, size_t> cand) const override;
    void update_strategy(const SuperNodeTree &t, std::pair<size_t, size_t> cand,
                         bool do_merge) override;
    void post_process_merge(SuperNodeTree &t) override;

  private:
    bool stop = false;
    size_t clique_index = 0;
    size_t t_fill;
    size_t t_size;
};

// Merge strategy based on the reduced clique graph
// (Garstka, Cannon, Goulart 2019).  Edge weights are integer valued
// but stored as FloatT in the CscMatrix.
class CliqueGraphMergeStrategy : public MergeStrategy {
  public:
    CliqueGraphMergeStrategy() = default;

  protected:
    void initialise(SuperNodeTree &t) override;
    bool is_done() const override;
    std::optional<std::pair<size_t, size_t>> traverse(const SuperNodeTree &t) override;
    bool evaluate(const SuperNodeTree &t, std::pair<size_t, size_t> cand) override;
    void merge_two_cliques(SuperNodeTree &t, std::pair<size_t, size_t> cand) const override;
    void update_strategy(const SuperNodeTree &t, std::pair<size_t, size_t> cand,
                         bool do_merge) override;
    void post_process_merge(SuperNodeTree &t) override;

  private:
    void clique_tree_from_graph(SuperNodeTree &t);

    bool stop = false;
    CscMatrix edges;                                // the edges and weights of the reduced clique graph
    std::vector<size_t> p;                          // workspace for sorting weights
    std::unordered_map<size_t, VertexSet> adjacency_table; // fast neighbor lookup
    EdgeWeightMethod edge_weight = EdgeWeightMethod::Cubic;
};

} // namespace clarabel
