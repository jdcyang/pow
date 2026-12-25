// C++ port of Clarabel.rs src/algebra/csc/{core,utils,matrix_math,block_concatenate}.rs
//
// Sparse matrix in standard Compressed Sparse Column (CSC) format.
// FloatT = double throughout this port.
#pragma once

#include "clarabel/algebra/utils.hpp"
#include "clarabel/algebra/vecmath.hpp"

#include <initializer_list>
#include <optional>
#include <vector>

namespace clarabel {

struct CscMatrix {
    size_t m = 0;                  // number of rows
    size_t n = 0;                  // number of columns
    std::vector<size_t> colptr;    // CSC column pointer, length n+1
    std::vector<size_t> rowval;    // row indices
    std::vector<FloatT> nzval;     // nonzero values

    CscMatrix() = default;

    // Constructor.  Makes rudimentary dimensional compatibility checks.
    // Does NOT ensure rows are sorted or in bounds (see check_format()).
    CscMatrix(size_t m, size_t n, std::vector<size_t> colptr, std::vector<size_t> rowval,
              std::vector<FloatT> nzval);

    // Convenience constructor from dense row-major initializer lists,
    // e.g. CscMatrix A{{1., 3., 5.}, {2., 0., 6.}, {0., 4., 7.}};
    // (explicit so that braced lists don't make update_P/update_A
    // calls ambiguous with the (indices, values) overloads)
    explicit CscMatrix(std::initializer_list<std::initializer_list<FloatT>> rows);
    explicit CscMatrix(const std::vector<std::vector<FloatT>> &rows);

    // Constructor from data in triplet format.  Data can be unsorted;
    // repeated values are summed.
    static CscMatrix new_from_triplets(size_t m, size_t n, const std::vector<size_t> &I,
                                       const std::vector<size_t> &J, const std::vector<FloatT> &V);

    // allocate space for a sparse matrix with nnz elements
    static CscMatrix spalloc(size_t m, size_t n, size_t nnz);

    // sparse matrix of zeros of size m x n
    static CscMatrix zeros(size_t m, size_t n);

    // identity matrix of size n
    static CscMatrix identity(size_t n);

    bool operator==(const CscMatrix &other) const = default;

    size_t nrows() const { return m; }
    size_t ncols() const { return n; }
    std::pair<size_t, size_t> size() const { return {m, n}; }
    bool is_square() const { return m == n; }
    size_t nnz() const { return colptr[n]; }

    // squeeze out zero entries.  Returns count of dropped entries.
    size_t dropzeros();

    // matrix data in triplet format (I, J, V)
    std::tuple<std::vector<size_t>, std::vector<size_t>, std::vector<FloatT>> findnz() const;

    // concrete transpose (allocates and copies)
    CscMatrix transposed() const;

    // checks
    bool is_triu() const;
    bool is_tril() const;
    void check_format() const;         // throws SparseFormatError
    void canonicalize();               // sorts indices + deduplicates
    bool is_equal_sparsity(const CscMatrix &other) const;
    void check_equal_sparsity(const CscMatrix &other) const; // throws SparseFormatError

    // select a subset of rows
    CscMatrix select_rows(const std::vector<bool> &rowidx) const;

    // new matrix containing only entries from the upper triangle
    CscMatrix to_triu() const;

    // value at (row,col) if it is a structural nonzero
    std::optional<FloatT> get_entry(size_t row, size_t col) const;

    // set value at (row,col), allocating space if required
    void set_entry(size_t row, size_t col, FloatT value);

    // (row,col) coordinates of the given linear nzval index
    std::pair<size_t, size_t> index_to_coord(size_t idx) const;

    //--- MatrixMath ---
    void col_sums(std::span<FloatT> sums) const;
    void row_sums(std::span<FloatT> sums) const;
    void col_norms(std::span<FloatT> norms) const;
    void col_norms_no_reset(std::span<FloatT> norms) const;
    void col_norms_sym(std::span<FloatT> norms) const;
    void col_norms_sym_no_reset(std::span<FloatT> norms) const;
    void row_norms(std::span<FloatT> norms) const;
    void row_norms_no_reset(std::span<FloatT> norms) const;

    //--- MatrixMathMut ---
    void scale(FloatT c);
    void negate();
    void lscale(std::span<const FloatT> l);          // A = Diagonal(l)*A
    void rscale(std::span<const FloatT> r);          // A = A*Diagonal(r)
    void lrscale(std::span<const FloatT> l, std::span<const FloatT> r);

    //--- multiplies (see also free functions below) ---
    // y = a*A*x + b*y
    void gemv(std::span<FloatT> y, std::span<const FloatT> x, FloatT a, FloatT b) const;
    // y = a*A'*x + b*y
    void gemv_T(std::span<FloatT> y, std::span<const FloatT> x, FloatT a, FloatT b) const;
    // y = a*M*x + b*y where M is the symmetric matrix with triangle uplo stored in *this
    void symv(MatrixTriangle uplo, std::span<FloatT> y, std::span<const FloatT> x, FloatT a,
              FloatT b) const;
    // y'*M*x for symmetric M stored as triangle uplo
    FloatT quad_form(MatrixTriangle uplo, std::span<const FloatT> y, std::span<const FloatT> x) const;

    //--- block concatenation (throw MatrixConcatenationError) ---
    static CscMatrix hcat(const CscMatrix &A, const CscMatrix &B);
    static CscMatrix vcat(const CscMatrix &A, const CscMatrix &B);
    static CscMatrix hvcat(const std::vector<std::vector<const CscMatrix *>> &mats);
    static CscMatrix blockdiag(const std::vector<const CscMatrix *> &mats);

    //--- internal utilities used for block matrix (KKT) assembly ---
    void colcount_dense_triangle(size_t initcol, size_t blockcols, MatrixTriangle shape);
    void colcount_diag(size_t initcol, size_t blockcols);
    void colcount_missing_diag(const CscMatrix &M, size_t initcol);
    void colcount_colvec(size_t n, size_t firstrow, size_t firstcol);
    void colcount_rowvec(size_t n, size_t firstrow, size_t firstcol);
    void colcount_block(const CscMatrix &M, size_t initcol, MatrixShape shape);
    void fill_colvec(std::span<size_t> vtoKKT, size_t initrow, size_t initcol);
    void fill_rowvec(std::span<size_t> vtoKKT, size_t initrow, size_t initcol);
    void fill_block(const CscMatrix &M, std::span<size_t> MtoKKT, size_t initrow, size_t initcol,
                    MatrixShape shape);
    void fill_dense_triangle(std::span<size_t> blocktoKKT, size_t offset, size_t blockdim,
                             MatrixTriangle shape);
    void fill_diag(std::span<size_t> diagtoKKT, size_t offset, size_t blockdim);
    void fill_missing_diag(const CscMatrix &M, size_t initcol);
    void colcount_to_colptr();
    void colptr_to_colcount();
    void backshift_colptrs();
    size_t count_diagonal_entries(MatrixTriangle shape) const;

private:
    void sort_indices();   // throws SparseFormatError
    void deduplicate();    // throws SparseFormatError
    void check_dimensions() const; // throws SparseFormatError
};

} // namespace clarabel
