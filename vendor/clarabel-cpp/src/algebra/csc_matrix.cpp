// C++ port of Clarabel.rs src/algebra/csc/{core,utils,matrix_math,block_concatenate}.rs
#include "clarabel/algebra/csc_matrix.hpp"

#include <algorithm>
#include <numeric>

namespace clarabel {

CscMatrix::CscMatrix(size_t m_, size_t n_, std::vector<size_t> colptr_,
                     std::vector<size_t> rowval_, std::vector<FloatT> nzval_)
    : m(m_), n(n_), colptr(std::move(colptr_)), rowval(std::move(rowval_)),
      nzval(std::move(nzval_)) {
    assert(rowval.size() == nzval.size());
    assert(colptr.size() == n + 1);
    assert(colptr[n] == rowval.size());
}

static CscMatrix from_dense_rows(const std::vector<std::vector<FloatT>> &rows) {
    size_t m = rows.size();
    size_t n = rows.empty() ? 0 : rows[0].size();
    for (auto &r : rows) {
        assert(r.size() == n);
    }
    size_t nnz = 0;
    for (auto &r : rows) {
        for (auto v : r) {
            if (v != 0.0) {
                ++nnz;
            }
        }
    }

    std::vector<size_t> colptr;
    std::vector<size_t> rowval;
    std::vector<FloatT> nzval;
    colptr.reserve(n + 1);
    rowval.reserve(nnz);
    nzval.reserve(nnz);

    colptr.push_back(0);
    for (size_t c = 0; c < n; ++c) {
        for (size_t r = 0; r < m; ++r) {
            FloatT value = rows[r][c];
            if (value != 0.0) {
                rowval.push_back(r);
                nzval.push_back(value);
            }
        }
        colptr.push_back(nzval.size());
    }
    return CscMatrix(m, n, std::move(colptr), std::move(rowval), std::move(nzval));
}

CscMatrix::CscMatrix(std::initializer_list<std::initializer_list<FloatT>> rows) {
    *this = from_dense_rows(std::vector<std::vector<FloatT>>(rows.begin(), rows.end()));
}

CscMatrix::CscMatrix(const std::vector<std::vector<FloatT>> &rows) {
    *this = from_dense_rows(rows);
}

CscMatrix CscMatrix::new_from_triplets(size_t m, size_t n, const std::vector<size_t> &I,
                                       const std::vector<size_t> &J,
                                       const std::vector<FloatT> &V) {
    assert(I.size() == J.size());
    assert(I.size() == V.size());

    CscMatrix M = CscMatrix::spalloc(m, n, V.size());

    std::vector<size_t> p(V.size(), 0);
    std::iota(p.begin(), p.end(), size_t{0});

    // sort by column, then by row (stable, matching Rust sort_by)
    std::stable_sort(p.begin(), p.end(), [&](size_t a, size_t b) {
        if (J[a] != J[b]) {
            return J[a] < J[b];
        }
        return I[a] < I[b];
    });

    // map data into the matrix in sorted order
    for (size_t i = 0; i < p.size(); ++i) {
        M.rowval[i] = I[p[i]];
        M.nzval[i] = V[p[i]];
    }

    // assemble the column counts
    for (size_t c : J) {
        M.colptr[c] += 1;
    }

    // make a second pass to consolidate repeated entries within each column
    size_t readidx = 0;
    size_t writeidx = 0;

    for (size_t col = 0; col < n; ++col) {
        size_t nentries = M.colptr[col]; // entries in this column
        for (size_t j = 0; j < nentries; ++j) {
            // non-repeated or first entry in column
            if (j == 0 || M.rowval[readidx] != M.rowval[readidx - 1]) {
                if (writeidx != readidx) {
                    M.rowval[writeidx] = M.rowval[readidx];
                    M.nzval[writeidx] = M.nzval[readidx];
                }
                ++writeidx;
                ++readidx;
            } else {
                // repeated row entry with value to be consolidated
                M.nzval[writeidx - 1] = M.nzval[writeidx - 1] + M.nzval[readidx];
                M.colptr[col] -= 1;
                ++readidx;
            }
        }
    }

    M.rowval.resize(writeidx, 0);
    M.nzval.resize(writeidx, 0.0);

    M.colcount_to_colptr();

    return M;
}

CscMatrix CscMatrix::spalloc(size_t m, size_t n, size_t nnz) {
    std::vector<size_t> colptr(n + 1, 0);
    std::vector<size_t> rowval(nnz, 0);
    std::vector<FloatT> nzval(nnz, 0.0);
    colptr[n] = nnz;
    return CscMatrix(m, n, std::move(colptr), std::move(rowval), std::move(nzval));
}

CscMatrix CscMatrix::zeros(size_t m, size_t n) { return spalloc(m, n, 0); }

CscMatrix CscMatrix::identity(size_t n) {
    std::vector<size_t> colptr(n + 1);
    std::iota(colptr.begin(), colptr.end(), size_t{0});
    std::vector<size_t> rowval(n);
    std::iota(rowval.begin(), rowval.end(), size_t{0});
    std::vector<FloatT> nzval(n, 1.0);
    return CscMatrix(n, n, std::move(colptr), std::move(rowval), std::move(nzval));
}

size_t CscMatrix::dropzeros() {
    size_t writeidx = 0;
    size_t first = 0;

    for (size_t col = 0; col < n; ++col) {
        size_t last = colptr[col + 1];

        for (size_t readidx = first; readidx < last; ++readidx) {
            FloatT val = nzval[readidx];
            size_t row = rowval[readidx];

            if (val != 0.0) {
                if (writeidx != readidx) {
                    nzval[writeidx] = val;
                    rowval[writeidx] = row;
                }
                ++writeidx;
            }
        }

        first = colptr[col + 1];
        colptr[col + 1] = writeidx;
    }

    size_t dropcount = nzval.size() - writeidx;

    rowval.resize(writeidx, 0);
    nzval.resize(writeidx, 0.0);

    return dropcount;
}

std::tuple<std::vector<size_t>, std::vector<size_t>, std::vector<FloatT>>
CscMatrix::findnz() const {
    std::vector<size_t> I = rowval;
    std::vector<size_t> J;
    J.reserve(nnz());
    std::vector<FloatT> V = nzval;

    for (size_t c = 0; c < n; ++c) {
        size_t times = colptr[c + 1] - colptr[c];
        for (size_t k = 0; k < times; ++k) {
            J.push_back(c);
        }
    }
    return {I, J, V};
}

CscMatrix CscMatrix::transposed() const {
    size_t m_ = n, n_ = m;
    CscMatrix A = CscMatrix::spalloc(m_, n_, nnz());

    std::vector<size_t> amap(nnz(), 0);

    A.colcount_block(*this, 0, MatrixShape::T);
    A.colcount_to_colptr();
    A.fill_block(*this, amap, 0, 0, MatrixShape::T);
    A.backshift_colptrs();
    return A;
}

bool CscMatrix::is_triu() const {
    for (size_t col = 0; col < n; ++col) {
        size_t first = colptr[col];
        size_t last = colptr[col + 1];
        for (size_t k = first; k < last; ++k) {
            if (rowval[k] > col) {
                return false;
            }
        }
    }
    return true;
}

bool CscMatrix::is_tril() const {
    for (size_t col = 0; col < n; ++col) {
        size_t first = colptr[col];
        size_t last = colptr[col + 1];
        for (size_t k = first; k < last; ++k) {
            if (rowval[k] < col) {
                return false;
            }
        }
    }
    return true;
}

void CscMatrix::check_dimensions() const {
    if (rowval.size() != nzval.size()) {
        throw SparseFormatError(SparseFormatErrorKind::IncompatibleDimension);
    }
    if (colptr.empty() || (colptr.size() - 1) != n || colptr[n] != rowval.size()) {
        throw SparseFormatError(SparseFormatErrorKind::IncompatibleDimension);
    }
    for (size_t i = 0; i + 1 < colptr.size(); ++i) {
        if (colptr[i] > colptr[i + 1]) {
            throw SparseFormatError(SparseFormatErrorKind::BadColptr);
        }
    }
}

void CscMatrix::check_format() const {
    check_dimensions();

    // check for rowval monotonicity within each column
    for (size_t col = 0; col < n; ++col) {
        for (size_t k = colptr[col]; k + 1 < colptr[col + 1]; ++k) {
            if (rowval[k] >= rowval[k + 1]) {
                throw SparseFormatError(SparseFormatErrorKind::BadRowval);
            }
        }
    }
    // check for row values out of bounds
    for (size_t r : rowval) {
        if (r >= m) {
            throw SparseFormatError(SparseFormatErrorKind::BadRowval);
        }
    }
}

void CscMatrix::canonicalize() {
    check_dimensions();
    sort_indices();
    deduplicate();
}

void CscMatrix::sort_indices() {
    std::vector<std::pair<size_t, FloatT>> tempdata;

    for (size_t col = 0; col < n; ++col) {
        size_t start = colptr[col];
        size_t stop = colptr[col + 1];

        tempdata.resize(stop - start);
        for (size_t i = 0; i < stop - start; ++i) {
            tempdata[i] = {rowval[start + i], nzval[start + i]};
        }
        std::stable_sort(tempdata.begin(), tempdata.end(),
                         [](const auto &a, const auto &b) { return a.first < b.first; });
        for (size_t i = 0; i < tempdata.size(); ++i) {
            rowval[start + i] = tempdata[i].first;
            nzval[start + i] = tempdata[i].second;
        }
    }
}

void CscMatrix::deduplicate() {
    size_t nnz_ = 0;
    size_t stop = 0;

    for (size_t col = 0; col < n; ++col) {
        size_t ptr = stop;
        stop = colptr[col + 1];

        while (ptr < stop) {
            size_t thisrow = rowval[ptr];
            FloatT accum = nzval[ptr];
            ++ptr;

            while (ptr < stop && rowval[ptr] == thisrow) {
                accum = accum + nzval[ptr];
                ++ptr;
            }
            rowval[nnz_] = thisrow;
            nzval[nnz_] = accum;
            ++nnz_;
        }
        colptr[col + 1] = nnz_;
    }

    rowval.resize(nnz_);
    nzval.resize(nnz_);
}

bool CscMatrix::is_equal_sparsity(const CscMatrix &other) const {
    return size() == other.size() && colptr == other.colptr && rowval == other.rowval;
}

void CscMatrix::check_equal_sparsity(const CscMatrix &other) const {
    if (size() != other.size()) {
        throw SparseFormatError(SparseFormatErrorKind::IncompatibleDimension);
    }
    if (colptr != other.colptr || rowval != other.rowval) {
        throw SparseFormatError(SparseFormatErrorKind::SparsityMismatch);
    }
}

CscMatrix CscMatrix::select_rows(const std::vector<bool> &rowidx) const {
    assert(rowidx.size() == m);

    // index from the logical rowidx to the reduced row number
    std::vector<size_t> rridx(m, 0);
    size_t mred = 0;
    for (size_t r = 0; r < m; ++r) {
        if (rowidx[r]) {
            rridx[r] = mred;
            ++mred;
        }
    }

    // count the nonzeros in Ared
    size_t nzred = 0;
    for (size_t r : rowval) {
        if (rowidx[r]) {
            ++nzred;
        }
    }

    CscMatrix Ared = CscMatrix::spalloc(mred, n, nzred);

    // populate new matrix
    size_t ptrred = 0;
    for (size_t col = 0; col < n; ++col) {
        Ared.colptr[col] = ptrred;
        for (size_t ptr = colptr[col]; ptr < colptr[col + 1]; ++ptr) {
            size_t thisrow = rowval[ptr];
            if (rowidx[thisrow]) {
                Ared.rowval[ptrred] = rridx[thisrow];
                Ared.nzval[ptrred] = nzval[ptr];
                ++ptrred;
            }
        }
        Ared.colptr[Ared.n] = ptrred;
    }

    return Ared;
}

CscMatrix CscMatrix::to_triu() const {
    assert(m == n);
    std::vector<size_t> colptr_(n + 1, 0);
    size_t nnz_ = 0;

    // count the number of entries in the upper triangle
    // and place the totals into colptr
    for (size_t col = 0; col < n; ++col) {
        size_t first = colptr[col];
        size_t last = colptr[col + 1];

        size_t count = 0;
        for (size_t k = first; k < last; ++k) {
            if (rowval[k] <= col) {
                ++count;
            }
        }
        colptr_[col + 1] = count;
        nnz_ += count;
    }

    std::vector<size_t> rowval_(nnz_, 0);
    std::vector<FloatT> nzval_(nnz_, 0.0);

    for (size_t col = 0; col < n; ++col) {
        size_t ntriu = colptr_[col + 1];

        size_t fdest = colptr_[col];
        size_t ldest = fdest + ntriu;

        size_t fsrc = colptr[col];
        size_t lsrc = fsrc + ntriu;

        std::copy(rowval.begin() + fsrc, rowval.begin() + lsrc, rowval_.begin() + fdest);
        std::copy(nzval.begin() + fsrc, nzval.begin() + lsrc, nzval_.begin() + fdest);

        // this should now be cumsum of the counts
        colptr_[col + 1] = ldest;
    }
    return CscMatrix(m, n, std::move(colptr_), std::move(rowval_), std::move(nzval_));
}

std::optional<FloatT> CscMatrix::get_entry(size_t row, size_t col) const {
    assert(row < m && col < n);

    size_t first = colptr[col];
    size_t last = colptr[col + 1];
    auto begin = rowval.begin() + static_cast<ptrdiff_t>(first);
    auto end = rowval.begin() + static_cast<ptrdiff_t>(last);
    auto it = std::lower_bound(begin, end, row);
    if (it != end && *it == row) {
        return nzval[first + static_cast<size_t>(it - begin)];
    }
    return std::nullopt;
}

void CscMatrix::set_entry(size_t row, size_t col, FloatT value) {
    assert(row < m && col < n);

    size_t first = colptr[col];
    size_t last = colptr[col + 1];

    size_t len = last - first;
    // partition_point: first index i with !(rowval[first+i] < row)
    size_t i = 0;
    while (i < len && rowval[first + i] < row) {
        ++i;
    }

    if (i == len || rowval[first + i] != row) {
        // don't allocate space for insertion of new zeros
        if (value == 0.0) {
            return;
        }
        rowval.insert(rowval.begin() + static_cast<ptrdiff_t>(first + i), row);
        nzval.insert(nzval.begin() + static_cast<ptrdiff_t>(first + i), value);

        colptr_to_colcount();
        colptr[col] += 1;
        colcount_to_colptr();
    } else {
        nzval[first + i] = value;
    }
}

std::pair<size_t, size_t> CscMatrix::index_to_coord(size_t idx) const {
    assert(idx < nnz());
    size_t row = rowval[idx];
    // partition_point: count of c with (idx + 1 > c), i.e. colptr entry <= idx
    size_t count = 0;
    while (count < colptr.size() && idx + 1 > colptr[count]) {
        ++count;
    }
    size_t col = count - 1;
    return {row, col};
}

//---------------- MatrixMath ----------------

void CscMatrix::col_sums(std::span<FloatT> sums) const {
    assert(n == sums.size());
    for (size_t col = 0; col < n; ++col) {
        FloatT s = 0.0;
        for (size_t k = colptr[col]; k < colptr[col + 1]; ++k) {
            s += nzval[k];
        }
        sums[col] = s;
    }
}

void CscMatrix::row_sums(std::span<FloatT> sums) const {
    assert(m == sums.size());
    std::fill(sums.begin(), sums.end(), 0.0);
    for (size_t k = 0; k < rowval.size(); ++k) {
        sums[rowval[k]] += nzval[k];
    }
}

void CscMatrix::col_norms(std::span<FloatT> norms) const {
    std::fill(norms.begin(), norms.end(), 0.0);
    col_norms_no_reset(norms);
}

void CscMatrix::col_norms_no_reset(std::span<FloatT> norms) const {
    assert(norms.size() == colptr.size() - 1);
    for (size_t i = 0; i < norms.size(); ++i) {
        FloatT v = norms[i];
        for (size_t k = colptr[i]; k < colptr[i + 1]; ++k) {
            v = std::max(v, std::fabs(nzval[k]));
        }
        norms[i] = v;
    }
}

void CscMatrix::col_norms_sym(std::span<FloatT> norms) const {
    std::fill(norms.begin(), norms.end(), 0.0);
    col_norms_sym_no_reset(norms);
}

void CscMatrix::col_norms_sym_no_reset(std::span<FloatT> norms) const {
    assert(norms.size() == colptr.size() - 1);
    for (size_t i = 0; i < norms.size(); ++i) {
        for (size_t j = colptr[i]; j < colptr[i + 1]; ++j) {
            FloatT tmp = std::fabs(nzval[j]);
            size_t r = rowval[j];
            norms[i] = std::max(norms[i], tmp);
            norms[r] = std::max(norms[r], tmp);
        }
    }
}

void CscMatrix::row_norms(std::span<FloatT> norms) const {
    std::fill(norms.begin(), norms.end(), 0.0);
    row_norms_no_reset(norms);
}

void CscMatrix::row_norms_no_reset(std::span<FloatT> norms) const {
    assert(rowval.size() == colptr.back());
    for (size_t k = 0; k < rowval.size(); ++k) {
        norms[rowval[k]] = std::max(norms[rowval[k]], std::fabs(nzval[k]));
    }
}

//---------------- MatrixMathMut ----------------

void CscMatrix::scale(FloatT c) { vecmath::scale(nzval, c); }

void CscMatrix::negate() { vecmath::negate(nzval); }

void CscMatrix::lscale(std::span<const FloatT> l) {
    for (size_t k = 0; k < nzval.size(); ++k) {
        nzval[k] *= l[rowval[k]];
    }
}

void CscMatrix::rscale(std::span<const FloatT> r) {
    assert(nzval.size() == colptr.back());
    for (size_t i = 0; i < n; ++i) {
        vecmath::scale(std::span<FloatT>(nzval).subspan(colptr[i], colptr[i + 1] - colptr[i]),
                       r[i]);
    }
}

void CscMatrix::lrscale(std::span<const FloatT> l, std::span<const FloatT> r) {
    assert(nzval.size() == colptr.back());
    for (size_t col = 0; col < n; ++col) {
        size_t first = colptr[col], last = colptr[col + 1];
        for (size_t k = first; k < last; ++k) {
            nzval[k] *= l[rowval[k]] * r[col];
        }
    }
}

//---------------- multiplies ----------------

void CscMatrix::gemv(std::span<FloatT> y, std::span<const FloatT> x, FloatT a, FloatT b) const {
    // first do the b*y part
    if (b == 0.0) {
        std::fill(y.begin(), y.end(), 0.0);
    } else if (b == 1.0) {
    } else if (b == -1.0) {
        vecmath::negate(y);
    } else {
        vecmath::scale(y, b);
    }

    if (a == 0.0) {
        return;
    }

    assert(nzval.size() == colptr.back());
    assert(x.size() == n);

    if (a == 1.0) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t i = colptr[j]; i < colptr[j + 1]; ++i) {
                y[rowval[i]] += nzval[i] * x[j];
            }
        }
    } else if (a == -1.0) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t i = colptr[j]; i < colptr[j + 1]; ++i) {
                y[rowval[i]] -= nzval[i] * x[j];
            }
        }
    } else {
        for (size_t j = 0; j < n; ++j) {
            for (size_t i = colptr[j]; i < colptr[j + 1]; ++i) {
                y[rowval[i]] += a * nzval[i] * x[j];
            }
        }
    }
}

void CscMatrix::gemv_T(std::span<FloatT> y, std::span<const FloatT> x, FloatT a, FloatT b) const {
    if (b == 0.0) {
        std::fill(y.begin(), y.end(), 0.0);
    } else if (b == 1.0) {
    } else if (b == -1.0) {
        vecmath::negate(y);
    } else {
        vecmath::scale(y, b);
    }

    if (a == 0.0) {
        return;
    }

    assert(nzval.size() == colptr.back());
    assert(x.size() == m);

    if (a == 1.0) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t k = colptr[j]; k < colptr[j + 1]; ++k) {
                y[j] += nzval[k] * x[rowval[k]];
            }
        }
    } else if (a == -1.0) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t k = colptr[j]; k < colptr[j + 1]; ++k) {
                y[j] -= nzval[k] * x[rowval[k]];
            }
        }
    } else {
        for (size_t j = 0; j < n; ++j) {
            for (size_t k = colptr[j]; k < colptr[j + 1]; ++k) {
                y[j] += a * nzval[k] * x[rowval[k]];
            }
        }
    }
}

void CscMatrix::symv(MatrixTriangle /*uplo*/, std::span<FloatT> y, std::span<const FloatT> x,
                     FloatT a, FloatT b) const {
    // NB: works identically regardless of uplo
    vecmath::scale(y, b);

    assert(x.size() == n);
    assert(y.size() == n);
    assert(n == m);

    for (size_t col = 0; col < n; ++col) {
        FloatT xcol = x[col];
        size_t first = colptr[col];
        size_t last = colptr[col + 1];
        for (size_t k = first; k < last; ++k) {
            size_t row = rowval[k];
            FloatT Aij = nzval[k];
            y[row] += a * Aij * xcol;
            if (row != col) {
                // don't double up on the diagonal
                y[col] += a * Aij * x[row];
            }
        }
    }
}

FloatT CscMatrix::quad_form(MatrixTriangle uplo, std::span<const FloatT> y,
                            std::span<const FloatT> x) const {
    assert(n == m);
    assert(x.size() == n);
    assert(y.size() == n);
    assert(colptr.size() == n + 1);
    assert(nzval.size() == rowval.size());

    if (n == 0) {
        return 0.0;
    }

    FloatT out = 0.0;

    for (size_t col = 0; col < n; ++col) {
        FloatT tmp1 = 0.0;
        FloatT tmp2 = 0.0;

        size_t first = colptr[col];
        size_t last = colptr[col + 1];

        for (size_t k = first; k < last; ++k) {
            FloatT Mv = nzval[k];
            size_t row = rowval[k];
            bool in_triangle = (uplo == MatrixTriangle::Triu) ? (row < col) : (row > col);
            if (in_triangle) {
                // triangular terms only
                tmp1 += Mv * x[row];
                tmp2 += Mv * y[row];
            } else if (row == col) {
                out += Mv * x[col] * y[col];
            } else {
                throw std::runtime_error("Input matrix should be in triangular form.");
            }
        }
        out += tmp1 * y[col] + tmp2 * x[col];
    }
    return out;
}

//---------------- block concatenation ----------------

CscMatrix CscMatrix::hcat(const CscMatrix &A, const CscMatrix &B) {
    return hvcat({{&A, &B}});
}

CscMatrix CscMatrix::vcat(const CscMatrix &A, const CscMatrix &B) {
    return hvcat({{&A}, {&B}});
}

CscMatrix CscMatrix::blockdiag(const std::vector<const CscMatrix *> &mats) {
    if (mats.empty()) {
        throw MatrixConcatenationError();
    }

    size_t nrows = 0, ncols = 0, nnzM = 0;
    for (auto mat : mats) {
        nrows += mat->nrows();
        ncols += mat->ncols();
        nnzM += mat->nnz();
    }
    CscMatrix M = CscMatrix::spalloc(nrows, ncols, nnzM);

    std::fill(M.colptr.begin(), M.colptr.end(), size_t{0});

    size_t nextcol = 0;
    for (auto mat : mats) {
        M.colcount_block(*mat, nextcol, MatrixShape::N);
        nextcol += mat->ncols();
    }

    M.colcount_to_colptr();

    size_t dummylength = 0;
    for (auto mat : mats) {
        dummylength = std::max(dummylength, mat->nnz());
    }
    std::vector<size_t> dummymap(dummylength, 0);

    size_t nextrow = 0;
    nextcol = 0;
    for (auto mat : mats) {
        M.fill_block(*mat, dummymap, nextrow, nextcol, MatrixShape::N);
        nextrow += mat->nrows();
        nextcol += mat->ncols();
    }

    M.backshift_colptrs();
    return M;
}

CscMatrix CscMatrix::hvcat(const std::vector<std::vector<const CscMatrix *>> &mats) {
    // check for consistent block dimensions
    if (mats.empty() || mats[0].empty()) {
        throw MatrixConcatenationError();
    }
    size_t len0 = mats[0].size();
    for (size_t i = 1; i < mats.size(); ++i) {
        if (mats[i].size() != len0) {
            throw MatrixConcatenationError();
        }
    }
    for (auto &blockrow : mats) {
        size_t rows = blockrow[0]->nrows();
        for (size_t k = 1; k < blockrow.size(); ++k) {
            if (blockrow[k]->nrows() != rows) {
                throw MatrixConcatenationError();
            }
        }
    }
    for (size_t blockcol = 0; blockcol < len0; ++blockcol) {
        size_t cols = mats[0][blockcol]->ncols();
        for (size_t i = 1; i < mats.size(); ++i) {
            if (mats[i][blockcol]->ncols() != cols) {
                throw MatrixConcatenationError();
            }
        }
    }

    size_t nrows = 0, ncols = 0;
    for (auto &blockrow : mats) {
        nrows += blockrow[0]->nrows();
    }
    for (auto topblock : mats[0]) {
        ncols += topblock->ncols();
    }

    size_t nnzM = 0;
    size_t maxblocknnz = 0;
    for (auto &blockrow : mats) {
        for (auto mat : blockrow) {
            maxblocknnz = std::max(maxblocknnz, mat->nnz());
            nnzM += mat->nnz();
        }
    }

    CscMatrix M = CscMatrix::spalloc(nrows, ncols, nnzM);

    std::fill(M.colptr.begin(), M.colptr.end(), size_t{0});
    size_t currentcol = 0;
    for (size_t i = 0; i < mats[0].size(); ++i) {
        for (auto &blockrow : mats) {
            M.colcount_block(*blockrow[i], currentcol, MatrixShape::N);
        }
        currentcol += mats[0][i]->ncols();
    }

    M.colcount_to_colptr();

    std::vector<size_t> dummymap(maxblocknnz, 0);

    currentcol = 0;
    for (size_t i = 0; i < mats[0].size(); ++i) {
        size_t currentrow = 0;
        for (auto &blockrow : mats) {
            M.fill_block(*blockrow[i], dummymap, currentrow, currentcol, MatrixShape::N);
            currentrow += blockrow[i]->nrows();
        }
        currentcol += mats[0][i]->ncols();
    }

    M.backshift_colptrs();
    return M;
}

//---------------- internal assembly utilities (csc/utils.rs) ----------------

void CscMatrix::colcount_dense_triangle(size_t initcol, size_t blockcols, MatrixTriangle shape) {
    if (shape == MatrixTriangle::Triu) {
        for (size_t i = 0; i < blockcols; ++i) {
            colptr[initcol + i] += i + 1;
        }
    } else {
        for (size_t i = 0; i < blockcols; ++i) {
            colptr[initcol + i] += blockcols - i;
        }
    }
}

void CscMatrix::colcount_diag(size_t initcol, size_t blockcols) {
    for (size_t i = 0; i < blockcols; ++i) {
        colptr[initcol + i] += 1;
    }
}

void CscMatrix::colcount_missing_diag(const CscMatrix &M, size_t initcol) {
    assert(M.colptr.size() == M.n + 1);
    assert(colptr.size() >= M.n + initcol);

    for (size_t i = 0; i < M.n; ++i) {
        if (M.colptr[i] == M.colptr[i + 1] || // completely empty column
            M.rowval[M.colptr[i + 1] - 1] != i) {
            // last element is not on diagonal
            colptr[i + initcol] += 1;
        }
    }
}

void CscMatrix::colcount_colvec(size_t n_, size_t /*firstrow*/, size_t firstcol) {
    colptr[firstcol] += n_;
}

void CscMatrix::colcount_rowvec(size_t n_, size_t /*firstrow*/, size_t firstcol) {
    for (size_t i = 0; i < n_; ++i) {
        colptr[firstcol + i] += 1;
    }
}

void CscMatrix::colcount_block(const CscMatrix &M, size_t initcol, MatrixShape shape) {
    if (shape == MatrixShape::T) {
        for (size_t row : M.rowval) {
            colptr[initcol + row] += 1;
        }
    } else {
        for (size_t i = 0; i < M.n; ++i) {
            colptr[initcol + i] += M.colptr[i + 1] - M.colptr[i];
        }
    }
}

void CscMatrix::fill_colvec(std::span<size_t> vtoKKT, size_t initrow, size_t initcol) {
    for (size_t i = 0; i < vtoKKT.size(); ++i) {
        size_t dest = colptr[initcol];
        rowval[dest] = initrow + i;
        nzval[dest] = 0.0;
        vtoKKT[i] = dest;
        colptr[initcol] += 1;
    }
}

void CscMatrix::fill_rowvec(std::span<size_t> vtoKKT, size_t initrow, size_t initcol) {
    for (size_t i = 0; i < vtoKKT.size(); ++i) {
        size_t col = initcol + i;
        size_t dest = colptr[col];
        rowval[dest] = initrow;
        nzval[dest] = 0.0;
        vtoKKT[i] = dest;
        colptr[col] += 1;
    }
}

void CscMatrix::fill_block(const CscMatrix &M, std::span<size_t> MtoKKT, size_t initrow,
                           size_t initcol, MatrixShape shape) {
    for (size_t i = 0; i < M.n; ++i) {
        size_t start = M.colptr[i];
        size_t stop = M.colptr[i + 1];

        for (size_t j = start; j < stop; ++j) {
            size_t col, row;
            if (shape == MatrixShape::T) {
                col = M.rowval[j] + initcol;
                row = i + initrow;
            } else {
                col = i + initcol;
                row = M.rowval[j] + initrow;
            }

            size_t dest = colptr[col];
            rowval[dest] = row;
            nzval[dest] = M.nzval[j];
            MtoKKT[j] = dest;
            colptr[col] += 1;
        }
    }
}

void CscMatrix::fill_dense_triangle(std::span<size_t> blocktoKKT, size_t offset, size_t blockdim,
                                    MatrixTriangle shape) {
    size_t kidx = 0;
    if (shape == MatrixTriangle::Triu) {
        for (size_t col = offset; col < offset + blockdim; ++col) {
            for (size_t row = offset; row <= col; ++row) {
                size_t dest = colptr[col];
                rowval[dest] = row;
                nzval[dest] = 0.0; // structural zero
                colptr[col] += 1;
                blocktoKKT[kidx] = dest;
                ++kidx;
            }
        }
    } else {
        for (size_t row = offset; row < offset + blockdim; ++row) {
            for (size_t col = offset; col <= row; ++col) {
                size_t dest = colptr[col];
                rowval[dest] = row;
                nzval[dest] = 0.0; // structural zero
                colptr[col] += 1;
                blocktoKKT[kidx] = dest;
                ++kidx;
            }
        }
    }
}

void CscMatrix::fill_diag(std::span<size_t> diagtoKKT, size_t offset, size_t blockdim) {
    for (size_t i = 0; i < blockdim; ++i) {
        size_t col = offset + i;
        size_t dest = colptr[col];
        rowval[dest] = col;
        nzval[dest] = 0.0; // structural zero
        colptr[col] += 1;
        diagtoKKT[i] = dest;
    }
}

void CscMatrix::fill_missing_diag(const CscMatrix &M, size_t initcol) {
    for (size_t i = 0; i < M.n; ++i) {
        // fill out missing diagonal terms only
        if (M.colptr[i] == M.colptr[i + 1] || M.rowval[M.colptr[i + 1] - 1] != i) {
            size_t dest = colptr[i + initcol];
            rowval[dest] = i + initcol;
            nzval[dest] = 0.0; // structural zero
            colptr[i + initcol] += 1;
        }
    }
}

void CscMatrix::colcount_to_colptr() {
    size_t currentptr = 0;
    for (auto &p : colptr) {
        size_t count = p;
        p = currentptr;
        currentptr += count;
    }
}

void CscMatrix::colptr_to_colcount() {
    for (size_t i = 0; i < n; ++i) {
        colptr[i] = colptr[i + 1] - colptr[i];
    }
    colptr[n] = 0;
}

void CscMatrix::backshift_colptrs() {
    std::rotate(colptr.rbegin(), colptr.rbegin() + 1, colptr.rend());
    colptr[0] = 0;
}

size_t CscMatrix::count_diagonal_entries(MatrixTriangle shape) const {
    size_t count = 0;
    if (shape == MatrixTriangle::Triu) {
        for (size_t i = 0; i < n; ++i) {
            if (colptr[i + 1] != colptr[i] && rowval[colptr[i + 1] - 1] == i) {
                ++count;
            }
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (colptr[i + 1] != colptr[i] && rowval[colptr[i]] == i) {
                ++count;
            }
        }
    }
    return count;
}

} // namespace clarabel
