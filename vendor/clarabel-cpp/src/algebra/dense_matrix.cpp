// C++ port of Clarabel.rs src/algebra/dense/{core,matrix_math,block_concatenate}.rs
#include "clarabel/algebra/dense_matrix.hpp"

#include <algorithm>

namespace clarabel {

DenseMatrix::DenseMatrix(size_t m, size_t n, std::vector<FloatT> data_)
    : mrows(m), ncols_(n), data(std::move(data_)) {
    assert(m * n == data.size());
}

static DenseMatrix from_dense_rows(const std::vector<std::vector<FloatT>> &rows) {
    size_t m = rows.size();
    size_t n = rows.empty() ? 0 : rows[0].size();
    for (auto &r : rows) {
        assert(r.size() == n);
    }
    std::vector<FloatT> data;
    data.reserve(m * n);
    for (size_t c = 0; c < n; ++c) {
        for (size_t r = 0; r < m; ++r) {
            data.push_back(rows[r][c]);
        }
    }
    return DenseMatrix(m, n, std::move(data));
}

DenseMatrix::DenseMatrix(std::initializer_list<std::initializer_list<FloatT>> rows) {
    *this = from_dense_rows(std::vector<std::vector<FloatT>>(rows.begin(), rows.end()));
}

DenseMatrix::DenseMatrix(const std::vector<std::vector<FloatT>> &rows) {
    *this = from_dense_rows(rows);
}

DenseMatrix DenseMatrix::zeros(size_t m, size_t n) {
    return DenseMatrix(m, n, std::vector<FloatT>(m * n, 0.0));
}

DenseMatrix DenseMatrix::identity(size_t n) {
    DenseMatrix mat = zeros(n, n);
    mat.set_identity();
    return mat;
}

DenseMatrix DenseMatrix::new_from_slice(size_t m, size_t n, std::span<const FloatT> src) {
    return DenseMatrix(m, n, std::vector<FloatT>(src.begin(), src.end()));
}

void DenseMatrix::resize(size_t m, size_t n) {
    mrows = m;
    ncols_ = n;
    data.resize(m * n, 0.0);
}

bool DenseMatrix::is_triu() const {
    for (size_t c = 0; c < ncols_; ++c) {
        for (size_t r = c + 1; r < mrows; ++r) {
            if ((*this)(r, c) != 0.0) {
                return false;
            }
        }
    }
    return true;
}

bool DenseMatrix::is_tril() const {
    for (size_t c = 0; c < ncols_; ++c) {
        for (size_t r = 0; r < c; ++r) {
            if ((*this)(r, c) != 0.0) {
                return false;
            }
        }
    }
    return true;
}

void DenseMatrix::set_identity() {
    assert(is_square());
    std::fill(data.begin(), data.end(), 0.0);
    for (size_t i = 0; i < ncols_; ++i) {
        (*this)(i, i) = 1.0;
    }
}

void DenseMatrix::symmetric_part() {
    assert(is_square());
    for (size_t r = 0; r < mrows; ++r) {
        for (size_t c = 0; c < r; ++c) {
            FloatT val = 0.5 * ((*this)(r, c) + (*this)(c, r));
            (*this)(c, r) = val;
            (*this)(r, c) = val;
        }
    }
}

void DenseMatrix::col_sums(std::span<FloatT> sums) const {
    assert(ncols_ == sums.size());
    for (size_t col = 0; col < ncols_; ++col) {
        sums[col] = vecmath::sum(col_slice(col));
    }
}

void DenseMatrix::row_sums(std::span<FloatT> sums) const {
    assert(mrows == sums.size());
    std::fill(sums.begin(), sums.end(), 0.0);
    for (size_t col = 0; col < ncols_; ++col) {
        auto slice = col_slice(col);
        for (size_t row = 0; row < mrows; ++row) {
            sums[row] += slice[row];
        }
    }
}

void DenseMatrix::col_norms(std::span<FloatT> norms) const {
    std::fill(norms.begin(), norms.end(), 0.0);
    col_norms_no_reset(norms);
}

void DenseMatrix::col_norms_no_reset(std::span<FloatT> norms) const {
    for (size_t i = 0; i < norms.size(); ++i) {
        norms[i] = std::max(norms[i], vecmath::norm_inf(col_slice(i)));
    }
}

void DenseMatrix::col_norms_sym(std::span<FloatT> norms) const {
    std::fill(norms.begin(), norms.end(), 0.0);
    col_norms_sym_no_reset(norms);
}

void DenseMatrix::col_norms_sym_no_reset(std::span<FloatT> norms) const {
    for (size_t c = 0; c < ncols_; ++c) {
        for (size_t r = 0; r <= c; ++r) {
            FloatT tmp = (*this)(r, c);
            norms[r] = std::max(norms[r], tmp);
            norms[c] = std::max(norms[c], tmp);
        }
    }
}

void DenseMatrix::row_norms(std::span<FloatT> norms) const {
    std::fill(norms.begin(), norms.end(), 0.0);
    row_norms_no_reset(norms);
}

void DenseMatrix::row_norms_no_reset(std::span<FloatT> norms) const {
    for (size_t r = 0; r < mrows; ++r) {
        for (size_t c = 0; c < ncols_; ++c) {
            norms[r] = std::max(norms[r], std::fabs((*this)(r, c)));
        }
    }
}

void DenseMatrix::lscale(std::span<const FloatT> l) {
    for (size_t col = 0; col < ncols_; ++col) {
        vecmath::hadamard(col_slice(col), l);
    }
}

void DenseMatrix::rscale(std::span<const FloatT> r) {
    for (size_t col = 0; col < ncols_; ++col) {
        vecmath::scale(col_slice(col), r[col]);
    }
}

void DenseMatrix::lrscale(std::span<const FloatT> l, std::span<const FloatT> r) {
    for (size_t i = 0; i < mrows; ++i) {
        for (size_t j = 0; j < ncols_; ++j) {
            (*this)(i, j) *= l[i] * r[j];
        }
    }
}

DenseMatrix DenseMatrix::hcat(const DenseMatrix &A, const DenseMatrix &B) {
    return hvcat({{&A, &B}});
}

DenseMatrix DenseMatrix::vcat(const DenseMatrix &A, const DenseMatrix &B) {
    return hvcat({{&A}, {&B}});
}

DenseMatrix DenseMatrix::hvcat(const std::vector<std::vector<const DenseMatrix *>> &mats) {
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

    std::vector<FloatT> data;
    data.reserve(nrows * ncols);

    for (size_t blockcolidx = 0; blockcolidx < mats[0].size(); ++blockcolidx) {
        for (size_t col = 0; col < mats[0][blockcolidx]->ncols(); ++col) {
            for (auto &blockrow : mats) {
                const DenseMatrix *block = blockrow[blockcolidx];
                auto slice = block->col_slice(col);
                data.insert(data.end(), slice.begin(), slice.end());
            }
        }
    }
    return DenseMatrix(nrows, ncols, std::move(data));
}

DenseMatrix DenseMatrix::blockdiag(const std::vector<const DenseMatrix *> &mats) {
    if (mats.empty()) {
        throw MatrixConcatenationError();
    }

    size_t nrows = 0, ncols = 0;
    for (auto mat : mats) {
        nrows += mat->nrows();
        ncols += mat->ncols();
    }

    DenseMatrix M = DenseMatrix::zeros(nrows, ncols);

    size_t blockrow = 0;
    size_t blockcol = 0;

    for (auto block : mats) {
        for (size_t col = 0; col < block->ncols(); ++col) {
            size_t startidx = M.index_linear(blockrow, blockcol + col);
            auto slice = block->col_slice(col);
            std::copy(slice.begin(), slice.end(), M.data.begin() + static_cast<ptrdiff_t>(startidx));
        }
        blockrow += block->nrows();
        blockcol += block->ncols();
    }
    return M;
}

} // namespace clarabel
