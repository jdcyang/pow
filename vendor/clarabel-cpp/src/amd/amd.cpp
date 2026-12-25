// C++ port of the Rust `amd` crate (v0.2.2), itself a faithful Rust port of
// SuiteSparse AMD by Timothy A. Davis, Patrick R. Amestoy and Iain S. Duff.
//
// This file ports the Rust sources function-by-function:
//   valid.rs      -> amd_valid
//   preprocess.rs -> amd_preprocess
//   aat.rs        -> amd_aat
//   amd_1.rs      -> amd_1
//   amd_2.rs      -> amd_2 (with clear_flag)
//   postorder.rs  -> amd_postorder
//   post_tree.rs  -> amd_post_tree
//   lib.rs        -> amd::order
//
// The Rust code is generic over the integer type I; here I = ptrdiff_t.
// Negative marker values (EMPTY = -1, flip(i) = -i - 2) are used exactly as
// in the Rust sources.

#include "clarabel/amd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace clarabel {
namespace amd {

namespace {

// Signed index type used internally (Rust isize / the generic I).
using Idx = ptrdiff_t;

// Flip is a "negation about -1", and is used to mark an integer i that is
// normally non-negative. flip(EMPTY) is empty. Flip of a number > EMPTY
// is negative, and flip of a number < EMPTY is positive. flip(flip(i)) = i
// for all integers i. unflip(i) is >= EMPTY.
constexpr Idx EMPTY = -1;

inline Idx flip(Idx i) { return -i - 2; }

// Forward declarations (definitions appear below).
std::vector<Idx> amd_postorder(size_t nn, const std::vector<Idx>& parent,
                               const std::vector<Idx>& nv, const std::vector<Idx>& f_size);

// ---------------------------------------------------------------------------
// valid.rs
// ---------------------------------------------------------------------------

Status amd_valid(size_t n_row, size_t n_col, const std::vector<Idx>& a_p,
                 const std::vector<Idx>& a_i) {
    if (a_p[0] != 0) {
        // Column pointers must start at `Ap[0] = 0`, and `Ap[n]` must be >= 0.
        return Status::Invalid;
    }

    Status status = Status::OK;

    for (size_t j = 0; j < n_col; ++j) {
        size_t p1 = static_cast<size_t>(a_p[j]);
        size_t p2 = static_cast<size_t>(a_p[j + 1]);

        if (p1 > p2) {
            // Column pointers must be ascending.
            return Status::Invalid;
        }

        Idx ilast = EMPTY;

        for (size_t p = p1; p < p2; ++p) {
            Idx i = a_i[p];

            if (i < 0 || i >= static_cast<Idx>(n_row)) {
                // Row index out of range.
                return Status::Invalid;
            }
            if (i <= ilast) {
                // Row index unsorted, or duplicate entry present.
                status = Status::OkButJumbled;
            }
            ilast = i;
        }
    }

    return status;
}

// ---------------------------------------------------------------------------
// preprocess.rs
// ---------------------------------------------------------------------------

// Sort the input matrix and remove duplicate entries. Returns R = A'.
std::pair<std::vector<Idx>, std::vector<Idx>> amd_preprocess(size_t n, const std::vector<Idx>& a_p,
                                                             const std::vector<Idx>& a_i) {
    std::vector<Idx> w(n);      // # of nonzeros in row i (excl duplicates)
    std::vector<Idx> flag(n);   // flag[i] = j if i appears in column j

    // Count the entries in each row of A (excluding duplicates).

    for (size_t i = 0; i < n; ++i) {
        w[i] = 0;
        flag[i] = EMPTY;
    }
    for (size_t j = 0; j < n; ++j) {
        size_t p1 = static_cast<size_t>(a_p[j]);
        size_t p2 = static_cast<size_t>(a_p[j + 1]);
        for (size_t p = p1; p < p2; ++p) {
            size_t i = static_cast<size_t>(a_i[p]);
            if (flag[i] != static_cast<Idx>(j)) {
                // Row index i has not yet appeared in column j.
                w[i] += 1;        // One more entry in row i.
                flag[i] = static_cast<Idx>(j); // Flag row i as appearing in col j.
            }
        }
    }

    // Compute the row pointers for R.

    size_t nz = static_cast<size_t>(a_p[n]);
    std::vector<Idx> r_p(n + 1, 0);
    std::vector<Idx> r_i(std::max(nz, size_t(1)), 0);

    r_p[0] = 0;
    for (size_t i = 0; i < n; ++i) {
        r_p[i + 1] = r_p[i] + w[i];
    }
    for (size_t i = 0; i < n; ++i) {
        w[i] = r_p[i];
        flag[i] = EMPTY;
    }

    // Construct the row form matrix R.

    // R = row form of pattern of A.
    for (size_t j = 0; j < n; ++j) {
        size_t p1 = static_cast<size_t>(a_p[j]);
        size_t p2 = static_cast<size_t>(a_p[j + 1]);
        for (size_t p = p1; p < p2; ++p) {
            size_t i = static_cast<size_t>(a_i[p]);
            if (flag[i] != static_cast<Idx>(j)) {
                // Row index i has not yet appeared in column j.
                r_i[static_cast<size_t>(w[i])] = static_cast<Idx>(j); // Put col j in row i.
                w[i] += 1;
                flag[i] = static_cast<Idx>(j); // Flag row i as appearing in col j.
            }
        }
    }

    return {r_p, r_i};
}

// ---------------------------------------------------------------------------
// aat.rs
// ---------------------------------------------------------------------------

// Determine the symmetry and count off-diagonal nonzeros in A+A'.
// Returns (nzaat, len).
std::pair<size_t, std::vector<size_t>> amd_aat(size_t n, const std::vector<Idx>& a_p,
                                               const std::vector<Idx>& a_i, Info& info) {
    std::vector<size_t> len(n, 0); // output
    std::vector<size_t> t_p(n, 0); // local workspace

    // Clear the info array, if it exists.
    info.n = 0;
    info.nz = 0;
    info.symmetry = false;
    info.nz_diag = 0;
    info.nz_a_plus_at = 0;
    info.n_dense = 0;
    info.status = Status::OK;

    for (size_t k = 0; k < n; ++k) {
        len[k] = 0;
    }

    size_t nzdiag = 0;
    size_t nzboth = 0;
    size_t nz = static_cast<size_t>(a_p[n]);

    for (size_t k = 0; k < n; ++k) {
        size_t p1 = static_cast<size_t>(a_p[k]);
        size_t p2 = static_cast<size_t>(a_p[k + 1]);

        // Construct A+A'.
        size_t p = p1;
        while (p < p2) {
            // Scan the upper triangular part of A.
            size_t j = static_cast<size_t>(a_i[p]);
            if (j < k) {
                // Entry A(j,k) is in the strictly upper triangular part,
                // add both A(j,k) and A(k,j) to the matrix A+A'.
                len[j] += 1;
                len[k] += 1;
                p += 1;
            } else if (j == k) {
                // Skip the diagonal.
                p += 1;
                nzdiag += 1;
                break;
            } else {
                // j > k
                // First entry below the diagonal.
                break;
            }

            // Scan lower triangular part of A, in column j until reaching
            // row k. Start where last scan left off.
            size_t pj2 = static_cast<size_t>(a_p[j + 1]);
            size_t pj = t_p[j];
            while (pj < pj2) {
                size_t i = static_cast<size_t>(a_i[pj]);
                if (i < k) {
                    // A(i,j) is only in the lower part, not in upper.
                    // add both A(i,j) and A(j,i) to the matrix A+A'.
                    len[i] += 1;
                    len[j] += 1;
                    pj += 1;
                } else if (i == k) {
                    // Entry A(k,j) in lower part and A(j,k) in upper.
                    pj += 1;
                    nzboth += 1;
                    break;
                } else {
                    // i > k
                    // Consider this entry later, when k advances to i.
                    break;
                }
            }
            t_p[j] = pj;
        }
        // Tp[k] points to the entry just below the diagonal in column k.
        t_p[k] = p;
    }

    // Clean up, for remaining mismatched entries.
    for (size_t j = 0; j < n; ++j) {
        size_t p2 = static_cast<size_t>(a_p[j + 1]);
        for (size_t pj = t_p[j]; pj < p2; ++pj) {
            size_t i = static_cast<size_t>(a_i[pj]);
            // A(i,j) is only in the lower part, not in upper.
            // add both A(i,j) and A(j,i) to the matrix A+A'.
            len[i] += 1;
            len[j] += 1;
        }
    }

    // Compute the symmetry of the nonzero pattern of A.
    double sym;
    if (nz == nzdiag) {
        sym = 1.0;
    } else {
        sym = (2.0 * static_cast<double>(nzboth)) / static_cast<double>(nz - nzdiag);
    }

    size_t nzaat = 0;
    for (size_t k = 0; k < n; ++k) {
        nzaat += len[k];
    }

    info.status = Status::OK;
    info.n = n;
    info.nz = nz;
    info.symmetry = sym != 0.0;   // Symmetry of pattern of A.
    info.nz_diag = nzdiag;        // Nonzeros on diagonal of A.
    info.nz_a_plus_at = nzaat;    // Nonzeros in A+A'.

    return {nzaat, len};
}

// ---------------------------------------------------------------------------
// amd_2.rs
// ---------------------------------------------------------------------------

size_t clear_flag(size_t wflg, size_t wbig, std::vector<size_t>& w, size_t n) {
    if (wflg < 2 || wflg >= wbig) {
        for (size_t x = 0; x < n; ++x) {
            if (w[x] != 0) {
                w[x] = 1;
            }
        }
        return 2;
    }
    // At this point, W[0..n-1] < wflg holds.
    return wflg;
}

struct Amd2Result {
    std::vector<Idx> nv;
    std::vector<Idx> p_inv; // Rust `next`
    std::vector<Idx> p;     // Rust `last`
    std::vector<Idx> e_len;
};

Amd2Result amd_2(size_t n, std::vector<Idx>& pe,   // input/output
                 std::vector<Idx>& iw,             // input/modified (undefined on output)
                 std::vector<size_t>& len,         // input/modified (undefined on output)
                 size_t iwlen, size_t pfree, const Control& control, Info& info) {
    // local workspace (not input or output - used only during execution)
    std::vector<Idx> head(n, 0);
    std::vector<size_t> degree(n, 0);
    std::vector<size_t> w(n, 0);

    // output
    std::vector<Idx> nv(n, 0);
    std::vector<Idx> next(n, 0);
    std::vector<Idx> last(n, 0);
    std::vector<Idx> e_len(n, 0);

    uint32_t hash = 0; // unsigned, so that hash % n is well defined.

    // Any parameter (Pe[...] or pfree) or local variable starting with "p" (for
    // Pointer) is an index into Iw, and all indices into Iw use variables starting
    // with "p". The only exception to this rule is the iwlen input argument.

    // Initializations

    /* Initialize Output Statistics */

    // The number of nonzeros in L (excluding the diagonal).
    size_t lnz = 0;
    // Number of divisions for LU or LDL' factorizations.
    size_t ndiv = 0;
    // Number of multiply-subtract pairs for LU factorization.
    size_t nms_lu = 0;
    // Number of multiply-subtract pairs for LDL' factorization.
    size_t nms_ldl = 0;
    // The largest number of entries in any column of L, including the diagonal.
    size_t dmax = 1;
    // Current supervariable being eliminated, and the current
    // element created by eliminating that supervariable.
    Idx me = EMPTY;

    size_t mindeg = 0; // Current minimum degree.
    size_t ncmpa = 0;  // Number of garbage collections.
    size_t nel = 0;    // Number of pivots selected so far.
    size_t lemax = 0;  // Largest |Le| seen so far (called dmax in Fortran version).

    // Get control parameters.
    int aggressive = control.aggressive ? 1 : 0;
    // "dense" degree ratio.
    double alpha = control.dense;
    // Note: if alpha is NaN, this is undefined:
    size_t dense;
    if (alpha < 0.0) {
        // Only remove completely dense rows/columns.
        dense = n - 2;
    } else {
        dense = static_cast<size_t>(alpha * std::sqrt(static_cast<double>(n)));
    }
    dense = std::max(size_t(16), dense);
    dense = std::min(n, dense);

    for (size_t i = 0; i < n; ++i) {
        last[i] = EMPTY;
        head[i] = EMPTY;
        next[i] = EMPTY;
        // if separate Hhead array is used for hash buckets:
        //   Hhead[i] = EMPTY
        nv[i] = 1;
        w[i] = 1;
        e_len[i] = 0;
        degree[i] = len[i];
    }

    // INT_MAX - n for the int version, UF_long_max - n for the
    // int64 version. wflg is not allowed to be >= wbig.
    size_t wbig = std::numeric_limits<size_t>::max() - n;
    // Used for flagging the W array. See description of Iw.
    size_t wflg = clear_flag(0, wbig, w, n);

    // Initialize degree lists and eliminate dense and empty rows.

    Idx ndense = 0; // Number of "dense" rows/columns.

    for (size_t i = 0; i < n; ++i) {
        size_t deg = degree[i]; // The degree of a variable or element.

        if (deg == 0) {
            // We have a variable that can be eliminated at once because
            // there is no off-diagonal non-zero in its row. Note that
            // Nv [i] = 1 for an empty variable i. It is treated just
            // the same as an eliminated element i.

            e_len[i] = flip(1);
            nel += 1;
            pe[i] = EMPTY;
            w[i] = 0;
        } else if (deg > dense) {
            // Dense variables are not treated as elements, but as unordered,
            // non-principal variables that have no parent. They do not take
            // part in the postorder, since Nv [i] = 0. Note that the Fortran
            // version does not have this option.

            ndense += 1;
            nv[i] = 0;
            // do not postorder this node
            e_len[i] = EMPTY;
            nel += 1;
            pe[i] = EMPTY;
        } else {
            // Place i in the degree list corresponding to its degree.

            Idx inext = head[deg]; // The entry in a link list following i.

            if (inext != EMPTY) {
                last[static_cast<size_t>(inext)] = static_cast<Idx>(i);
            }
            next[i] = inext;
            head[deg] = static_cast<Idx>(i);
        }
    }

    // While (selecting pivots) do.
    while (nel < n) {

        // Get pivot of minimum degree.

        // Find next supervariable for elimination.

        size_t deg = mindeg; // The degree of a variable or element.
        while (deg < n) {
            me = head[deg];
            if (me != EMPTY) {
                break;
            }
            deg += 1;
        }
        mindeg = deg;

        // Remove chosen variable from link list.
        Idx inext = next[static_cast<size_t>(me)]; // Entry in link list following i.

        if (inext != EMPTY) {
            last[static_cast<size_t>(inext)] = EMPTY;
        }
        head[deg] = inext;

        // me represents the elimination of pivots nel to nel+Nv[me]-1.
        // place me itself as the first in this set.
        Idx elenme = e_len[static_cast<size_t>(me)]; // Length of element list of pivotal variable.
        Idx nvpiv = nv[static_cast<size_t>(me)];     // Number of pivots in current element.

        nel += static_cast<size_t>(nvpiv);

        // Construct new element.

        // At this point, me is the pivotal supervariable. It will be
        // converted into the current element. Scan list of the pivotal
        // supervariable, me, setting tree pointers and constructing new list
        // of supervariables for the new element, me. p is a pointer to the
        // current position in the old list.

        // Flag the variable "me" as being in Lme by negating Nv[me].
        nv[static_cast<size_t>(me)] = -nvpiv;
        Idx degme = 0; // Size, |Lme|, of the current element, me (= degree[me]).

        Idx pme1; // The current element, me, is stored in Iw[pme1...pme2].
        Idx pme2; // The end of the current element.
        if (elenme == 0) {
            // Construct the new element in place.
            pme1 = pe[static_cast<size_t>(me)];
            pme2 = pme1 - 1;

            Idx pend = pme1 + static_cast<Idx>(len[static_cast<size_t>(me)]) - 1;
            for (Idx p = pme1; p <= pend; ++p) {
                Idx i = iw[static_cast<size_t>(p)];

                Idx nvi = nv[static_cast<size_t>(i)]; // Number of variables in supervariable i.
                if (nvi > 0) {
                    // i is a principal variable not yet placed in Lme.
                    // store i in new list

                    // Flag i as being in Lme by negating Nv[i].
                    degme += nvi;
                    nv[static_cast<size_t>(i)] = -nvi;
                    pme2 += 1;
                    iw[static_cast<size_t>(pme2)] = i;

                    // Remove variable i from degree list.
                    Idx ilast = last[static_cast<size_t>(i)]; // Entry in link list preceding i.
                    inext = next[static_cast<size_t>(i)];

                    if (inext != EMPTY) {
                        last[static_cast<size_t>(inext)] = ilast;
                    }
                    if (ilast != EMPTY) {
                        next[static_cast<size_t>(ilast)] = inext;
                    } else {
                        // i is at the head of the degree list.
                        head[degree[static_cast<size_t>(i)]] = inext;
                    }
                }
            }
        } else {
            // Construct the new element in empty space, Iw[pfree ...]
            Idx p = pe[static_cast<size_t>(me)];
            pme1 = static_cast<Idx>(pfree);
            // Number of variables in variable list of pivotal variable.
            size_t slenme = len[static_cast<size_t>(me)] - static_cast<size_t>(elenme);

            for (Idx knt1 = 1; knt1 <= elenme + 1; ++knt1) {
                Idx e;
                Idx pj;
                size_t ln;
                if (knt1 > elenme) {
                    // Search the supervariables in me.
                    e = me;
                    pj = p;
                    ln = slenme;
                } else {
                    // Search the elements in me.
                    e = iw[static_cast<size_t>(p)];
                    p += 1;

                    pj = pe[static_cast<size_t>(e)];
                    ln = len[static_cast<size_t>(e)];
                }

                // search for different supervariables and add them to the
                // new list, compressing when necessary. this loop is
                // executed once for each element in the list and once for
                // all the supervariables in the list.

                for (size_t knt2 = 1; knt2 <= ln; ++knt2) {
                    Idx i = iw[static_cast<size_t>(pj)];
                    pj += 1;

                    // The number of variables in a supervariable i (= Nv[i]).
                    Idx nvi = nv[static_cast<size_t>(i)];

                    if (nvi > 0) {
                        // Compress Iw, if necessary.
                        if (pfree >= iwlen) {
                            // GARBAGE COLLECTION

                            // Prepare for compressing Iw by adjusting pointers
                            // and lengths so that the lists being searched in
                            // the inner and outer loops contain only the
                            // remaining entries.

                            pe[static_cast<size_t>(me)] = p;
                            len[static_cast<size_t>(me)] -= static_cast<size_t>(knt1);
                            // Check if nothing left of supervariable me.
                            if (len[static_cast<size_t>(me)] == 0) {
                                pe[static_cast<size_t>(me)] = EMPTY;
                            }
                            pe[static_cast<size_t>(e)] = pj;
                            len[static_cast<size_t>(e)] = ln - knt2;
                            // Nothing left of element e.
                            if (len[static_cast<size_t>(e)] == 0) {
                                pe[static_cast<size_t>(e)] = EMPTY;
                            }

                            ncmpa += 1; // One more garbage collection.

                            // Store first entry of each object in Pe
                            // flip the first entry in each object
                            for (size_t j = 0; j < n; ++j) {
                                Idx pn = pe[j];
                                if (pn >= 0) {
                                    pe[j] = iw[static_cast<size_t>(pn)];
                                    iw[static_cast<size_t>(pn)] = flip(static_cast<Idx>(j));
                                }
                            }

                            // psrc/pdst point to source/destination
                            size_t psrc = 0;
                            size_t pdst = 0;
                            size_t pend = static_cast<size_t>(pme1) - 1;

                            while (psrc <= pend) {
                                // Search for next flip'd entry.
                                Idx j = flip(iw[psrc]);
                                psrc += 1;
                                if (j >= 0) {
                                    iw[pdst] = pe[static_cast<size_t>(j)];
                                    pe[static_cast<size_t>(j)] = static_cast<Idx>(pdst);
                                    pdst += 1;
                                    Idx lenj = static_cast<Idx>(len[static_cast<size_t>(j)]);
                                    // Copy from source to destination.
                                    for (Idx knt3 = 0; knt3 <= lenj - 2; ++knt3) {
                                        iw[pdst] = iw[psrc];
                                        pdst += 1;
                                        psrc += 1;
                                    }
                                }
                            }

                            // Move the new partially-constructed element.
                            size_t p1 = pdst;
                            psrc = static_cast<size_t>(pme1);
                            while (psrc <= pfree - 1) {
                                iw[pdst] = iw[psrc];
                                pdst += 1;
                                psrc += 1;
                            }
                            pme1 = static_cast<Idx>(p1);
                            pfree = pdst;
                            pj = pe[static_cast<size_t>(e)];
                            p = pe[static_cast<size_t>(me)];
                        }

                        // i is a principal variable not yet placed in Lme
                        // store i in new list.

                        // Flag i as being in Lme by negating Nv[i].
                        degme += nvi;
                        nv[static_cast<size_t>(i)] = -nvi;
                        iw[pfree] = i;
                        pfree += 1;

                        // Remove variable i from degree link list.

                        Idx ilast = last[static_cast<size_t>(i)]; // Entry in link list preceding i.
                        inext = next[static_cast<size_t>(i)];

                        if (inext != EMPTY) {
                            last[static_cast<size_t>(inext)] = ilast;
                        }
                        if (ilast != EMPTY) {
                            next[static_cast<size_t>(ilast)] = inext;
                        } else {
                            // i is at the head of the degree list.
                            head[degree[static_cast<size_t>(i)]] = inext;
                        }
                    }
                }

                if (e != me) {
                    // Set tree pointer and flag to indicate element e is
                    // absorbed into new element me (the parent of e is me).
                    pe[static_cast<size_t>(e)] = flip(me);
                    w[static_cast<size_t>(e)] = 0;
                }
            }

            pme2 = static_cast<Idx>(pfree) - 1;
        }

        // me has now been converted into an element in Iw[pme1..pme2]

        // degme holds the external degree of new element.
        degree[static_cast<size_t>(me)] = static_cast<size_t>(degme);
        pe[static_cast<size_t>(me)] = pme1;
        len[static_cast<size_t>(me)] = static_cast<size_t>(pme2 - pme1 + 1);

        e_len[static_cast<size_t>(me)] = flip(nvpiv + degme);
        // flip(Elen(me)) is now the degree of pivot (including diagonal part).

        // Make sure that wflg is not too large.

        // With the current value of wflg, wflg+n must not cause integer overflow.

        wflg = clear_flag(wflg, wbig, w, n);

        // compute(W [e] - wflg) = |Le\Lme| for all elements.

        // Scan 1:  compute the external degrees of previous elements with
        // respect to the current element. That is:
        //       (W [e] - wflg) = |Le \ Lme|
        // for each element e that appears in any supervariable in Lme.

        for (Idx pme = pme1; pme <= pme2; ++pme) {
            Idx i = iw[static_cast<size_t>(pme)];

            Idx eln = e_len[static_cast<size_t>(i)]; // Length, Elen[...], of an element list.

            if (eln > 0) {
                // Note that Nv[i] has been negated to denote i in Lme:
                Idx nvi = -nv[static_cast<size_t>(i)];

                size_t wnvi = wflg - static_cast<size_t>(nvi);
                Idx pend = pe[static_cast<size_t>(i)] + eln - 1;
                for (Idx p = pe[static_cast<size_t>(i)]; p <= pend; ++p) {
                    Idx e = iw[static_cast<size_t>(p)];

                    size_t we = w[static_cast<size_t>(e)];

                    if (we >= wflg) {
                        // Unabsorbed element e has been seen in this loop.
                        we -= static_cast<size_t>(nvi);
                    } else if (we != 0) {
                        // e is an unabsorbed element.
                        // This is the first we have seen e in all of Scan 1.
                        we = degree[static_cast<size_t>(e)] + wnvi;
                    }
                    w[static_cast<size_t>(e)] = we;
                }
            }
        }

        // Degree update and element absorption.

        // Scan 2:  for each i in Lme, sum up the degree of Lme (which is
        // degme), plus the sum of the external degrees of each Le for the
        // elements e appearing within i, plus the supervariables in i.
        // Place i in hash list.

        for (Idx pme = pme1; pme <= pme2; ++pme) {
            Idx i = iw[static_cast<size_t>(pme)];

            Idx p1 = pe[static_cast<size_t>(i)];
            Idx p2 = p1 + e_len[static_cast<size_t>(i)] - 1;
            Idx pn = p1;
            hash = 0;
            deg = 0;

            // scan the element list associated with supervariable i .

            // UMFPACK/MA38-style approximate degree:
            if (aggressive != 0) {
                for (Idx p = p1; p <= p2; ++p) {
                    Idx e = iw[static_cast<size_t>(p)];

                    size_t we = w[static_cast<size_t>(e)];
                    if (we != 0) {
                        // e is an unabsorbed element.
                        size_t dext = we - wflg; // External degree, |Le \ Lme|, of element e.
                        if (dext > 0) {
                            deg += dext;
                            iw[static_cast<size_t>(pn)] = e;
                            pn += 1;
                            hash += static_cast<uint32_t>(e);
                        } else {
                            // External degree of e is zero, absorb e into me.
                            pe[static_cast<size_t>(e)] = flip(me);
                            w[static_cast<size_t>(e)] = 0;
                        }
                    }
                }
            } else {
                for (Idx p = p1; p <= p2; ++p) {
                    Idx e = iw[static_cast<size_t>(p)];
                    size_t we = w[static_cast<size_t>(e)];
                    if (we != 0) {
                        // e is an unabsorbed element.
                        size_t dext = we - wflg;
                        deg += dext;
                        iw[static_cast<size_t>(pn)] = e;
                        pn += 1;
                        hash += static_cast<uint32_t>(e);
                    }
                }
            }

            // Count the number of elements in i (including me):
            e_len[static_cast<size_t>(i)] = pn - p1 + 1;

            // Scan the supervariables in the list associated with i.

            // The bulk of the AMD run time is typically spent in this loop,
            // particularly if the matrix has many dense rows that are not
            // removed prior to ordering.
            Idx p3 = pn;
            Idx p4 = p1 + static_cast<Idx>(len[static_cast<size_t>(i)]);
            for (Idx p = p2 + 1; p < p4; ++p) {
                Idx j = iw[static_cast<size_t>(p)];

                Idx nvj = nv[static_cast<size_t>(j)];
                if (nvj > 0) {
                    // j is unabsorbed, and not in Lme.
                    // Add to degree and add to new list.
                    deg += static_cast<size_t>(nvj);
                    iw[static_cast<size_t>(pn)] = j;
                    pn += 1;
                    hash += static_cast<uint32_t>(j);
                }
            }

            // Update the degree and check for mass elimination.

            if (e_len[static_cast<size_t>(i)] == 1 && p3 == pn) {
                // Mass elimination

                // There is nothing left of this node except for an edge to
                // the current pivot element. Elen [i] is 1, and there are
                // no variables adjacent to node i. Absorb i into the
                // current pivot element, me.
                pe[static_cast<size_t>(i)] = flip(me);
                Idx nvi = -nv[static_cast<size_t>(i)];
                degme -= nvi;
                nvpiv += nvi;
                nel += static_cast<size_t>(nvi);
                nv[static_cast<size_t>(i)] = 0;
                e_len[static_cast<size_t>(i)] = EMPTY;
            } else {
                // Update the upper-bound degree of i.

                // The following degree does not yet include the size
                // of the current element, which is added later:

                degree[static_cast<size_t>(i)] = std::min(degree[static_cast<size_t>(i)], deg);

                // Add me to the list for i.

                // Move first supervariable to end of list.
                iw[static_cast<size_t>(pn)] = iw[static_cast<size_t>(p3)];
                // Move first element to end of element part of list.
                iw[static_cast<size_t>(p3)] = iw[static_cast<size_t>(p1)];
                // Add new element, me, to front of list.
                iw[static_cast<size_t>(p1)] = me;
                // Store the new length of the list in Len[i].
                len[static_cast<size_t>(i)] = static_cast<size_t>(pn - p1 + 1);

                // Place in hash bucket. Save hash key of i in Last[i].

                hash %= static_cast<uint32_t>(n);

                // If the Hhead array is not used:
                Idx j = head[hash];
                if (j <= EMPTY) {
                    // Degree list is empty, hash head is flip(j).
                    next[static_cast<size_t>(i)] = flip(j);
                    head[hash] = flip(i);
                } else {
                    // Degree list is not empty, use Last [Head[hash]] as hash head.
                    next[static_cast<size_t>(i)] = last[static_cast<size_t>(j)];
                    last[static_cast<size_t>(j)] = i;
                }

                last[static_cast<size_t>(i)] = static_cast<Idx>(hash);
            }
        }

        degree[static_cast<size_t>(me)] = static_cast<size_t>(degme);

        // Clear the counter array, W [...], by incrementing wflg.

        // Make sure that wflg+n does not cause integer overflow.
        lemax = std::max(lemax, static_cast<size_t>(degme));
        wflg += lemax;
        wflg = clear_flag(wflg, wbig, w, n);
        // at this point, W[0..n-1] < wflg holds

        /* Supervariable Detection */

        for (Idx pme = pme1; pme <= pme2; ++pme) {
            Idx i = iw[static_cast<size_t>(pme)];

            if (nv[static_cast<size_t>(i)] < 0) {
                // i is a principal variable in Lme.

                // Examine all hash buckets with 2 or more variables. We do
                // this by examing all unique hash keys for supervariables in
                // the pattern Lme of the current element, me.

                // Let i = head of hash bucket, and empty the hash bucket.
                hash = static_cast<uint32_t>(last[static_cast<size_t>(i)]);

                // If Hhead array is not used:
                Idx j = head[hash];
                if (j == EMPTY) {
                    // hash bucket and degree list are both empty.
                    i = EMPTY;
                } else if (j < EMPTY) {
                    // Degree list is empty.
                    i = flip(j);
                    head[hash] = EMPTY;
                } else {
                    // Degree list is not empty, restore Last[j] of head j.
                    i = last[static_cast<size_t>(j)];
                    last[static_cast<size_t>(j)] = EMPTY;
                }

                while (i != EMPTY && next[static_cast<size_t>(i)] != EMPTY) {
                    // This bucket has one or more variables following i.
                    // scan all of them to see if i can absorb any entries
                    // that follow i in hash bucket. Scatter i into w.

                    size_t ln = len[static_cast<size_t>(i)];
                    Idx eln = e_len[static_cast<size_t>(i)];

                    // Do not flag the first element in the list(me).
                    Idx pend = pe[static_cast<size_t>(i)] + static_cast<Idx>(ln) - 1;
                    for (Idx p = pe[static_cast<size_t>(i)] + 1; p <= pend; ++p) {
                        w[static_cast<size_t>(iw[static_cast<size_t>(p)])] = wflg;
                    }

                    // Scan every other entry j following i in bucket.

                    Idx jlast = i;
                    j = next[static_cast<size_t>(i)];

                    while (j != EMPTY) {
                        // Check if j and i have identical nonzero pattern.

                        // Check if i and j have the same Len and Elen.
                        bool ok =
                            (len[static_cast<size_t>(j)] == ln) && (e_len[static_cast<size_t>(j)] == eln);
                        // Skip the first element in the list(me).
                        Idx jend = pe[static_cast<size_t>(j)] + static_cast<Idx>(ln) - 1;
                        for (Idx p = pe[static_cast<size_t>(j)] + 1; p <= jend; ++p) {
                            if (w[static_cast<size_t>(iw[static_cast<size_t>(p)])] != wflg) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            // Found it: j can be absorbed into i.
                            pe[static_cast<size_t>(j)] = flip(i);
                            // Both Nv[i] and Nv[j] are negated since they
                            // are in Lme, and the absolute values of each
                            // are the number of variables in i and j:
                            nv[static_cast<size_t>(i)] += nv[static_cast<size_t>(j)];
                            nv[static_cast<size_t>(j)] = 0;
                            e_len[static_cast<size_t>(j)] = EMPTY;
                            // Delete j from hash bucket.
                            j = next[static_cast<size_t>(j)];
                            next[static_cast<size_t>(jlast)] = j;
                        } else {
                            // j cannot be absorbed into i.
                            jlast = j;
                            j = next[static_cast<size_t>(j)];
                        }
                    }

                    // No more variables can be absorbed into i:
                    // go to next i in bucket and clear flag array.

                    wflg += 1;
                    i = next[static_cast<size_t>(i)];
                }
            }
        }

        // Restore degree lists and remove nonprincipal supervariables from element.

        Idx p = pme1;
        size_t nleft = n - nel;
        for (Idx pme = pme1; pme <= pme2; ++pme) {
            Idx i = iw[static_cast<size_t>(pme)];

            Idx nvi = -nv[static_cast<size_t>(i)];
            if (nvi > 0) {
                // i is a principal variable in Lme.
                // Restore Nv[i] to signify that i is principal.
                nv[static_cast<size_t>(i)] = nvi;

                // Compute the external degree (add size of current element).

                deg = degree[static_cast<size_t>(i)] + static_cast<size_t>(degme) -
                      static_cast<size_t>(nvi);
                deg = std::min(deg, nleft - static_cast<size_t>(nvi));

                // Place the supervariable at the head of the degree list.

                inext = head[deg];
                if (inext != EMPTY) {
                    last[static_cast<size_t>(inext)] = i;
                }
                next[static_cast<size_t>(i)] = inext;
                last[static_cast<size_t>(i)] = EMPTY;
                head[deg] = i;

                // Save the new degree, and find the minimum degree.

                mindeg = std::min(mindeg, deg);
                degree[static_cast<size_t>(i)] = deg;

                // Place the supervariable in the element pattern.

                iw[static_cast<size_t>(p)] = i;
                p += 1;
            }
        }

        // Finalize the new element.

        nv[static_cast<size_t>(me)] = nvpiv;
        // Save the length of the list for the new element me.
        len[static_cast<size_t>(me)] = static_cast<size_t>(p - pme1);
        if (len[static_cast<size_t>(me)] == 0) {
            // There is nothing left of the current pivot element.
            // It is a root of the assembly tree.
            pe[static_cast<size_t>(me)] = EMPTY;
            w[static_cast<size_t>(me)] = 0;
        }
        if (elenme != 0) {
            // Element was not constructed in place: deallocate part of
            // it since newly nonprincipal variables may have been removed.
            pfree = static_cast<size_t>(p);
        }

        // The new element has nvpiv pivots and the size of the contribution
        // block for a multifrontal method is degme-by-degme, not including
        // the "dense" rows/columns.

        {
            Idx f = nvpiv;
            Idx r = degme + ndense;
            dmax = std::max(dmax, static_cast<size_t>(f + r));

            // Number of nonzeros in L (excluding the diagonal).
            size_t lnzme = static_cast<size_t>(f * r + (f - 1) * f / 2);
            lnz += lnzme;

            // Number of divide operations for LDL' and for LU.
            ndiv += lnzme;

            // Number of multiply-subtract pairs for LU.
            size_t s = static_cast<size_t>(f * r * r + r * (f - 1) * f + (f - 1) * f * (2 * f - 1) / 6);
            nms_lu += s;

            // Number of multiply-subtract pairs for LDL'.
            nms_ldl += (s + lnzme) / 2;
        }
    }

    // Done selecting pivots.

    {
        // Count the work to factorize the ndense-by-ndense submatrix.
        Idx f = ndense;
        dmax = std::max(dmax, static_cast<size_t>(ndense));

        // Number of nonzeros in L (excluding the diagonal).
        size_t lnzme = static_cast<size_t>((f - 1) * f / 2);
        lnz += lnzme;

        // Number of divide operations for LDL' and for LU.
        ndiv += lnzme;

        // Number of multiply-subtract pairs for LU.
        size_t s = static_cast<size_t>((f - 1) * f * (2 * f - 1) / 6);
        nms_lu += s;

        // Number of multiply-subtract pairs for LDL'.
        nms_ldl += (s + lnzme) / 2;

        // Number of nz's in L (excl. diagonal).
        info.lnz = lnz;

        // Number of divide ops for LU and LDL'.
        info.n_div = ndiv;

        // Number of multiply-subtract pairs for LDL'.
        info.n_mult_subs_ldl = nms_ldl;

        // Number of multiply-subtract pairs for LU.
        info.n_mult_subs_lu = nms_lu;

        // Number of "dense" rows/columns.
        info.n_dense = static_cast<size_t>(ndense);

        // Largest front is dmax-by-dmax.
        info.d_max = dmax;

        // Number of garbage collections in AMD.
        info.n_cmp_a = ncmpa;

        // Successful ordering.
        info.status = Status::OK;
    }

    /* Post-ordering */

    // Restore Pe.
    for (size_t i = 0; i < n; ++i) {
        pe[i] = flip(pe[i]);
    }

    // Restore Elen, for output information, and for postordering.
    for (size_t i = 0; i < n; ++i) {
        e_len[i] = flip(e_len[i]);
    }

    // Now the parent of j is Pe[j], or EMPTY if j is a root. Elen[e] > 0
    // is the size of element e. Elen [i] is EMPTY for unordered variable i.

    // Compress the paths of the variables.

    for (size_t i = 0; i < n; ++i) {
        if (nv[i] == 0) {
            // i is an un-ordered row. Traverse the tree from i until
            // reaching an element, e. The element, e, was the principal
            // supervariable of i and all nodes in the path from i to when e
            // was selected as pivot.

            Idx j = pe[i];
            if (j == EMPTY) {
                // Skip a dense variable. It has no parent.
                continue;
            }

            // while (j is a variable)
            while (nv[static_cast<size_t>(j)] == 0) {
                j = pe[static_cast<size_t>(j)];
            }
            // Got to an element e.
            Idx e = j;

            // Traverse the path again from i to e, and compress the path
            // (all nodes point to e). Path compression allows this code to
            // compute in O(n) time.

            j = static_cast<Idx>(i);
            // while (j is a variable)
            while (nv[static_cast<size_t>(j)] == 0) {
                Idx jnext = pe[static_cast<size_t>(j)];
                pe[static_cast<size_t>(j)] = e;
                j = jnext;
            }
        }
    }

    // postorder the assembly tree
    std::vector<Idx> postorder_order /*w*/ = amd_postorder(n, pe, nv, e_len);

    // Compute output permutation and inverse permutation.

    // W[e] = k means that element e is the kth element in the new
    // order. e is in the range 0 to n-1, and k is in the range 0 to
    // the number of elements. Use Head for inverse order.

    for (size_t k = 0; k < n; ++k) {
        head[k] = EMPTY;
        next[k] = EMPTY;
    }
    for (size_t e = 0; e < n; ++e) {
        Idx k = postorder_order[e];
        if (k != EMPTY) {
            head[static_cast<size_t>(k)] = static_cast<Idx>(e);
        }
    }

    // Construct output inverse permutation in Next, and permutation in Last.
    nel = 0;
    for (size_t k = 0; k < n; ++k) {
        Idx e = head[k];
        if (e == EMPTY) {
            break;
        }
        next[static_cast<size_t>(e)] = static_cast<Idx>(nel);
        nel += static_cast<size_t>(nv[static_cast<size_t>(e)]);
    }

    // Order non-principal variables (dense, & those merged into supervar's).
    for (size_t i = 0; i < n; ++i) {
        if (nv[i] == 0) {
            Idx e = pe[i];
            if (e != EMPTY) {
                // This is an unordered variable that was merged
                // into element e via supernode detection or mass
                // elimination of i when e became the pivot element.
                // Place i in order just before e.
                next[i] = next[static_cast<size_t>(e)];
                next[static_cast<size_t>(e)] += 1;
            } else {
                // This is a dense unordered variable, with no parent.
                // Place it last in the output order.
                next[i] = static_cast<Idx>(nel);
                nel += 1;
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        Idx k = next[i];
        last[static_cast<size_t>(k)] = static_cast<Idx>(i);
    }

    return Amd2Result{std::move(nv), std::move(next), std::move(last), std::move(e_len)};
}

// ---------------------------------------------------------------------------
// amd_1.rs
// ---------------------------------------------------------------------------

std::pair<std::vector<Idx>, std::vector<Idx>> amd_1(size_t n, const std::vector<Idx>& a_p,
                                                    const std::vector<Idx>& a_i,
                                                    std::vector<size_t>& len, size_t iwlen,
                                                    const Control& control, Info& info) {
    // Construct the matrix for amd_2.

    std::vector<Idx> p_e(n, 0);
    std::vector<size_t> s_p(n, 0);
    std::vector<size_t> t_p(n, 0);
    std::vector<Idx> i_w(iwlen, 0);

    // Construct the pointers for A+A'.

    size_t pfree = 0;
    for (size_t j = 0; j < n; ++j) {
        p_e[j] = static_cast<Idx>(pfree);
        s_p[j] = pfree;
        pfree += len[j];
    }

    // Note that this restriction on iwlen is slightly more restrictive than
    // what is strictly required in amd_2. amd_2 can operate with no elbow
    // room at all, but it will be very slow. For better performance, at
    // least size-n elbow room is enforced.

    for (size_t k = 0; k < n; ++k) {
        size_t p1 = static_cast<size_t>(a_p[k]);
        size_t p2 = static_cast<size_t>(a_p[k + 1]);

        // Construct A+A'.
        size_t p = p1;
        while (p < p2) {
            // Scan the upper triangular part of A.
            size_t j = static_cast<size_t>(a_i[p]);
            if (j < k) {
                // Entry A(j,k) in the strictly upper triangular part.
                i_w[s_p[j]] = static_cast<Idx>(k);
                s_p[j] += 1;

                i_w[s_p[k]] = static_cast<Idx>(j);
                s_p[k] += 1;

                p += 1;
            } else if (j == k) {
                // Skip the diagonal.
                p += 1;
                break;
            } else {
                // j > k
                // First entry below the diagonal.
                break;
            }

            // Scan lower triangular part of A, in column j until reaching
            // row k. Start where last scan left off.
            size_t pj = t_p[j];
            size_t pj2 = static_cast<size_t>(a_p[j + 1]);
            while (pj < pj2) {
                size_t i = static_cast<size_t>(a_i[pj]);
                if (i < k) {
                    // A (i,j) is only in the lower part, not in upper.
                    i_w[s_p[i]] = static_cast<Idx>(j);
                    s_p[i] += 1;

                    i_w[s_p[j]] = static_cast<Idx>(i);
                    s_p[j] += 1;

                    pj += 1;
                } else if (i == k) {
                    // Entry A(k,j) in lower part and A(j,k) in upper.
                    pj += 1;
                    break;
                } else {
                    // i > k
                    // Consider this entry later, when k advances to i.
                    break;
                }
            }
            t_p[j] = pj;
        }
        t_p[k] = p;
    }

    // Clean up, for remaining mismatched entries.
    for (size_t j = 0; j < n; ++j) {
        size_t p2 = static_cast<size_t>(a_p[j + 1]);
        for (size_t pj = t_p[j]; pj < p2; ++pj) {
            size_t i = static_cast<size_t>(a_i[pj]);

            // A(i,j) is only in the lower part, not in upper.
            i_w[s_p[i]] = static_cast<Idx>(j);
            s_p[i] += 1;

            i_w[s_p[j]] = static_cast<Idx>(i);
            s_p[j] += 1;
        }
    }

    // Tp and Sp no longer needed.

    // Order the matrix.
    Amd2Result res = amd_2(n, p_e, i_w, len, iwlen, pfree, control, info);

    return {std::move(res.p), std::move(res.p_inv)};
}

// ---------------------------------------------------------------------------
// post_tree.rs
// ---------------------------------------------------------------------------

size_t amd_post_tree(size_t root, size_t k, std::vector<Idx>& child, // input, undefined on output
                     const std::vector<Idx>& sibling,                // input, not modified
                     std::vector<Idx>& postorder_order,              // output
                     std::vector<Idx>& stack, size_t nn) {

    // Non-recursive version, using an explicit stack.

    // Push root on the stack.
    Idx head = 0;
    stack[0] = static_cast<Idx>(root);

    while (head >= 0) {
        // Get head of stack.
        Idx i = stack[static_cast<size_t>(head)];

        if (child[static_cast<size_t>(i)] != EMPTY) {
            // The children of i are not yet ordered
            // push each child onto the stack in reverse order
            // so that small ones at the head of the list get popped first
            // and the biggest one at the end of the list gets popped last.
            Idx f = child[static_cast<size_t>(i)];
            while (f != EMPTY) {
                head += 1;
                f = sibling[static_cast<size_t>(f)];
            }
            Idx h = head;
            f = child[static_cast<size_t>(i)];
            while (f != EMPTY) {
                stack[static_cast<size_t>(h)] = f;
                h -= 1;
                f = sibling[static_cast<size_t>(f)];
            }

            // Delete child list so that i gets ordered next time we see it.
            child[static_cast<size_t>(i)] = EMPTY;
        } else {
            // The children of i (if there were any) are already ordered
            // remove i from the stack and order it. Front i is kth front.
            head -= 1;
            postorder_order[static_cast<size_t>(i)] = static_cast<Idx>(k);
            k += 1;
        }
    }

    return k;
}

// ---------------------------------------------------------------------------
// postorder.rs
// ---------------------------------------------------------------------------

std::vector<Idx> amd_postorder(size_t nn, const std::vector<Idx>& parent,
                               const std::vector<Idx>& nv, const std::vector<Idx>& f_size) {
    // output
    std::vector<Idx> postorder_order(nn, 0);

    // local workspace
    std::vector<Idx> child(nn, 0);
    std::vector<Idx> sibling(nn, 0);

    for (size_t j = 0; j < nn; ++j) {
        child[j] = EMPTY;
        sibling[j] = EMPTY;
    }

    // Place the children in link lists - bigger elements tend to be last.
    Idx j = static_cast<Idx>(nn) - 1;
    while (j >= 0) {
        if (nv[static_cast<size_t>(j)] > 0) {
            // This is an element.
            Idx p = parent[static_cast<size_t>(j)];
            if (p != EMPTY) {
                // Place the element in link list of the children its parent
                // bigger elements will tend to be at the end of the list.
                sibling[static_cast<size_t>(j)] = child[static_cast<size_t>(p)];
                child[static_cast<size_t>(p)] = j;
            }
        }
        j -= 1;
    }

    // Place the largest child last in the list of children for each node.
    for (size_t i = 0; i < nn; ++i) {
        if (nv[i] > 0 && child[i] != EMPTY) {
            // Find the biggest element in the child list.
            Idx fprev = EMPTY;
            Idx maxfrsize = EMPTY;
            Idx bigfprev = EMPTY;
            Idx bigf = EMPTY;

            Idx f = child[i];
            while (f != EMPTY) {
                Idx frsize = f_size[static_cast<size_t>(f)];
                if (frsize >= maxfrsize) {
                    // This is the biggest seen so far.
                    maxfrsize = frsize;
                    bigfprev = fprev;
                    bigf = f;
                }
                fprev = f;

                f = sibling[static_cast<size_t>(f)];
            }

            Idx fnext = sibling[static_cast<size_t>(bigf)];

            if (fnext != EMPTY) {
                // If fnext is EMPTY then bigf is already at the end of list.

                if (bigfprev == EMPTY) {
                    // Delete bigf from the element of the list.
                    child[i] = fnext;
                } else {
                    // Delete bigf from the middle of the list.
                    sibling[static_cast<size_t>(bigfprev)] = fnext;
                }

                // Put bigf at the end of the list.
                sibling[static_cast<size_t>(bigf)] = EMPTY;

                sibling[static_cast<size_t>(fprev)] = bigf;
            }
        }
    }

    // Postorder the assembly tree.
    for (size_t i = 0; i < nn; ++i) {
        postorder_order[i] = EMPTY;
    }

    size_t k = 0;
    std::vector<Idx> stack(nn, 0);
    for (size_t i = 0; i < nn; ++i) {
        if (parent[i] == EMPTY && nv[i] > 0) {
            // Root of assembly tree.
            k = amd_post_tree(i, k, child, sibling, postorder_order, stack, nn);
        }
    }

    return postorder_order;
}

} // namespace

// ---------------------------------------------------------------------------
// lib.rs: order
// ---------------------------------------------------------------------------

OrderResult order(size_t n, std::span<const size_t> Ap, std::span<const size_t> Ai,
                  const Control& control) {
    Info info;
    info.n = n;

    OrderResult result;

    if (n == 0) {
        result.info = info;
        return result;
    }

    // Convert the size_t inputs to the signed internal index type.
    std::vector<Idx> a_p(Ap.begin(), Ap.end());
    std::vector<Idx> a_i(Ai.begin(), Ai.end());

    size_t nz = static_cast<size_t>(a_p[n]);
    info.nz = nz;

    // Check the input matrix.
    Status status = amd_valid(n, n, a_p, a_i);
    if (status == Status::Invalid) {
        throw std::runtime_error("amd::order: invalid matrix (Status::Invalid)");
    }

    std::vector<Idx> c_p;
    std::vector<Idx> c_i;
    if (status == Status::OkButJumbled) {
        // Sort the input matrix and remove duplicate entries.
        auto rp_ri = amd_preprocess(n, a_p, a_i); // R = A'.
        c_p = std::move(rp_ri.first);
        c_i = std::move(rp_ri.second);
    } else {
        // Order the input matrix as-is. No need to compute R = A' first.
        c_p = a_p;
        c_i = a_i;
    }

    // Determine the symmetry and count off-diagonal nonzeros in A+A'.
    auto aat_result = amd_aat(n, c_p, c_i, info);
    size_t nzaat = aat_result.first;
    std::vector<size_t> len = std::move(aat_result.second);

    size_t iwlen = nzaat + (nzaat / 5) + n; // Space for matrix + elbow room.

    // Order the matrix.
    auto p_pinv = amd_1(n, c_p, c_i, len, iwlen, control, info);

    info.status = status;

    result.perm.reserve(n);
    result.iperm.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        result.perm.push_back(static_cast<size_t>(p_pinv.first[k]));
        result.iperm.push_back(static_cast<size_t>(p_pinv.second[k]));
    }
    result.info = info;

    return result;
}

} // namespace amd
} // namespace clarabel
