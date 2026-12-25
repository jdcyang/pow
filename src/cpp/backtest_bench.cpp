// Extended rolling backtest: BCZ DRMV (with RWPI radius) and benchmarks.
// Models per window (120-month training, monthly rebalance):
//   mv      classical Markowitz, target rho = mean(mu_hat)          (QP)
//   drmv    BCZ DRMV, RWPI radius via stationary bootstrap q95      (SOCP)
//   ff3     Markowitz with Fama-French 3-factor covariance          (QP)
//   gi      Goldfarb-Iyengar robust (ellipsoidal mean uncertainty)  (QP+SOC)
//   gmv     global minimum variance                                 (QP)
//   eqw     1/N equal weight                                        (no solve)
//
// Usage: backtest_bench <returns.csv> <out.csv> [rf.csv]
#include "clarabel/clarabel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <unordered_map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace clarabel;

// ---------- data ----------
static std::vector<std::vector<double>> load_csv(const std::string &path,
                                                 std::vector<int> &dates) {
    std::ifstream in(path);
    std::string line;
    bool in_data = false;
    std::vector<std::vector<double>> rows;
    while (std::getline(in, line)) {
        if (!in_data) {
            if (line.size() > 5 && line[0] == ',')
                in_data = true;
            continue;
        }
        if (line.empty() || !std::isdigit(line[0]))
            break;
        std::stringstream ss(line);
        std::string tok;
        std::getline(ss, tok, ',');
        int date = std::stoi(tok);
        std::vector<double> row;
        bool missing = false;
        while (std::getline(ss, tok, ',')) {
            double v = std::stod(tok);
            if (v <= -99.0)
                missing = true;
            row.push_back(v / 100.0);
        }
        if (!missing) {
            dates.push_back(date);
            rows.push_back(std::move(row));
        }
    }
    return rows;
}

// ---------- stats ----------
static void mean_cov(const std::vector<std::vector<double>> &R, size_t t0,
                     size_t t1, std::vector<double> &mu,
                     std::vector<double> &cov) {
    size_t n = t1 - t0, d = R[0].size();
    mu.assign(d, 0.0);
    for (size_t t = t0; t < t1; ++t)
        for (size_t j = 0; j < d; ++j)
            mu[j] += R[t][j];
    for (auto &v : mu)
        v /= (double)n;
    cov.assign(d * d, 0.0);
    for (size_t t = t0; t < t1; ++t)
        for (size_t i = 0; i < d; ++i)
            for (size_t j = 0; j < d; ++j)
                cov[i * d + j] += (R[t][i] - mu[i]) * (R[t][j] - mu[j]);
    for (auto &v : cov)
        v /= (double)(n - 1);
}

static bool cholesky(std::vector<double> &L, const std::vector<double> &cov,
                     size_t d) {
    double avg = 0.0;
    for (size_t i = 0; i < d; ++i)
        avg += cov[i * d + i];
    avg /= (double)d;
    for (double jit = 0;; jit = jit == 0 ? 1e-10 : jit * 10) {
        if (jit > 1e-2)
            return false;
        std::vector<double> A(cov);
        for (size_t i = 0; i < d; ++i)
            A[i * d + i] += jit * avg;
        L.assign(d * d, 0.0);
        bool ok = true;
        for (size_t j = 0; j < d && ok; ++j) {
            for (size_t k = 0; k <= j; ++k) {
                double s = A[j * d + k];
                for (size_t m = 0; m < k; ++m)
                    s -= L[j * d + m] * L[k * d + m];
                if (j == k) {
                    if (s <= 0) {
                        ok = false;
                        break;
                    }
                    L[j * d + j] = std::sqrt(s);
                } else {
                    L[j * d + k] = s / L[k * d + k];
                }
            }
        }
        if (ok)
            return true;
    }
}

// ---------- solvers ----------
struct Sol {
    std::vector<double> x;
    SolverStatus status;
    uint32_t iters;
};

static Sol solve_qp_eq(const std::vector<double> &cov,
                       const std::vector<double> &mu, double rho,
                       bool with_target) {
    size_t d = mu.size(), m = with_target ? 2 : 1;
    std::vector<size_t> P_colptr, P_rowval;
    std::vector<double> P_nzval;
    for (size_t j = 0; j < d; ++j) {
        P_colptr.push_back(P_nzval.size());
        for (size_t i = 0; i <= j; ++i) {
            P_rowval.push_back(i);
            P_nzval.push_back(2.0 * cov[i * d + j]);
        }
    }
    P_colptr.push_back(P_nzval.size());
    std::vector<size_t> A_colptr(d + 1), A_rowval(m * d);
    std::vector<double> A_nzval(m * d);
    for (size_t j = 0; j < d; ++j) {
        A_colptr[j] = m * j;
        A_rowval[m * j] = 0;
        A_nzval[m * j] = 1.0;
        if (with_target) {
            A_rowval[m * j + 1] = 1;
            A_nzval[m * j + 1] = mu[j];
        }
    }
    A_colptr[d] = m * d;
    std::vector<double> q(d, 0.0), b = {1.0, rho};
    b.resize(m);
    DefaultSettings settings;
    settings.verbose = false;
    DefaultSolver solver(
        CscMatrix(d, d, std::move(P_colptr), std::move(P_rowval),
                  std::move(P_nzval)),
        q,
        CscMatrix(m, d, std::move(A_colptr), std::move(A_rowval),
                  std::move(A_nzval)),
        b, {SupportedConeT::ZeroConeT(m)}, settings);
    solver.solve();
    return {solver.solution.x, solver.solution.status,
            solver.info.iterations};
}

// SOCP with two SOC blocks: min t+u s.t. t >= ||L'φ||, u >= s||φ||,
// 1'φ=1, μ'φ - u >= abar   (DRMV with radius sqrtδ = s)
static Sol solve_soc(const std::vector<double> &L,
                     const std::vector<double> &mu, double s,
                     double alpha_bar) {
    size_t d = mu.size(), N = d + 2;
    size_t t_idx = d, u_idx = d + 1;
    size_t m = 2 + (d + 1) + (d + 1);
    std::vector<size_t> A_colptr, A_rowval;
    std::vector<double> A_nzval;
    for (size_t j = 0; j < d; ++j) {
        A_colptr.push_back(A_rowval.size());
        A_rowval.push_back(0);
        A_nzval.push_back(1.0);
        A_rowval.push_back(1);
        A_nzval.push_back(-mu[j]);
        for (size_t i = 0; i <= j; ++i) {
            if (L[j * d + i] != 0.0) {
                A_rowval.push_back(2 + 1 + i);
                A_nzval.push_back(-L[j * d + i]);
            }
        }
        A_rowval.push_back(2 + (d + 1) + 1 + j);
        A_nzval.push_back(-s);
    }
    A_colptr.push_back(A_rowval.size());
    A_rowval.push_back(2);
    A_nzval.push_back(-1.0);
    A_colptr.push_back(A_rowval.size());
    A_rowval.push_back(1);
    A_nzval.push_back(1.0);
    A_rowval.push_back(2 + (d + 1));
    A_nzval.push_back(-1.0);
    A_colptr.push_back(A_rowval.size());
    std::vector<size_t> P_colptr(N + 1, 0);
    std::vector<double> q(N, 0.0);
    q[t_idx] = 1.0;
    q[u_idx] = 1.0;
    std::vector<double> b(m, 0.0);
    b[0] = 1.0;
    b[1] = -alpha_bar;
    DefaultSettings settings;
    settings.verbose = false;
    DefaultSolver solver(
        CscMatrix(N, N, std::move(P_colptr), {}, {}), q,
        CscMatrix(m, N, std::move(A_colptr), std::move(A_rowval),
                  std::move(A_nzval)),
        b,
        {SupportedConeT::ZeroConeT(1), SupportedConeT::NonnegativeConeT(1),
         SupportedConeT::SecondOrderConeT(d + 1),
         SupportedConeT::SecondOrderConeT(d + 1)},
        settings);
    solver.solve();
    std::vector<double> x(solver.solution.x.begin(),
                          solver.solution.x.begin() + d);
    return {x, solver.solution.status, solver.info.iterations};
}

// GI robust: min t + φ'Σφ s.t. 1'φ=1, μ'φ - κ t ... wait simpler:
// min φ'Σφ  s.t. 1'φ=1, μ'φ - κ||L'φ|| >= rho  (ellipsoidal mean uncertainty)
// => QP + one SOC:  P = 2Σ, rows: 1'φ=1 (Zero), μ'φ - κ t_soc...
// variables (φ, t): obj φ'Σφ; constraints: 1'φ=1 (Zero);
//   μ'φ - κ t >= rho  -> row: -μ'φ + κ t <= -rho (Nonneg);
//   SOC: s = (t, L'φ) (SecondOrderCone d+1)
static Sol solve_gi(const std::vector<double> &L, const std::vector<double> &cov,
                    const std::vector<double> &mu, double rho, double kappa) {
    size_t d = mu.size(), N = d + 1;
    size_t t_idx = d;
    size_t m = 2 + (d + 1);
    std::vector<size_t> P_colptr, P_rowval;
    std::vector<double> P_nzval;
    for (size_t j = 0; j < d; ++j) {
        P_colptr.push_back(P_nzval.size());
        for (size_t i = 0; i <= j; ++i) {
            P_rowval.push_back(i);
            P_nzval.push_back(2.0 * cov[i * d + j]);
        }
    }
    P_colptr.push_back(P_nzval.size());
    P_colptr.push_back(P_nzval.size()); // t column empty
    std::vector<size_t> A_colptr, A_rowval;
    std::vector<double> A_nzval;
    for (size_t j = 0; j < d; ++j) {
        A_colptr.push_back(A_rowval.size());
        A_rowval.push_back(0);
        A_nzval.push_back(1.0);
        A_rowval.push_back(1);
        A_nzval.push_back(-mu[j]);
        for (size_t i = 0; i <= j; ++i) {
            if (L[j * d + i] != 0.0) {
                A_rowval.push_back(2 + 1 + i);
                A_nzval.push_back(-L[j * d + i]);
            }
        }
    }
    A_colptr.push_back(A_rowval.size()); // t column
    A_rowval.push_back(1);
    A_nzval.push_back(kappa);
    A_rowval.push_back(2);
    A_nzval.push_back(-1.0);
    A_colptr.push_back(A_rowval.size());
    std::vector<double> q(N, 0.0), b(m, 0.0);
    b[0] = 1.0;
    b[1] = -rho;
    DefaultSettings settings;
    settings.verbose = false;
    DefaultSolver solver(
        CscMatrix(N, N, std::move(P_colptr), std::move(P_rowval),
                  std::move(P_nzval)),
        q,
        CscMatrix(m, N, std::move(A_colptr), std::move(A_rowval),
                  std::move(A_nzval)),
        b,
        {SupportedConeT::ZeroConeT(1), SupportedConeT::NonnegativeConeT(1),
         SupportedConeT::SecondOrderConeT(d + 1)},
        settings);
    solver.solve();
    std::vector<double> x(solver.solution.x.begin(),
                          solver.solution.x.begin() + d);
    return {x, solver.solution.status, solver.info.iterations};
}

// ---------- RWPI radius via stationary bootstrap ----------
static double rwpi_radius(const std::vector<std::vector<double>> &R, size_t t0,
                          size_t t1, const std::vector<double> &mu,
                          const std::vector<double> &phi, int B = 64,
                          double pblock = 1.0 / 12.0, uint64_t seed = 7) {
    size_t n = t1 - t0, d = mu.size();
    double phi_norm = 0.0;
    for (double v : phi)
        phi_norm += v * v;
    phi_norm = std::sqrt(phi_norm);
    if (phi_norm < 1e-12)
        return 0.0;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> unif(t0, t1 - 1);
    std::geometric_distribution<size_t> geo(pblock);
    std::vector<double> errs;
    errs.reserve(B);
    for (int b = 0; b < B; ++b) {
        std::vector<double> mub(d, 0.0);
        size_t cnt = 0;
        while (cnt < n) {
            size_t t = unif(rng); // new random start for each block
            size_t len = 1 + geo(rng);
            for (size_t l = 0; l < len && cnt < n; ++l, ++cnt) {
                for (size_t j = 0; j < d; ++j)
                    mub[j] += R[t][j];
                t = t0 + (t - t0 + 1) % n;
            }
        }
        for (auto &v : mub)
            v /= (double)n;
        double e = 0.0;
        for (size_t j = 0; j < d; ++j)
            e += (mub[j] - mu[j]) * phi[j];
        errs.push_back(std::max(0.0, e / phi_norm));
    }
    std::sort(errs.begin(), errs.end());
    return errs[(size_t)(0.95 * (errs.size() - 1))];
}

// ---------- FF3 covariance ----------
static void ff3_cov(const std::vector<std::vector<double>> &R,
                    const std::vector<std::vector<double>> &F, size_t t0,
                    size_t t1, std::vector<double> &cov_out) {
    // factors: F rows = [mkt, smb, hml] excess-return vectors aligned with R
    size_t n = t1 - t0, d = R[0].size();
    // OLS per asset: r_i = a + B_i f + e;  B (d x 3)
    // build normal equations once: G = [1, mkt, smb, hml] (n x 4)
    double XtX[4][4] = {};
    for (size_t t = t0; t < t1; ++t) {
        double g[4] = {1.0, F[t][0], F[t][1], F[t][2]};
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                XtX[a][b] += g[a] * g[b];
    }
    // invert 4x4 (Gaussian elimination)
    double inv[4][8] = {};
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b)
            inv[a][b] = XtX[a][b];
        inv[a][4 + a] = 1.0;
    }
    for (int c = 0; c < 4; ++c) {
        int piv = c;
        for (int r2 = c + 1; r2 < 4; ++r2)
            if (std::abs(inv[r2][c]) > std::abs(inv[piv][c]))
                piv = r2;
        for (int b = 0; b < 8; ++b)
            std::swap(inv[c][b], inv[piv][b]);
        double d0 = inv[c][c];
        for (int b = 0; b < 8; ++b)
            inv[c][b] /= d0;
        for (int r2 = 0; r2 < 4; ++r2)
            if (r2 != c) {
                double fac = inv[r2][c];
                for (int b = 0; b < 8; ++b)
                    inv[r2][b] -= fac * inv[c][b];
            }
    }
    double XtXi[4][4];
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
            XtXi[a][b] = inv[a][4 + b];
    // factor covariance (3x3)
    double fmean[3] = {}, fcov[3][3] = {};
    for (size_t t = t0; t < t1; ++t)
        for (int a = 0; a < 3; ++a)
            fmean[a] += F[t][a];
    for (int a = 0; a < 3; ++a)
        fmean[a] /= (double)n;
    for (size_t t = t0; t < t1; ++t)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                fcov[a][b] += (F[t][a] - fmean[a]) * (F[t][b] - fmean[b]);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            fcov[a][b] /= (double)(n - 1);
    // per-asset B and residual variance; Σ_FF = B Fcov B' + Ψ
    std::vector<double> Bm(d * 3), psi(d);
    std::vector<double> beta(4);
    for (size_t j = 0; j < d; ++j) {
        double XtY[4] = {};
        for (size_t t = t0; t < t1; ++t) {
            double g[4] = {1.0, F[t][0], F[t][1], F[t][2]};
            for (int a = 0; a < 4; ++a)
                XtY[a] += g[a] * R[t][j];
        }
        for (int a = 0; a < 4; ++a) {
            beta[a] = 0.0;
            for (int b = 0; b < 4; ++b)
                beta[a] += XtXi[a][b] * XtY[b];
        }
        double rss = 0.0;
        for (size_t t = t0; t < t1; ++t) {
            double e = R[t][j] - (beta[0] + beta[1] * F[t][0] +
                                  beta[2] * F[t][1] + beta[3] * F[t][2]);
            rss += e * e;
        }
        psi[j] = rss / (double)(n - 4);
        Bm[j * 3] = beta[1];
        Bm[j * 3 + 1] = beta[2];
        Bm[j * 3 + 2] = beta[3];
    }
    cov_out.assign(d * d, 0.0);
    for (size_t i = 0; i < d; ++i)
        for (size_t j = 0; j < d; ++j) {
            double s = (i == j) ? psi[i] : 0.0;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    s += Bm[i * 3 + a] * fcov[a][b] * Bm[j * 3 + b];
            cov_out[i * d + j] = s;
        }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s returns.csv out.csv [factors.csv]\n",
                     argv[0]);
        return 1;
    }
    std::vector<int> dates;
    auto R = load_csv(argv[1], dates);
    size_t T = R.size(), d = R[0].size();
    std::fprintf(stderr, "loaded %zu months x %zu assets\n", T, d);

    // factors (Mkt-RF, SMB, HML, RF) — same layout; aligned to R's dates
    std::vector<std::vector<double>> Fal;
    std::vector<double> rf(T, 0.0);
    if (argc > 3) {
        std::vector<int> fdates;
        auto Ff = load_csv(argv[3], fdates);
        std::unordered_map<int, size_t> fmap;
        for (size_t i = 0; i < fdates.size(); ++i)
            fmap[fdates[i]] = i;
        Fal.assign(T, std::vector<double>(4, std::nan("")));
        for (size_t t = 0; t < T; ++t) {
            auto it = fmap.find(dates[t]);
            if (it != fmap.end())
                Fal[t] = Ff[it->second];
        }
        std::fprintf(stderr, "factors aligned: %zu rows\n", Fal.size());
    }

    const size_t W = 120;
    const int d0 = 200001, d1 = 201712;
    FILE *out = std::fopen(argv[2], "w");
    std::fprintf(out, "date,model,param,ret,turnover,norm2,status\n");

    std::vector<double> prev_mv(d, 0), prev_dr(d, 0), prev_ff(d, 0),
        prev_gi(d, 0), prev_gmv(d, 0), prev_eq(d, 0);

    for (size_t t = W; t < T; ++t) {
        if (dates[t] < d0)
            continue;
        if (dates[t] > d1)
            break;
        std::vector<double> mu, cov;
        mean_cov(R, t - W, t, mu, cov);
        double rho = std::accumulate(mu.begin(), mu.end(), 0.0) / (double)d;
        std::vector<double> L;
        cholesky(L, cov, d);

        auto record = [&](const char *model, double param,
                          const std::vector<double> &x,
                          std::vector<double> &prev, SolverStatus st) {
            double r = 0.0, tu = 0.0, nr = 0.0;
            for (size_t j = 0; j < d; ++j) {
                r += R[t][j] * x[j];
                tu += std::abs(x[j] - prev[j]);
                nr += x[j] * x[j];
            }
            std::fprintf(out, "%d,%s,%.6f,%.10e,%.6f,%.6f,%s\n", dates[t],
                         model, param, r, tu, std::sqrt(nr),
                         to_string(st));
            prev = x;
        };

        // mv
        Sol mv = solve_qp_eq(cov, mu, rho, true);
        record("mv", 0.0, mv.x, prev_mv, mv.status);
        double nmv = 0.0;
        for (double v : mv.x)
            nmv += v * v;
        nmv = std::sqrt(nmv);

        // drmv with RWPI radius
        double sd = rwpi_radius(R, t - W, t, mu, mv.x);
        double abar = rho - sd * nmv;
        Sol dr = solve_soc(L, mu, sd, abar);
        record("drmv_rwpi", sd, dr.x, prev_dr, dr.status);

        // gmv
        Sol gm = solve_qp_eq(cov, mu, rho, false);
        record("gmv", 0.0, gm.x, prev_gmv, gm.status);

        // eqw
        std::vector<double> eq(d, 1.0 / (double)d);
        record("eqw", 0.0, eq, prev_eq, SolverStatus::Solved);

        // gi robust, kappa = z0.95/sqrt(W)
        Sol gi = solve_gi(L, cov, mu, rho, 1.645 / std::sqrt((double)W));
        record("gi", 1.645 / std::sqrt((double)W), gi.x, prev_gi, gi.status);

        // ff3 covariance Markowitz
        if (argc > 3) {
            std::vector<double> covf;
            ff3_cov(R, Fal, t - W, t, covf);
            Sol fm = solve_qp_eq(covf, mu, rho, true);
            record("ff3", 0.0, fm.x, prev_ff, fm.status);
        }
        std::fflush(out);
        if (dates[t] % 10000 == 12)
            std::fprintf(stderr, "year %d done\n", dates[t] / 10000);
    }
    std::fclose(out);
    std::fprintf(stderr, "wrote %s\n", argv[2]);
    return 0;
}
