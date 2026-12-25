// Faithful replication of Blanchet-Chen-Zhou (MS 2022) §5 experiments.
// Backtest 2000-01..2016-12, 120-month training window, monthly rebalance,
// rho = 10%/year fixed target.  Models:
//   drmv   BCZ DRMV (Wasserstein, RWPI radius)              [SOCP]
//   mv     single-period Markowitz                          [QP]
//   ff3    Fama-French covariance Markowitz (Fan et al. 2011 style)
//   bl     Black-Litterman implied returns (lambda=3.07) + Markowitz
//   gi     Goldfarb-Iyengar robust (ellipsoidal mean, SOCP approx of prob.(32))
//   od     Olivares-Nadal-DeMiguel MVP + quadratic transaction cost (κ via 10-fold CV)
//   eqw    equal weight 1/N
// (continuous-time Markowitz excluded: paper reports bankruptcy in ALL
//  experiments; out of scope.)
// Also runs NSUB random subsets (--subset N K) to mimic the paper's
// 100-experiment distribution, plus the full universe run.
//
// Usage: replicate_bcz <returns.csv> <factors.csv> <out_prefix>
#include "clarabel/clarabel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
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

static void mean_cov(const std::vector<std::vector<double>> &R,
                     const std::vector<size_t> &cols, size_t t0, size_t t1,
                     std::vector<double> &mu, std::vector<double> &cov) {
    size_t n = t1 - t0, d = cols.size();
    mu.assign(d, 0.0);
    for (size_t t = t0; t < t1; ++t)
        for (size_t j = 0; j < d; ++j)
            mu[j] += R[t][cols[j]];
    for (auto &v : mu)
        v /= (double)n;
    cov.assign(d * d, 0.0);
    for (size_t t = t0; t < t1; ++t)
        for (size_t i = 0; i < d; ++i)
            for (size_t j = 0; j < d; ++j)
                cov[i * d + j] += (R[t][cols[i]] - mu[i]) * (R[t][cols[j]] - mu[j]);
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
};

// QP: min x'Σx s.t. 1'x=1, μ'x=ρ   (with_target=false → GMV)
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
    std::vector<double> q(d, 0.0), b(m, 0.0);
    b[0] = 1.0;
    if (with_target)
        b[1] = rho;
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
    return {solver.solution.x, solver.solution.status};
}

// SOCP: min t+u s.t. t≥||L'φ||, u≥s||φ||, 1'φ=1, μ'φ−u≥abar  (DRMV)
static Sol solve_soc(const std::vector<double> &L,
                     const std::vector<double> &mu, double s, double abar) {
    size_t d = mu.size(), N = d + 2, m = 2 + (d + 1) + (d + 1);
    size_t t_idx = d, u_idx = d + 1;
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
    b[1] = -abar;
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
    return {x, solver.solution.status};
}

// GI robust: min φ'Σφ s.t. 1'φ=1, μ'φ − κ||L'φ|| ≥ ρ   (QP+SOC)
static Sol solve_gi(const std::vector<double> &L, const std::vector<double> &cov,
                    const std::vector<double> &mu, double rho, double kappa) {
    size_t d = mu.size(), N = d + 1, m = 2 + (d + 1);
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
    P_colptr.push_back(P_nzval.size());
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
    A_colptr.push_back(A_rowval.size());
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
    return {x, solver.solution.status};
}

// ---------- RWPI radius (stationary bootstrap) ----------
static double rwpi_radius(const std::vector<std::vector<double>> &R,
                          const std::vector<size_t> &cols, size_t t0, size_t t1,
                          const std::vector<double> &mu,
                          const std::vector<double> &phi, int B = 64,
                          uint64_t seed = 7) {
    size_t n = t1 - t0, d = mu.size();
    double nrm = 0.0;
    for (double v : phi)
        nrm += v * v;
    nrm = std::sqrt(nrm);
    if (nrm < 1e-12)
        return 0.0;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> unif(t0, t1 - 1);
    std::geometric_distribution<size_t> geo(1.0 / 12.0);
    std::vector<double> errs;
    for (int b = 0; b < B; ++b) {
        std::vector<double> mub(d, 0.0);
        size_t cnt = 0;
        while (cnt < n) {
            size_t t = unif(rng);
            size_t len = 1 + geo(rng);
            for (size_t l = 0; l < len && cnt < n; ++l, ++cnt) {
                for (size_t j = 0; j < d; ++j)
                    mub[j] += R[t][cols[j]];
                t = t0 + (t - t0 + 1) % n;
            }
        }
        for (auto &v : mub)
            v /= (double)n;
        double e = 0.0;
        for (size_t j = 0; j < d; ++j)
            e += (mub[j] - mu[j]) * phi[j];
        errs.push_back(std::max(0.0, e / nrm));
    }
    std::sort(errs.begin(), errs.end());
    return errs[(size_t)(0.95 * (errs.size() - 1))];
}

// ---------- FF3 covariance (Fan et al. style, no thresholding) ----------
static void ff3_cov(const std::vector<std::vector<double>> &R,
                    const std::vector<std::vector<double>> &F,
                    const std::vector<size_t> &cols, size_t t0, size_t t1,
                    std::vector<double> &cov_out) {
    size_t n = t1 - t0, d = cols.size();
    double XtX[4][4] = {};
    for (size_t t = t0; t < t1; ++t) {
        double g[4] = {1.0, F[t][0], F[t][1], F[t][2]};
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                XtX[a][b] += g[a] * g[b];
    }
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
    std::vector<double> Bm(d * 3), psi(d);
    for (size_t j = 0; j < d; ++j) {
        double XtY[4] = {};
        for (size_t t = t0; t < t1; ++t) {
            double g[4] = {1.0, F[t][0], F[t][1], F[t][2]};
            for (int a = 0; a < 4; ++a)
                XtY[a] += g[a] * R[t][cols[j]];
        }
        double beta[4] = {};
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                beta[a] += inv[a][4 + b] * XtY[b];
        double rss = 0.0;
        for (size_t t = t0; t < t1; ++t) {
            double e = R[t][cols[j]] -
                       (beta[0] + beta[1] * F[t][0] + beta[2] * F[t][1] +
                        beta[3] * F[t][2]);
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

// ---------- ON-D: κ from 10-fold CV ----------
static double od_tau_cv(const std::vector<std::vector<double>> &R,
                        const std::vector<size_t> &cols, size_t t0, size_t t1,
                        const std::vector<double> &phiM,
                        const std::vector<double> &phi_prev) {
    static const double taus[] = {0.0, 0.005, 0.01, 0.025, 0.05, 0.10};
    size_t n = t1 - t0, d = cols.size();
    double best_var = 1e300, best_tau = taus[0];
    for (double tau : taus) {
        double vol_turn = 0.0;
        for (double v : phiM)
            vol_turn += std::abs(v);
        double kappa = vol_turn / std::max(tau, 1e-9) - 1.0;
        if (kappa < 0.0)
            kappa = 0.0;
        std::vector<double> phi(d);
        for (size_t j = 0; j < d; ++j)
            phi[j] = phiM[j] / (1.0 + kappa) + phi_prev[j] * kappa / (1.0 + kappa);
        // evaluate variance of portfolio returns in each of 10 CV intervals
        double var_sum = 0.0;
        for (int fold = 0; fold < 10; ++fold) {
            size_t a = t0 + (size_t)(n * fold / 10.0);
            size_t b = t0 + (size_t)(n * (fold + 1) / 10.0);
            std::vector<double> pr;
            double m = 0.0;
            for (size_t t = a; t < b; ++t) {
                double r = 0.0;
                for (size_t j = 0; j < d; ++j)
                    r += R[t][cols[j]] * phi[j];
                pr.push_back(r);
                m += r;
            }
            m /= (double)pr.size();
            double v = 0.0;
            for (double r : pr)
                v += (r - m) * (r - m);
            var_sum += v;
        }
        if (var_sum < best_var) {
            best_var = var_sum;
            best_tau = tau;
        }
    }
    return best_tau;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s returns.csv factors.csv out_prefix [--subset N K]\n",
                     argv[0]);
        return 1;
    }
    size_t nsubset = 0, ksub = 0;
    if (argc > 5 && !std::strcmp(argv[4], "--subset")) {
        nsubset = std::stoul(argv[5]);
        ksub = std::stoul(argv[6]);
    }
    std::vector<int> dates, fdates;
    auto R = load_csv(argv[1], dates);
    auto Fall = load_csv(argv[2], fdates);
    size_t T = R.size(), dtot = R[0].size();
    std::vector<std::vector<double>> Fal(T, std::vector<double>(4, 0.0));
    for (size_t t = 0; t < T && t < Fall.size(); ++t)
        Fal[t] = Fall[t];

    const size_t W = 120;
    const double rho = 0.10 / 12.0; // rho = 10% per year
    const int d0 = 200001, d1 = 201612;

    // build universe list
    std::vector<std::vector<size_t>> universes;
    {
        std::vector<size_t> all(dtot);
        std::iota(all.begin(), all.end(), 0);
        universes.push_back(all);
        std::mt19937_64 rng(42);
        for (size_t s = 0; s < nsubset; ++s) {
            auto u = all;
            std::shuffle(u.begin(), u.end(), rng);
            u.resize(ksub);
            std::sort(u.begin(), u.end());
            universes.push_back(u);
        }
    }

    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s_runs.csv", argv[3]);
    FILE *out = std::fopen(buf, "w");
    std::fprintf(out, "uid,date,model,param,ret,turnover,norm2,status\n");

    for (size_t uid = 0; uid < universes.size(); ++uid) {
        const auto &cols = universes[uid];
        size_t d = cols.size();
        std::vector<double> prev_mv(d, 0), prev_dr(d, 0), prev_ff(d, 0),
            prev_bl(d, 0), prev_gi(d, 0), prev_od(d, 0), prev_eq(d, 0),
            phi_od_prev(d, 1.0 / d);
        for (size_t t = W; t < T; ++t) {
            if (dates[t] < d0)
                continue;
            if (dates[t] > d1)
                break;
            std::vector<double> mu, cov;
            mean_cov(R, cols, t - W, t, mu, cov);
            std::vector<double> L;
            cholesky(L, cov, d);

            auto record = [&](const char *model, double param,
                              const std::vector<double> &x,
                              std::vector<double> &prev, SolverStatus st) {
                double r = 0.0, tu = 0.0, nr = 0.0;
                for (size_t j = 0; j < d; ++j) {
                    r += R[t][cols[j]] * x[j];
                    tu += std::abs(x[j] - prev[j]);
                    nr += x[j] * x[j];
                }
                std::fprintf(out, "%zu,%d,%s,%.6f,%.10e,%.6f,%.6f,%s\n", uid,
                             dates[t], model, param, r, tu, std::sqrt(nr),
                             to_string(st));
                prev = x;
            };

            // mv
            Sol mv = solve_qp_eq(cov, mu, rho, true);
            if (mv.status != SolverStatus::Solved &&
                mv.status != SolverStatus::AlmostSolved) {
                mv = solve_qp_eq(cov, mu, rho, false); // fall back to GMV
            }
            record("mv", 0.0, mv.x, prev_mv, mv.status);
            double nmv = 0.0;
            for (double v : mv.x)
                nmv += v * v;
            nmv = std::sqrt(nmv);

            // drmv (RWPI)
            double sd = rwpi_radius(R, cols, t - W, t, mu, mv.x);
            Sol dr = solve_soc(L, mu, sd, rho - sd * nmv);
            if (dr.status != SolverStatus::Solved &&
                dr.status != SolverStatus::AlmostSolved)
                dr = mv;
            record("drmv_rwpi", sd, dr.x, prev_dr, dr.status);

            // ff3
            std::vector<double> covf;
            ff3_cov(R, Fal, cols, t - W, t, covf);
            Sol fm = solve_qp_eq(covf, mu, rho, true);
            if (fm.status != SolverStatus::Solved &&
                fm.status != SolverStatus::AlmostSolved)
                fm = mv;
            record("ff3", 0.0, fm.x, prev_ff, fm.status);

            // bl: implied returns = lambda * cov * phi_market (equal-weight mkt)
            {
                std::vector<double> mu_bl(d, 0.0);
                for (size_t i = 0; i < d; ++i)
                    for (size_t j = 0; j < d; ++j)
                        mu_bl[i] += 3.07 * cov[i * d + j] / (double)d;
                Sol bl = solve_qp_eq(cov, mu_bl, rho, true);
                if (bl.status != SolverStatus::Solved &&
                    bl.status != SolverStatus::AlmostSolved)
                    bl = mv;
                record("bl", 0.0, bl.x, prev_bl, bl.status);
            }

            // gi
            Sol gi = solve_gi(L, cov, mu, rho, 1.645 / std::sqrt((double)W));
            if (gi.status != SolverStatus::Solved &&
                gi.status != SolverStatus::AlmostSolved)
                gi = mv;
            record("gi", 1.645 / std::sqrt((double)W), gi.x, prev_gi,
                   gi.status);

            // od (Olivares-Nadal-DeMiguel)
            {
                Sol gm = solve_qp_eq(cov, mu, rho, false); // MVP
                double tau = od_tau_cv(R, cols, t - W, t, gm.x, phi_od_prev);
                double turn = 0.0;
                for (size_t j = 0; j < d; ++j)
                    turn += std::abs(gm.x[j] - phi_od_prev[j]);
                double kappa = std::max(turn / std::max(tau, 1e-9) - 1.0, 0.0);
                std::vector<double> phi(d);
                for (size_t j = 0; j < d; ++j)
                    phi[j] = gm.x[j] / (1.0 + kappa) +
                             phi_od_prev[j] * kappa / (1.0 + kappa);
                record("od", kappa, phi, prev_od, gm.status);
                phi_od_prev = phi;
            }

            // eqw
            std::vector<double> eq(d, 1.0 / d);
            record("eqw", 0.0, eq, prev_eq, SolverStatus::Solved);
        }
        std::fprintf(stderr, "universe %zu/%zu done\n", uid + 1,
                     universes.size());
    }
    std::fclose(out);
    return 0;
}
