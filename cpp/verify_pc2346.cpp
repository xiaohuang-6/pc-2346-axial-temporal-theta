// Independent zero-dependency ISO C++17 cross-check for PC-2346 (Theorems 1-4).
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o verify_pc2346 cpp/verify_pc2346.cpp -lm
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

// 32-point Gauss-Legendre rule on [-1, 1] constructed via Newton iteration.
struct GLRule {
    std::vector<double> x;
    std::vector<double> w;
};

GLRule make_gl(int n) {
    GLRule r;
    r.x.resize(n);
    r.w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 50; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-16) break;
        }
        r.x[i] = -z;
        r.x[n - 1 - i] = z;
        double wt = 2.0 / ((1.0 - z * z) * pp * pp);
        r.w[i] = wt;
        r.w[n - 1 - i] = wt;
    }
    return r;
}

template <typename F>
double gl_integrate(const GLRule& gl, double a, double b, F&& fn) {
    double mid = 0.5 * (a + b);
    double half = 0.5 * (b - a);
    double sum = 0.0;
    for (std::size_t i = 0; i < gl.x.size(); ++i) {
        sum += gl.w[i] * fn(mid + half * gl.x[i]);
    }
    return half * sum;
}

double bessel_i_series(int n, double x) {
    int k = std::abs(n);
    double half = 0.5 * x;
    double term = 1.0;
    for (int j = 1; j <= k; ++j) term *= half / j;
    double sum = term;
    double h2 = half * half;
    for (int m = 1; m < 200; ++m) {
        term *= h2 / (static_cast<double>(m) * static_cast<double>(m + k));
        sum += term;
        if (std::abs(term) < 1e-17 * std::abs(sum)) break;
    }
    return sum;
}

double f_ah(double s) {
    double c = std::cos(0.5 * kPi * s);
    return c * c * c;
}
double f_dah(double s) {
    double c = std::cos(0.5 * kPi * s);
    double sn = std::sin(0.5 * kPi * s);
    return -1.5 * kPi * c * c * sn;
}
double f_bh(double s) {
    return std::sin(kPi * s) * f_ah(s);
}
double f_dbh(double s) {
    double c = std::cos(0.5 * kPi * s);
    double sn = std::sin(0.5 * kPi * s);
    return kPi * std::cos(kPi * s) * c * c * c - 1.5 * kPi * std::sin(kPi * s) * c * c * sn;
}
double f_ph(double t) { return f_ah(t); }
double f_dph(double t) { return f_dah(t); }

using Mat2 = std::array<std::complex<double>, 4>;

Mat2 mat_mul(const Mat2& A, const Mat2& B) {
    return {
        A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3],
        A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3],
    };
}
Mat2 mat_dag(const Mat2& A) {
    return {std::conj(A[0]), std::conj(A[2]), std::conj(A[1]), std::conj(A[3])};
}
Mat2 mat_sub(const Mat2& A, const Mat2& B) {
    return {A[0] - B[0], A[1] - B[1], A[2] - B[2], A[3] - B[3]};
}
Mat2 mat_add(const Mat2& A, const Mat2& B) {
    return {A[0] + B[0], A[1] + B[1], A[2] + B[2], A[3] + B[3]};
}
std::complex<double> mat_tr(const Mat2& A) { return A[0] + A[3]; }

Mat2 su2_exp(double vx, double vy, double vz) {
    double th = 0.5 * std::sqrt(vx * vx + vy * vy + vz * vz);
    double c = std::cos(th);
    double s = (th < 1e-12) ? 0.5 : (std::sin(th) / (2.0 * th));
    double ax = vx * s, ay = vy * s, az = vz * s;
    return {
        std::complex<double>(c, az), std::complex<double>(ay, ax),
        std::complex<double>(-ay, ax), std::complex<double>(c, -az),
    };
}

double eta_thooft(int a, int mu, int nu) {
    if (mu == 3) return (nu == a) ? -1.0 : 0.0;
    if (nu == 3) return (mu == a) ? 1.0 : 0.0;
    if (mu == (a + 1) % 3 && nu == (a + 2) % 3) return 1.0;
    if (mu == (a + 2) % 3 && nu == (a + 1) % 3) return -1.0;
    return 0.0;
}

Mat2 bpst_link(const std::array<double, 4>& x, int mu, double a_sp, double /*g*/, double rho) {
    std::array<double, 4> xm = x;
    xm[mu] += 0.5 * a_sp;
    double denom = xm[0] * xm[0] + xm[1] * xm[1] + xm[2] * xm[2] + xm[3] * xm[3] + rho * rho;
    double v[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < 3; ++a) {
        double s = 0.0;
        for (int nu = 0; nu < 4; ++nu) s += eta_thooft(a, mu, nu) * xm[nu];
        // U_mu(x) = exp(-i g a A_mu), matching D_mu = d_mu - i g A_mu
        v[a] = -2.0 * a_sp * s / denom;
    }
    return su2_exp(v[0], v[1], v[2]);
}

Mat2 bpst_clover(const std::array<double, 4>& x, int j, int k, double a_sp, double g, double rho) {
    auto shift = [&](int d1, double s1, int d2 = -1, double s2 = 0.0) {
        std::array<double, 4> y = x;
        y[d1] += s1 * a_sp;
        if (d2 >= 0) y[d2] += s2 * a_sp;
        return y;
    };
    auto U = [&](const std::array<double, 4>& p, int mu) { return bpst_link(p, mu, a_sp, g, rho); };
    Mat2 q1 = mat_mul(mat_mul(U(x, j), U(shift(j, 1.0), k)),
                      mat_mul(mat_dag(U(shift(k, 1.0), j)), mat_dag(U(x, k))));
    Mat2 q2 = mat_mul(mat_mul(U(x, k), mat_dag(U(shift(k, 1.0, j, -1.0), j))),
                      mat_mul(mat_dag(U(shift(j, -1.0), k)), U(shift(j, -1.0), j)));
    Mat2 q3 = mat_mul(mat_mul(mat_dag(U(shift(j, -1.0), j)), mat_dag(U(shift(j, -1.0, k, -1.0), k))),
                      mat_mul(U(shift(j, -1.0, k, -1.0), j), U(shift(k, -1.0), k)));
    Mat2 q4 = mat_mul(mat_mul(mat_dag(U(shift(k, -1.0), k)), U(shift(k, -1.0), j)),
                      mat_mul(U(shift(j, 1.0, k, -1.0), k), mat_dag(U(x, j))));
    Mat2 cl;
    for (int i = 0; i < 4; ++i) cl[i] = 0.25 * (q1[i] + q2[i] + q3[i] + q4[i]);
    return cl;
}

Mat2 traceless_ah_scaled(const Mat2& M, double g, double a_sp) {
    Mat2 Md = mat_dag(M);
    Mat2 X;
    for (int i = 0; i < 4; ++i) X[i] = 0.5 * (M[i] - Md[i]);
    std::complex<double> htr = 0.5 * mat_tr(X);
    X[0] -= htr; X[3] -= htr;
    std::complex<double> inv = 1.0 / (std::complex<double>(0.0, -1.0) * g * a_sp * a_sp);
    for (int i = 0; i < 4; ++i) X[i] *= inv;
    return X;
}

}  // namespace

int main() {
    const GLRule gl = make_gl(48);
    std::cout << std::setprecision(16);

    // --- T1: Cap-Dirichlet side-wall counterexample integrals ---
    double Is = gl_integrate(gl, -1.0, 1.0, [](double s) { return f_ah(s) * f_dbh(s); });
    double Is_ibp = gl_integrate(gl, -1.0, 1.0, [](double s) { return -f_dah(s) * f_bh(s); });
    double Itau = gl_integrate(gl, -1.0, 1.0, [](double t) { return f_ph(t) * f_ph(t); });
    double Jah2 = gl_integrate(gl, -1.0, 1.0, [](double s) { return f_ah(s) * f_ah(s); });
    double Jdah2 = gl_integrate(gl, -1.0, 1.0, [](double s) { return f_dah(s) * f_dah(s); });
    double Jdbh2 = gl_integrate(gl, -1.0, 1.0, [](double s) { return f_dbh(s) * f_dbh(s); });
    double Jdph2 = gl_integrate(gl, -1.0, 1.0, [](double t) { return f_dph(t) * f_dph(t); });

    double Q_coeff = Is * Itau / (4.0 * kPi);
    double Ca = 2.0 * kPi * Jah2 * Itau + 0.25 * kPi * Jdah2 * Itau + 0.25 * kPi * Jah2 * Jdph2;
    double Cb = 0.5 * kPi * Jdbh2 * Itau;
    double rho_lam1 = std::sqrt(Ca * Cb) / (4.0 * kPi * kPi * std::abs(Q_coeff));
    double rho_inf = std::sqrt(Jah2 * Jdbh2) / std::abs(Is);
    double slope_R_over_L = std::sqrt((0.25 * kPi * Jdah2 * Itau) * (0.5 * kPi * Jdbh2 * Itau)) /
                            (4.0 * kPi * kPi * std::abs(Q_coeff));

    std::cout << "T1_Is_ibp_err=" << std::abs(Is - Is_ibp) << "\n";
    std::cout << "T1_rho_lam1=" << rho_lam1 << "\n";
    std::cout << "T1_rho_inf=" << rho_inf << "\n";
    std::cout << "T1_slope_R_over_L=" << slope_R_over_L << "\n";

    // Reviewer temporal-slice counterexample: Q_tot / g^2 = -(1 / (4 pi)) int_0^1 r (1-r^2)^6 dr * int_{-1}^1 (-6 z (1-z^2)^2)^2 dz
    double I_rev_r = gl_integrate(gl, 0.0, 1.0, [](double r) {
        double t = 1.0 - r * r;
        double t3 = t * t * t;
        return r * t3 * t3;
    });
    double I_rev_z = gl_integrate(gl, -1.0, 1.0, [](double z) {
        double t = 1.0 - z * z;
        double dh = -6.0 * z * t * t;
        return dh * dh;
    });
    double Q_rev_over_g2 = -I_rev_r * I_rev_z / (4.0 * kPi);
    std::cout << "T1_rev_Q_over_g2=" << Q_rev_over_g2 << "\n";

    // --- T2: Exact DIGA Bessel-product subvolume distribution ---
    for (auto [Lam, f] : std::vector<std::pair<double, double>>{{10.0, 0.1}, {40.0, 0.025}}) {
        double a = f * Lam, b = (1.0 - f) * Lam;
        double I0L = bessel_i_series(0, Lam);
        double I1L = bessel_i_series(1, Lam);
        double exp_ma = std::exp(-a);
        double var = 0.0, tv = 0.0, norm = 0.0;
        for (int k = -40; k <= 40; ++k) {
            double pk = bessel_i_series(k, a) * bessel_i_series(k, b) / I0L;
            double p0 = exp_ma * bessel_i_series(k, a);
            norm += pk;
            var += static_cast<double>(k * k) * pk;
            tv += std::abs(pk - p0);
        }
        tv *= 0.5;
        double var_ex = a * (1.0 - f) * I1L / I0L;
        std::cout << "T2_L" << static_cast<int>(Lam) << "_var_ratio=" << (var_ex / a)
                  << " norm_err=" << std::abs(norm - 1.0)
                  << " var_err=" << std::abs(var - var_ex)
                  << " tv=" << tv << "\n";
    }

    // --- T3: Exact BPST alpha_s . B_3^{ax} cap integral at x4 = 1.0, g = 1.3, rho = 1.0 ---
    const double g3 = 1.3, rho3 = 1.0, x4 = 1.0;
    for (auto [R, L] : std::vector<std::pair<double, double>>{{6.0, 60.0}, {60.0, 6.0}}) {
        auto integrand_fn = [&](double r) {
            double s0 = std::sqrt(r * r + x4 * x4 + rho3 * rho3);
            double s2 = r * r + L * L + x4 * x4 + rho3 * rho3;
            double integrand = (16.0 * rho3 * rho3 * x4 / g3) * std::atan(L / s0) / (s0 * s2 * s2);
            return 2.0 * kPi * r * integrand;
        };
        double val = 0.0;
        const int n_panels = 8;
        for (int p = 0; p < n_panels; ++p) {
            double a_p = R * static_cast<double>(p) / n_panels;
            double b_p = R * static_cast<double>(p + 1) / n_panels;
            val += gl_integrate(gl, a_p, b_p, integrand_fn);
        }
        double scaled = val * (g3 * g3) / (8.0 * kPi * kPi);
        std::cout << "T3_R" << static_cast<int>(R) << "_L" << static_cast<int>(L)
                  << "_alpha_B3=" << scaled << "\n";
    }

    // --- T4: SU(3) Weyl-Haar normalization & SU(2) lattice Bianchi O(a^2) scaling ---
    double I_su2 = gl_integrate(gl, 0.0, kPi, [](double c) {
        double s = std::sin(c);
        return (2.0 / kPi) * s * s;
    });
    double I_su3 = gl_integrate(gl, 0.0, 2.0 * kPi, [&](double p2) {
        double inner = gl_integrate(gl, 0.0, 2.0 * kPi, [&](double p1) {
            double p3 = -p1 - p2;
            double s12 = std::sin(0.5 * (p1 - p2));
            double s13 = std::sin(0.5 * (p1 - p3));
            double s23 = std::sin(0.5 * (p2 - p3));
            return 64.0 * (s12 * s12) * (s13 * s13) * (s23 * s23);
        });
        return inner;
    }) / (6.0 * 4.0 * kPi * kPi);
    std::cout << "T4_SU2_haar_err=" << std::abs(I_su2 - 1.0) << "\n";
    std::cout << "T4_SU3_haar_err=" << std::abs(I_su3 - 1.0) << "\n";

    std::array<double, 4> x0 = {0.3, -0.2, 0.5, 0.4};
    int cyc[3][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}};
    double prev_norm = 0.0, last_ratio = 0.0;
    for (double a_sp : {0.125, 0.0625}) {
        Mat2 div_B = {0, 0, 0, 0};
        for (int c = 0; c < 3; ++c) {
            int i = cyc[c][0], j = cyc[c][1], k = cyc[c][2];
            std::array<double, 4> xp = x0; xp[i] += a_sp;
            std::array<double, 4> xm = x0; xm[i] -= a_sp;
            Mat2 Uip = bpst_link(x0, i, a_sp, 1.3, 1.0);
            Mat2 Uim = bpst_link(xm, i, a_sp, 1.3, 1.0);
            Mat2 Pp = mat_mul(mat_mul(Uip, traceless_ah_scaled(bpst_clover(xp, j, k, a_sp, 1.3, 1.0), 1.3, a_sp)), mat_dag(Uip));
            Mat2 Pm = mat_mul(mat_mul(mat_dag(Uim), traceless_ah_scaled(bpst_clover(xm, j, k, a_sp, 1.3, 1.0), 1.3, a_sp)), Uim);
            Mat2 diff = mat_sub(Pp, Pm);
            double inv2a = -1.0 / (2.0 * a_sp);
            for (int idx = 0; idx < 4; ++idx) diff[idx] *= inv2a;
            div_B = mat_add(div_B, diff);
        }
        double norm = std::sqrt(0.5 * std::real(mat_tr(mat_mul(div_B, mat_dag(div_B)))));
        std::cout << "T4_bianchi_a" << a_sp << "=" << norm << "\n";
        if (prev_norm > 0.0) last_ratio = prev_norm / norm;
        prev_norm = norm;
    }
    std::cout << "T4_bianchi_ratio=" << last_ratio << "\n";
    return 0;
}
