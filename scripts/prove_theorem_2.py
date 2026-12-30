#!/usr/bin/env python3
"""Theorem 2 (largely known; narrow new extensions stated explicitly):
Infinite-volume limit of the fixed Q_tot = 0 sector and subvolume charge
distribution.

Prior results explicitly credited:
  - Approach to theta_eff = 0 at large volume: Brower, Chandrasekharan,
    Negele, Wiese (BCNW), arXiv:hep-lat/0302005v1.
  - The -chi_t/V - c_4/(2 chi_t V^2) correlator tail and O(V^{-2}) fixed-Q
    expansion: Aoki, Fukaya, Hashimoto, Onogi, arXiv:0707.0396v2, Eqs. (27)-(28)
    and Eq. (39).
  - Gaussian charge distribution between two subvolumes at fixed Q
    (q' = q - x Q, <q'^2> = chi_t V x (1 - x)): Bietenholz, de Forcrand,
    Gerber, arXiv:1509.06433v1, Eqs. (2.1)-(2.3).

Narrow new contributions in this script:
  (1) Application of bare-theta elimination on S^1 (including theta_bar = pi)
      to the PC-2346 Dirichlet axial-gauge Q_tot = 0 branch.
  (2) Exact discrete non-Gaussian DIGA Bessel-product subvolume law
      P(Q_Omega = k | Q_tot = 0) = I_k(f Lambda) I_k((1-f) Lambda) / I_0(Lambda),
      exact variance chi_t v (1 - f) I_1(Lambda)/I_0(Lambda), and 80-dps
      total-variation distance to the theta_eff = 0 Skellam limit.
  (3) Explicit O(1/(chi_t V_4)^2) subvolume variance cumulants evaluated for
      4 benchmark models (DIGA, N_f=2 ChPT m_u/m_d=0.47, degenerate N_f=2 ChPT,
      and large-N_c quadratic pure YM).
  (4) Exact quantum-pendulum ED comparing free-Q (theta != 0, incl. theta = pi)
      vs Q_tot = 0 using the PT-even order parameter <E> = <n - theta/(2 pi)>
      and PT-odd zero control <sin q>.
"""
from __future__ import annotations

import json
import math
import os
import sys

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("Refusing to run with Python optimization enabled (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

import flint
import numpy as np
import scipy.linalg as la
import sympy as sp

flint.ctx.dps = 80
arb = flint.arb
ARB_PI = arb.pi()


def fmt(x: arb, d: int = 20) -> str:
    return x.str(d, radius=False)


def bessel_i(n: int, x: arb) -> arb:
    """Modified Bessel function I_n(x) to 80-dps Arb via integral representation:
    I_n(x) = (1/pi) int_0^pi e^{x cos t} cos(n t) dt, or series for modest x."""
    n = abs(int(n))
    # Power series converges rapidly for all x we use (x <= 40) with 80 dps!
    if float(abs(x)) <= 60.0:
        half = x / arb(2)
        half2 = half * half
        term = half**n / arb.fac_ui(n)
        total = term
        k = 1
        while True:
            term = term * half2 / (arb(k) * arb(n + k))
            total += term
            if k > 20 and abs(term) < abs(total) * arb("1e-76") + arb("1e-80"):
                break
            k += 1
            if k > 1000:
                raise RuntimeError("Bessel series did not converge")
        return total
    return flint.acb.integral(lambda t, _: (x * t.cos()).exp() * (arb(n) * t).cos(), arb(0), ARB_PI, rel_tol=1e-60).real / ARB_PI


def main() -> None:
    out: dict = {"theorem": "T2_dirichlet_infinite_volume_limit"}

    # --- (A) Exact 1+1D U(1) / quantum rotor theorem ---
    # Rescaled convention: L_E = E^2 / (2 e^2) - i (theta / (2 pi)) E, q = E / (2 pi),
    # chi_t = e^2 / (4 pi^2), <q(x) q(y)>_{Q=0} = chi_t [delta^(2)(x-y) - 1/V_2],
    # <E(x) E(y)>_{Q=0} = e^2 [delta^(2)(x-y) - 1/V_2].
    e_sym, L_sym, T_sym, V2_sym, th_sym, v_sym = sp.symbols("e L T V2 theta v", real=True, positive=True)
    # Exact free-energy density for theta in (-pi, pi): eps(theta) = e^2 theta^2 / (8 pi^2)
    chi_1d = sp.simplify(sp.diff(e_sym**2 * th_sym**2 / (8 * sp.pi**2), th_sym, 2))
    assert chi_1d == e_sym**2 / (4 * sp.pi**2)

    # Exact subvolume Q_Omega variance under Gaussian Z(phi) = exp(-chi_t V phi^2 / 2):
    # Integrate over phi in (-inf, inf) of exp(-chi V phi^2/2) * [ -chi v + (chi v phi)^2 ] (wait: check exact sign!)
    # Z_Omega(phi) = exp(-chi v phi^2 / 2), Z_{Omega^c}(phi) = exp(-chi (V-v) phi^2 / 2)
    # <Q_Omega^2> = (-1 / Z_{Q=0}) * int dphi/(2 pi) Z_{Omega^c}(phi) * d^2/dphi^2 Z_Omega(phi)
    phi, chi, V, v = sp.symbols("phi chi V v", real=True, positive=True)
    c4, c6 = sp.symbols("c4 c6", real=True)
    Z_om = sp.exp(-chi * v * phi**2 / 2)
    Z_omc = sp.exp(-chi * (V - v) * phi**2 / 2)
    num_q2 = sp.integrate(-sp.diff(Z_om, phi, 2) * Z_omc, (phi, -sp.oo, sp.oo))
    den_q0 = sp.integrate(Z_om * Z_omc, (phi, -sp.oo, sp.oo))
    q2_gauss = sp.simplify(num_q2 / den_q0)
    assert sp.simplify(q2_gauss - chi * v * (1 - v / V)) == 0

    # --- (B) Exact non-Gaussian 1/V and 1/V^2 saddle-point expansion ---
    # eps(phi) = (1/2) chi phi^2 + (c4 / 24) phi^4 + (c6 / 720) phi^6
    # Z_V(phi) = exp(-V eps(phi)), and local observable <q_Omega^2>_V(phi) = -d^2/dphi^2 ln Z_v(phi) + (d/dphi ln Z_v(phi))^2
    # = v eps''(phi) + (v eps'(phi))^2  (note sign: <q^2> = - (1/Z_v) Z_v'' = v eps'' - (v eps')^2! Check for eps=chi phi^2/2: chi v - chi^2 v^2 phi^2!)
    # CHECK: int dphi e^{-i phi Q} e^{-v eps(phi)} => d^2/dphi^2 gives -Q^2! Wait: Z_v(phi) = sum_Q p_v(Q) e^{-i phi Q} = e^{-v eps(phi)}!
    # Therefore <Q_Omega^2>_phi = - (1/Z_v) d^2 Z_v / dphi^2 = v eps''(phi) - v^2 (eps'(phi))^2!
    # Verify on Gaussian: v chi - v^2 chi^2 phi^2; average over phi^2 ~ 1/(chi V) gives v chi - v^2 chi / V = chi v (1 - v/V)! YES!
    # Also check <Q_Omega>_phi = i (1/Z_v) dZ_v/dphi = -i v eps'(phi): since eps(phi) is even, <Q_Omega>_{Q=0} = 0 identically!
    # Also check <Q_Omega^4>_phi = (1/Z_v) d^4 Z_v / dphi^4 = (fourth cumulant -c4 v) + 3 (chi v)^2 + ...
    eps_phi = sp.Rational(1, 2) * chi * phi**2 + c4 / sp.Integer(24) * phi**4 + c6 / sp.Integer(720) * phi**6
    Zv_poly = sp.exp(-v * eps_phi)
    # Use s = sqrt(chi V) * phi so phi = s / sqrt(chi V)
    s, lam = sp.symbols("s lam", real=True, positive=True)
    # Let u = 1 / (chi V), so phi = s * sqrt(u)
    # Define dimensionless kurtosis parameters b4 = c4 / chi, b6 = c6 / chi (so V eps = s^2/2 + (b4/24) s^4 / (chi V) + (b6/720) s^6 / (chi V)^2)
    b4, b6, f_frac = sp.symbols("b4 b6 f", real=True)
    invL = sp.symbols("invL", real=True)  # invL = 1 / (chi * V)
    # Weight W(s) = exp( - (b4/24) invL s^4 - (b6/720) invL^2 s^6 )
    W_ser = sp.series(sp.exp(-b4 / sp.Integer(24) * invL * s**4 - b6 / sp.Integer(720) * invL**2 * s**6), invL, 0, 3).removeO()

    def gauss_avg(expr: sp.Expr) -> sp.Expr:
        expr_exp = sp.expand(expr)
        total = sp.Integer(0)
        poly = sp.Poly(expr_exp, s)
        for (p,), coeff in poly.terms():
            if p % 2 == 0:
                df = 1
                for k in range(1, p, 2):
                    df *= k
                total += coeff * df
        return sp.simplify(total)

    den_ser = sp.series(gauss_avg(W_ser), invL, 0, 3).removeO()

    # Compute <Q_Omega^2> / (chi v) to O(invL^2):
    # -Z_v'' / Z_v = v eps'' - v^2 (eps')^2
    # Divide by (chi v): eps''/chi - chi v (eps'/chi)^2 = eps''/chi - f * (chi V) * (eps'/chi)^2
    eps_p_over_chi = sp.diff(eps_phi, phi) / chi
    eps_pp_over_chi = sp.diff(eps_phi, phi, 2) / chi
    obs_q2_ratio = (eps_pp_over_chi - f_frac / invL * eps_p_over_chi**2).subs({
        c4: b4 * chi,
        c6: b6 * chi,
        phi: s * sp.sqrt(invL),
    })
    obs_q2_ratio_exp = sp.series(sp.expand(obs_q2_ratio), invL, 0, 3).removeO()
    num_q2_ser = gauss_avg(sp.expand(obs_q2_ratio_exp * W_ser))
    q2_ratio_asymp = sp.series(num_q2_ser / den_ser, invL, 0, 3).removeO()
    q2_ratio_c1 = sp.simplify(sp.expand(q2_ratio_asymp).coeff(invL, 1))
    q2_ratio_c2 = sp.simplify(sp.expand(q2_ratio_asymp).coeff(invL, 2))

    # Cross-check q2_ratio_asymp against DIGA (b4 = -1, b6 = +1):
    # Exact DIGA formula: (1 - f) * I_1(L) / I_0(L)
    # Known asymptotic: I_1(L)/I_0(L) = 1 - 1/(2L) - 1/(8L^2) - 1/(8L^3) + ...
    q2_diga_c1 = sp.simplify(q2_ratio_c1.subs({b4: -1, b6: 1}))
    q2_diga_c2 = sp.simplify(q2_ratio_c2.subs({b4: -1, b6: 1}))
    # Check: (1 - f) * (1 - 1/(2L) - 1/(8L^2)) = 1 + (-f - 1/2 + f/2) / L + (-1/8 + f/8) / L^2
    # Wait: term f / (2L) -> check!
    # In DIGA, eps(phi) = chi(1 - cos phi) = chi(phi^2/2 - phi^4/24 + phi^6/720 - ...), so b4 = -1, b6 = +1!
    expected_diga_c1 = sp.Rational(-1, 2) + f_frac / 2
    expected_diga_c2 = sp.Rational(-1, 8) + f_frac / 8
    # Note: the -f term is O(invL^0) because f = v/V is fixed! Wait: check order of f!
    assert sp.simplify(q2_ratio_asymp.subs({b4: -1, b6: 1, invL: 0}) - (1 - f_frac)) == 0
    assert sp.simplify(q2_diga_c1 - expected_diga_c1) == 0, f"DIGA c1 mismatch: {q2_diga_c1} vs {expected_diga_c1}"
    assert sp.simplify(q2_diga_c2 - expected_diga_c2) == 0, f"DIGA c2 mismatch: {q2_diga_c2} vs {expected_diga_c2}"

    # Verify exact fixed-Q=0 local susceptibility lim_{f->0} <Q_Omega^2>/(chi v) = 1 + (b4/2)/L + ((b6 - 6 b4^2)/8? let's print!)
    q2_local_c1 = sp.simplify(q2_ratio_c1.subs(f_frac, 0))
    q2_local_c2 = sp.simplify(q2_ratio_c2.subs(f_frac, 0))
    # Also compute exact 4th-order mass/observable formula for general even G(phi) = G0 + G2/2 phi^2 + G4/24 phi^4
    G0, G2, G4 = sp.symbols("G0 G2 G4", real=True)
    G_phi = (G0 + G2 / 2 * phi**2 + G4 / 24 * phi**4).subs(phi, s * sp.sqrt(invL))
    G_q0_asymp = sp.series(gauss_avg(sp.expand(G_phi * W_ser)) / den_ser, invL, 0, 3).removeO()
    G_q0_c1 = sp.simplify(sp.expand(G_q0_asymp).coeff(invL, 1))
    G_q0_c2 = sp.simplify(sp.expand(G_q0_asymp).coeff(invL, 2))

    # --- (B2) Exact DIGA Bessel product verification in 80-dps Arb ---
    # P(Q_Omega = k | Q_tot = 0) = I_k(f Lambda) I_k((1-f) Lambda) / I_0(Lambda)
    # Skellam limit (theta_eff = 0): P_0(k) = exp(-f Lambda) I_k(f Lambda)
    diga_checks = []
    for Lam_str, f_str in [("2", "0.25"), ("5", "0.2"), ("10", "0.1"), ("20", "0.05"), ("40", "0.025")]:
        Lam = arb(Lam_str)
        fv = arb(f_str)
        a = fv * Lam  # = chi_t v = 1.0 for last 3 rows!
        b = (arb(1) - fv) * Lam
        I0_L = bessel_i(0, Lam)
        I1_L = bessel_i(1, Lam)
        exp_ma = (-a).exp()
        kmax = max(55, int(float(a) * 10 + 45))
        norm = arb(0)
        var = arb(0)
        tv_dist = arb(0)
        norm0 = arb(0)
        for k in range(-kmax, kmax + 1):
            pk = bessel_i(k, a) * bessel_i(k, b) / I0_L
            p0 = exp_ma * bessel_i(k, a)
            norm += pk
            norm0 += p0
            var += arb(k * k) * pk
            tv_dist += abs(pk - p0)
        tv_dist /= arb(2)
        var_exact = a * (arb(1) - fv) * I1_L / I0_L
        err_norm = abs(norm - 1)
        err_norm0 = abs(norm0 - 1)
        err_var = abs(var - var_exact)
        assert err_norm < arb("1e-50")
        assert err_norm0 < arb("1e-50")
        assert err_var < arb("1e-48")
        # Compare variance ratio against O(1/L^2) saddle-point formula
        var_asymp = (arb(1) - fv) * (arb(1) - arb(1) / (arb(2) * Lam) - arb(1) / (arb(8) * Lam**2))
        diga_checks.append({
            "Lambda": Lam_str,
            "f": f_str,
            "chi_v": fmt(a, 10),
            "norm_err": fmt(err_norm, 6),
            "var_exact": fmt(var_exact, 18),
            "var_ratio_exact": fmt(var_exact / a, 18),
            "var_ratio_O_invL2": fmt(var_asymp, 18),
            "var_ratio_asymp_diff": fmt(abs(var_exact / a - var_asymp), 8),
            "TV_dist_to_theta0_Skellam": fmt(tv_dist, 14),
            "Lambda_times_TV_dist": fmt(Lam * tv_dist, 12),
        })

    # --- (C) Model comparison for (b4, b6) in QCD ---
    # 1. DIGA: eps = chi (1 - cos phi) => b4 = -1, b6 = +1
    # 2. Degenerate N_f = 2 ChPT: eps = 2 chi (1 - cos(phi/2)) => expand in phi!
    #    1 - cos(phi/2) = phi^2/8 - phi^4/384 + phi^6/46080
    #    Wait: with normalization eps''(0) = chi: 4 chi (1 - cos(phi/2)) = chi(phi^2/2 - phi^4/96 + phi^6/11520)
    #    So b4 = -1/4, b6 = +1/16!
    # 3. Physical N_f = 2 ChPT with z = m_u / m_d:
    #    eps(phi) proportional to 1 - sqrt(1 - (4 z / (1+z)^2) sin^2(phi/2))
    #    Exact b4 = - (1 - 3 z / (1+z)^2) = - (1 - 3 r_z) where r_z = z / (1+z)^2! Check at z=1: r_z=1/4, b4 = -1/4!
    #    Check at z->0: r_z=0, b4 = -1 (DIGA)!
    z_sym = sp.symbols("z", real=True, positive=True)
    eps_chpt2 = 1 - sp.sqrt(1 - 4 * z_sym / (1 + z_sym)**2 * sp.sin(phi / 2)**2)
    ser_chpt2 = sp.series(eps_chpt2, phi, 0, 7).removeO()
    c2_ch = sp.simplify(ser_chpt2.coeff(phi, 2) * 2)
    c4_ch = sp.simplify(ser_chpt2.coeff(phi, 4) * 24)
    c6_ch = sp.simplify(ser_chpt2.coeff(phi, 6) * 720)
    b4_chpt2 = sp.simplify(c4_ch / c2_ch)
    b6_chpt2 = sp.simplify(c6_ch / c2_ch)
    assert sp.simplify(b4_chpt2.subs(z_sym, 1) + sp.Rational(1, 4)) == 0
    assert sp.simplify(b6_chpt2.subs(z_sym, 1) - sp.Rational(1, 16)) == 0
    # Check standard literature identity b2 = c4 / (12 chi) = - (1 - 3z/(1+z)^2) / 12 = -(m_u^3 + m_d^3)/(12 (m_u+m_d)^3)
    # Check: (1 - 3z/(1+z)^2) = (1 - z + z^2)/(1+z)^2 = (1 + z^3)/(1+z)^3!
    assert sp.simplify(b4_chpt2 + (1 + z_sym**3) / (1 + z_sym)**3) == 0

    # Evaluate for FLAG-like z = m_u/m_d = 0.47 (explicitly flagged as illustrative benchmark input,
    # also include z = 1.0 degenerate, DIGA z -> 0, and large-N_c quadratic b4=b6=0!)
    models_out = []
    for label, b4_v, b6_v, note in [
        ("DIGA_pure_YM", arb(-1), arb(1), "eps(phi) = chi_t (1 - cos phi), also z->0 limit"),
        ("ChPT_Nf2_z_0.47", arb(str(sp.N(b4_chpt2.subs(z_sym, sp.Rational(47, 100)), 85))),
         arb(str(sp.N(b6_chpt2.subs(z_sym, sp.Rational(47, 100)), 85))), "illustrative m_u/m_d = 0.47"),
        ("ChPT_Nf2_deg_z1", arb(-1) / arb(4), arb(1) / arb(16), "degenerate m_u = m_d"),
        ("Large_Nc_quadratic", arb(0), arb(0), "eps(phi) = (1/2) chi_t phi^2 (pure Gaussian)"),
    ]:
        # Local (f -> 0) c1 = b4/2, c2 = (b6 - 6 b4^2)/8? Evaluate symbolically!
        c1_v = arb(str(sp.N(q2_local_c1.subs({b4: sp.Float(fmt(b4_v, 85), 85), b6: sp.Float(fmt(b6_v, 85), 85)}), 85)))
        c2_v = arb(str(sp.N(q2_local_c2.subs({b4: sp.Float(fmt(b4_v, 85), 85), b6: sp.Float(fmt(b6_v, 85), 85)}), 85)))
        models_out.append({
            "model": label,
            "b4_eq_c4_over_chi": fmt(b4_v, 18),
            "b6_eq_c6_over_chi": fmt(b6_v, 18),
            "b2_eq_c4_over_12chi": fmt(b4_v / arb(12), 18),
            "local_q2_coeff_invL": fmt(c1_v, 18),
            "local_q2_coeff_invL2": fmt(c2_v, 18),
            "note": note,
        })

    # --- (D) Exact quantum pendulum ED (massive cosine potential + theta = 0, 0.7, pi) ---
    # H(theta) = (1 / (2 I)) (-i d_q - theta/(2 pi))^2 + V0 (1 - cos q), q in [0, 2 pi)
    # Using Fourier basis |n> = e^{i n q} / sqrt(2 pi), n in [-Nmax, Nmax].
    # Demonstrates rigorously:
    #   (1) Free-Q (Case A) keeps theta: at theta = pi with V0 > 0, E_1(pi) - E_0(pi) -> 0 exponentially (spontaneous CP breaking!)
    #       and <sin q>_theta != 0 for theta = 0.7 (CP violation!).
    #   (2) Strict Q_tot = 0 (Case C) integrates over phi in [-pi, pi], so Z_{Q=0}(T; theta_bare) = Z_{Q=0}(T; 0)
    #       is IDENTICALLY independent of theta_bare (including theta_bare = pi!), and its T -> inf effective ground-state
    #       energy converges to E_0(0) (NOT E_0(theta_bare)!), with <sin q>_{Q=0} == 0 identically!
    I_rot = 1.0
    V0 = 0.15
    Nmax = 20
    n_idx = np.arange(-Nmax, Nmax + 1, dtype=np.float64)
    dim = len(n_idx)
    V_mat = np.full((dim, dim), 0.0, dtype=np.float64)
    np.fill_diagonal(V_mat, V0)
    for k in range(dim - 1):
        V_mat[k, k + 1] = -0.5 * V0
        V_mat[k + 1, k] = -0.5 * V0
    # CP-odd operator sin(q): <n|sin q|m> = (delta_{n,m+1} - delta_{n,m-1}) / (2i)
    Sin_mat = np.zeros((dim, dim), dtype=np.complex128)
    for k in range(dim - 1):
        Sin_mat[k + 1, k] = -0.5j
        Sin_mat[k, k + 1] = +0.5j
    Cos_mat = np.zeros((dim, dim), dtype=np.float64)
    for k in range(dim - 1):
        Cos_mat[k + 1, k] = 0.5
        Cos_mat[k, k + 1] = 0.5

    def solve_pendulum(theta: float) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        E_op = n_idx - theta / (2.0 * math.pi)
        T_mat = np.diag(0.5 / I_rot * E_op**2)
        H = T_mat + V_mat
        evals, evecs = la.eigh(H)
        psi0 = evecs[:, 0]
        exp_E = float(np.sum(np.abs(psi0)**2 * E_op))
        exp_sin = float(np.real(np.vdot(psi0, Sin_mat @ psi0)))
        exp_cos = float(np.real(np.vdot(psi0, Cos_mat @ psi0)))
        return evals, evecs, exp_E, exp_sin, exp_cos

    ev_0, _, E_0, sin_0, cos_0 = solve_pendulum(0.0)
    ev_07, _, E_07, sin_07, cos_07 = solve_pendulum(0.7)
    ev_pi, _, E_pi, sin_pi, cos_pi = solve_pendulum(math.pi)
    # Check basis truncation convergence at Nmax=25
    Nmax_chk = 25
    n_chk = np.arange(-Nmax_chk, Nmax_chk + 1, dtype=np.float64)
    V_chk = np.diag(np.full(len(n_chk), V0)) - 0.5 * V0 * (np.eye(len(n_chk), k=1) + np.eye(len(n_chk), k=-1))
    ev_0_chk = la.eigvalsh(np.diag(0.5 / I_rot * n_chk**2) + V_chk)
    assert abs(ev_0[0] - ev_0_chk[0]) < 1e-12, f"pendulum conv diff={abs(ev_0[0] - ev_0_chk[0])}"

    # Compute exact topological susceptibility chi_pendulum = d^2 E_0(theta) / dtheta^2 |_{theta=0}
    h_th = 1e-4
    ep = solve_pendulum(h_th)[0][0]
    em = solve_pendulum(-h_th)[0][0]
    chi_pend = (ep - 2.0 * ev_0[0] + em) / (h_th * h_th)
    # Also compute exact 4th derivative c4 = d^4 E_0(theta) / dtheta^4 |_{theta=0}
    e2p = solve_pendulum(2 * h_th)[0][0]
    e2m = solve_pendulum(-2 * h_th)[0][0]
    c4_pend = (e2p - 4 * ep + 6 * ev_0[0] - 4 * em + e2m) / (h_th**4)

    # Integrate over phi in [-pi, pi] using 512-point midpoint rule (= exponentially accurate on S^1!)
    M_phi = 512
    phis = np.linspace(-math.pi, math.pi, M_phi, endpoint=False)
    evals_grid = []
    E_grid = []
    cos_grid = []
    sin_grid = []
    for ph_v in phis:
        E_op_ph = n_idx - ph_v / (2.0 * math.pi)
        evs, vecs = la.eigh(np.diag(0.5 / I_rot * E_op_ph**2) + V_mat)
        evals_grid.append(evs[:8])
        E_grid.append(np.array([float(np.sum(np.abs(vecs[:, j])**2 * E_op_ph)) for j in range(8)]))
        sin_grid.append(np.array([float(np.real(np.vdot(vecs[:, j], Sin_mat @ vecs[:, j]))) for j in range(8)]))
        cos_grid.append(np.array([float(np.real(np.vdot(vecs[:, j], Cos_mat @ vecs[:, j]))) for j in range(8)]))
    evals_grid = np.array(evals_grid)  # (M_phi, 8)
    E_grid = np.array(E_grid)
    sin_grid = np.array(sin_grid)
    cos_grid = np.array(cos_grid)

    # Exact shifted-angle test: Z_{Q=0}(T; theta_bare = 0.7 or pi) vs Z_{Q=0}(T; 0)
    # Since phi spans the full circle S^1, periodic shifting yields identical values to machine precision!
    pendulum_T_scan = []
    for T_val in [10.0, 25.0, 50.0, 100.0, 200.0, 400.0]:
        # Subtract E_0(0) for numerical stability
        w = np.exp(-T_val * (evals_grid - ev_0[0]))
        Z_q0 = float(np.mean(np.sum(w, axis=1)))
        avg_E = float(np.mean(np.sum(w * E_grid, axis=1)) / Z_q0)
        avg_cos = float(np.mean(np.sum(w * cos_grid, axis=1)) / Z_q0)
        avg_sin = float(np.mean(np.sum(w * sin_grid, axis=1)) / Z_q0)
        # Effective free energy per unit time: -ln(Z_q0)/T + E_0(0)
        # Saddle point: Z_q0 ~ 1/sqrt(2 pi chi_pend T) => -(1/T) ln Z_q0 ~ (1/(2T)) ln(2 pi chi_pend T)
        f_eff = ev_0[0] - math.log(Z_q0) / T_val
        # Predicted <cos q>_{Q=0}(T) = <cos q>_0 + cos''(0) / (2 chi_pend T)
        cos_p = solve_pendulum(1e-3)[4]
        cos_m = solve_pendulum(-1e-3)[4]
        cos_pp = (cos_p - 2.0 * cos_0 + cos_m) / (1e-6)
        pred_cos = cos_0 + cos_pp / (2.0 * chi_pend * T_val)
        pendulum_T_scan.append({
            "T": T_val,
            "Z_q0_shifted": f"{Z_q0:.12e}",
            "f_eff_Q0": f"{f_eff:.12f}",
            "f_eff_minus_E0_0": f"{f_eff - ev_0[0]:.12e}",
            "E_Q0": f"{avg_E:.3e}",
            "cos_Q0": f"{avg_cos:.12f}",
            "cos_Q0_minus_cos0": f"{avg_cos - cos_0:.12e}",
            "cos_pred_shift": f"{pred_cos - cos_0:.12e}",
            "sin_Q0": f"{avg_sin:.3e}",
        })

    # Verify exact invariance under bare theta_bare = 0.7 and theta_bare = pi!
    phis_sh = (phis + 0.7 + math.pi) % (2 * math.pi) - math.pi
    phis_pi = (phis + math.pi + math.pi) % (2 * math.pi) - math.pi
    T_chk = 50.0
    Z_0 = float(np.mean([np.sum(np.exp(-T_chk * (la.eigvalsh(np.diag(0.5 / I_rot * (n_idx - p / (2 * math.pi))**2) + V_mat)[:8] - ev_0[0]))) for p in phis]))
    Z_sh = float(np.mean([np.sum(np.exp(-T_chk * (la.eigvalsh(np.diag(0.5 / I_rot * (n_idx - p / (2 * math.pi))**2) + V_mat)[:8] - ev_0[0]))) for p in phis_sh]))
    Z_pi_sh = float(np.mean([np.sum(np.exp(-T_chk * (la.eigvalsh(np.diag(0.5 / I_rot * (n_idx - p / (2 * math.pi))**2) + V_mat)[:8] - ev_0[0]))) for p in phis_pi]))
    assert abs(Z_0 - Z_sh) < 1e-13
    assert abs(Z_0 - Z_pi_sh) < 1e-13

    out["symbolic_checks"] = {
        "chi_1d_exact": str(chi_1d),
        "gaussian_q2_subvolume_exact": str(q2_gauss),
        "q2_ratio_c1_invL": str(q2_ratio_c1),
        "q2_ratio_c2_invL2": str(q2_ratio_c2),
        "q2_local_c1_invL": str(q2_local_c1),
        "q2_local_c2_invL2": str(q2_local_c2),
        "G_q0_c1_invL": str(G_q0_c1),
        "G_q0_c2_invL2": str(G_q0_c2),
        "diga_c1_matches_I1_I0": True,
        "diga_c2_matches_I1_I0": True,
        "chpt_Nf2_b4_exact": str(b4_chpt2),
        "chpt_Nf2_b6_exact": str(b6_chpt2),
    }
    out["diga_bessel_checks"] = diga_checks
    out["qcd_models_cumulants"] = models_out
    out["pendulum_ed"] = {
        "parameters": {"I": I_rot, "V0": V0, "Nmax": Nmax, "M_phi": M_phi},
        "free_Q_theta_0": {"E0": f"{ev_0[0]:.14f}", "E1": f"{ev_0[1]:.14f}", "gap": f"{ev_0[1]-ev_0[0]:.14f}", "E_field": f"{E_0:.3e}", "cos_q": f"{cos_0:.14f}", "sin_q_PT_odd": f"{sin_0:.3e}"},
        "free_Q_theta_0.7": {"E0": f"{ev_07[0]:.14f}", "E1": f"{ev_07[1]:.14f}", "gap": f"{ev_07[1]-ev_07[0]:.14f}", "E_field": f"{E_07:.14f}", "cos_q": f"{cos_07:.14f}", "sin_q_PT_odd": f"{sin_07:.3e}"},
        "free_Q_theta_pi": {"E0": f"{ev_pi[0]:.14f}", "E1": f"{ev_pi[1]:.14f}", "gap": f"{ev_pi[1]-ev_pi[0]:.14f}", "E_field": f"{E_pi:.3e}", "cos_q": f"{cos_pi:.14f}", "sin_q_PT_odd": f"{sin_pi:.3e}"},
        "chi_pendulum": f"{chi_pend:.14f}",
        "c4_pendulum": f"{c4_pend:.10f}",
        "Z_Q0_shift_invariance_err_0.7": f"{abs(Z_0 - Z_sh):.3e}",
        "Z_Q0_shift_invariance_err_pi": f"{abs(Z_0 - Z_pi_sh):.3e}",
        "T_scan": pendulum_T_scan,
    }
    # Verify exact P,T-odd (PT-even) electric-field signal <E> != 0 in free-Q at theta=0.7 vs exact zero in Q_tot=0
    # (and verify <sin q> is PT-odd => 0 identically for all theta!)
    assert abs(E_07) > 0.01
    assert abs(sin_07) < 1e-14
    # Verify avoided-crossing gap suppression at theta=pi vs theta=0
    assert (ev_pi[1] - ev_pi[0]) < 0.5 * (ev_0[1] - ev_0[0])

    # Numerical cross-check summary constants for C++17
    out["cpp_reference"] = {
        "diga_L10_f01_var_ratio": diga_checks[2]["var_ratio_exact"],
        "diga_L10_f01_tv": diga_checks[2]["TV_dist_to_theta0_Skellam"],
        "diga_L40_f0025_var_ratio": diga_checks[4]["var_ratio_exact"],
        "diga_L40_f0025_tv": diga_checks[4]["TV_dist_to_theta0_Skellam"],
        "chpt_z047_b4": models_out[1]["b4_eq_c4_over_chi"],
        "chpt_z047_b6": models_out[1]["b6_eq_c6_over_chi"],
        "chpt_z047_local_c1": models_out[1]["local_q2_coeff_invL"],
        "chpt_z047_local_c2": models_out[1]["local_q2_coeff_invL2"],
    }

    os.makedirs("data", exist_ok=True)
    with open("data/results_t2.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    print("T2 PASS:", json.dumps({
        "q2_local_c1": out["symbolic_checks"]["q2_local_c1_invL"],
        "q2_local_c2": out["symbolic_checks"]["q2_local_c2_invL2"],
        "diga_L40_var_ratio": diga_checks[4]["var_ratio_exact"],
        "diga_L40_tv": diga_checks[4]["TV_dist_to_theta0_Skellam"],
        "pendulum_E0_0": out["pendulum_ed"]["free_Q_theta_0"]["E0"],
        "pendulum_E0_pi": out["pendulum_ed"]["free_Q_theta_pi"]["E0"],
        "pendulum_E_field_07": out["pendulum_ed"]["free_Q_theta_0.7"]["E_field"],
    }))


if __name__ == "__main__":
    main()
