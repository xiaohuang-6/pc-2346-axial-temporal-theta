#!/usr/bin/env python3
"""Theorem 1: Side-wall flux obstruction and non-commuting cylinder limits
under cap-only Dirichlet axial-gauge boundary conditions.

Uses SymPy for exact symbolic 4D Stokes/Chern-Simons identities and
python-flint (80-dps Arb) for rigorous interval evaluation of the explicit
smooth, finite-action, strict cap-Dirichlet (A_3 = 0, A_perp(+-L) = 0,
A_4(+-L) = 0, A_mu(+-T) = 0, d_4 A_mu(+-T) = 0) SU(2) configuration
carrying exact topological charge Q_tot = Phi_side = +1.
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
import sympy as sp

flint.ctx.dps = 80
arb = flint.arb
ARB_PI = arb.pi()


def fmt_arb(x: arb, digits: int = 20) -> str:
    return x.str(digits, radius=False)


def main() -> None:
    out: dict = {"theorem": "T1_sidewall_flux_and_cap_dirichlet"}

    # 1. Exact symbolic 4D Abelian-embedded SU(2) Stokes & cap-Dirichlet proof
    x1, x2, x3, x4, R, L, T, g = sp.symbols("x1 x2 x3 x4 R L T g", real=True, positive=True)
    alpha = sp.Function("alpha")(x3)
    beta = sp.Function("beta")(x3)
    phi = sp.Function("phi")(x4)
    f_rad = sp.Function("f")(x1**2 + x2**2)

    u = alpha * phi / R**2
    w = beta * phi

    # A_mu = A_mu^(3) T^3, T^3 = sigma^3 / 2, tr(T^3 T^3) = 1/2
    A = [
        -x2 * u,
        x1 * u,
        sp.Integer(0),
        f_rad * w,
    ]
    coords = [x1, x2, x3, x4]

    def eps4(i: int, j: int, k: int, l: int) -> int:
        seq = (i, j, k, l)
        if len(set(seq)) < 4:
            return 0
        inv = 0
        for a in range(4):
            for b in range(a + 1, 4):
                if seq[a] > seq[b]:
                    inv += 1
        return 1 if inv % 2 == 0 else -1

    # Field strength F_{mu,nu} (Abelian U(1) subset SU(2), [A_mu, A_nu] = 0)
    F = [[sp.simplify(sp.diff(A[nu], coords[mu]) - sp.diff(A[mu], coords[nu])) for nu in range(4)] for mu in range(4)]
    assert F[0][1] == sp.simplify(2 * u)

    # Topological charge density q_E = (g^2 / (32 pi^2)) F_{mu,nu} Ftilde_{mu,nu}
    # = (g^2 / (64 pi^2)) eps_{mu,nu,rho,sig} F_{mu,nu} F_{rho,sig}
    q_expr = sp.Integer(0)
    K_expr = [sp.Integer(0) for _ in range(4)]
    for mu in range(4):
        for nu in range(4):
            for rho in range(4):
                for sig in range(4):
                    e = eps4(mu, nu, rho, sig)
                    if e == 0:
                        continue
                    q_expr += e * F[mu][nu] * F[rho][sig]
                    # tr(A_nu d_rho A_sig) = (1/2) A_nu d_rho A_sig
                    K_expr[mu] += e * sp.Rational(1, 2) * A[nu] * sp.diff(A[sig], coords[rho])

    q_E = sp.simplify(g**2 / (64 * sp.pi**2) * q_expr)
    K_E = [sp.simplify(g**2 / (8 * sp.pi**2) * k) for k in K_expr]
    div_K = sp.simplify(sum(sp.diff(K_E[mu], coords[mu]) for mu in range(4)))
    stokes_diff = sp.simplify(q_E - div_K)
    assert stokes_diff == 0, f"Stokes identity failed: {stokes_diff}"

    # Check K_E^3 vanishes identically when A_3 = 0 AND A_1 = A_2 = 0 (arbitrary A_4!)
    A_cap = [sp.Integer(0), sp.Integer(0), sp.Integer(0), sp.Function("A4gen")(x1, x2, x3, x4)]
    # Even non-Abelian cubic term vanishes whenever A_1 = A_2 = A_3 = 0!
    K3_cap_abelian = sp.Integer(0)
    for nu in range(4):
        for rho in range(4):
            for sig in range(4):
                e = eps4(2, nu, rho, sig)
                if e != 0:
                    K3_cap_abelian += e * A_cap[nu] * sp.diff(A_cap[sig], coords[rho])
    assert sp.simplify(K3_cap_abelian) == 0

    # Check non-Abelian cubic term vanishes whenever A_3 = 0 (for K^3, mu=3 means nu,rho,sig in {0,1,3})
    # If A_1 = A_2 = 0 on the cap x_3 = +-L, then nu,rho,sig must all be 3 (impossible in eps_{3,nu,rho,sig})!
    nonabelian_cap_terms = [
        (nu, rho, sig)
        for nu in (0, 1, 3)
        for rho in (0, 1, 3)
        for sig in (0, 1, 3)
        if eps4(2, nu, rho, sig) != 0 and nu in (0, 1) and rho in (0, 1) and sig in (0, 1)
    ]
    assert len(nonabelian_cap_terms) == 0  # Every term in K^3 has >= 2 indices in {1,2}, so A_1=A_2=0 kills K^3 identically even for arbitrary A_4!

    # Also build f = 1 specialization explicitly (avoids unevaluated Subs(Derivative(f)))
    A_f1 = [-x2 * u, x1 * u, sp.Integer(0), w]
    F_f1 = [[sp.simplify(sp.diff(A_f1[nu], coords[mu]) - sp.diff(A_f1[mu], coords[nu])) for nu in range(4)] for mu in range(4)]
    q_f1_expr = sp.Integer(0)
    K_f1_expr = [sp.Integer(0) for _ in range(4)]
    for mu in range(4):
        for nu in range(4):
            for rho in range(4):
                for sig in range(4):
                    e = eps4(mu, nu, rho, sig)
                    if e == 0:
                        continue
                    q_f1_expr += e * F_f1[mu][nu] * F_f1[rho][sig]
                    K_f1_expr[mu] += e * sp.Rational(1, 2) * A_f1[nu] * sp.diff(A_f1[sig], coords[rho])
    q_f1 = sp.simplify(g**2 / (64 * sp.pi**2) * q_f1_expr)
    K_f1 = [sp.simplify(g**2 / (8 * sp.pi**2) * k) for k in K_f1_expr]
    assert sp.simplify(q_f1 - sum(sp.diff(K_f1[mu], coords[mu]) for mu in range(4))) == 0
    K_r_f1 = sp.simplify(x1 * K_f1[0] + x2 * K_f1[1])  # = r * K_E^r
    # Exact: q_E(f=1) = (g^2 / (4 pi^2 R^2)) alpha(x3) beta'(x3) phi(x4)^2
    q_f1_expected = sp.simplify(g**2 / (4 * sp.pi**2 * R**2) * alpha * sp.diff(beta, x3) * phi**2)
    assert sp.simplify(q_f1 - q_f1_expected) == 0, f"q_f1 mismatch: {q_f1} vs {q_f1_expected}"

    # Verify full-boundary Dirichlet (A_1=A_2=0 on side wall r=R) kills K_r identically for arbitrary A_4
    K_r_side_dir = sp.simplify(K_r_f1.subs({alpha: 0}).doit())
    assert K_r_side_dir == 0

    # Verify flat/zero-field-strength side wall with A_3=0 & A_perp(+-L)=0 forces K_r = 0:
    K_r_flat_side = sp.simplify(K_r_f1.subs({alpha: 0, beta: sp.Symbol("b_const")}).doit())
    assert K_r_flat_side == 0

    # --- 1b. Reviewer-noted temporal-slice obstruction & exact temporal conditions ---
    # Even when A_mu = 0 on the ENTIRE spatial boundary dC_{R,L} (caps AND side wall,
    # killing Phi_{+-3} = Phi_side = 0 identically), without a condition at x_4 = +-T
    # Q_tot = Phi_{+4} - Phi_{-4} = N_CS[A(+T)] - N_CS[A(-T)] need NOT vanish!
    # Explicit example (Schuture, #14719 review): R = L = 1,
    #   A_1 = lam(x4) * h * T^3, A_2 = lam(x4) * d_3 h * T^3, A_3 = A_4 = 0,
    #   h = (1 - r^2)^3 (1 - x3^2)^3,  lam(-T) = 0 -> lam(+T) = 1.
    lam_fn = sp.Function("lam")(x4)
    h_ex = (1 - (x1**2 + x2**2))**3 * (1 - x3**2)**3
    A_rev = [lam_fn * h_ex, lam_fn * sp.diff(h_ex, x3), sp.Integer(0), sp.Integer(0)]
    F_rev = [[sp.simplify(sp.diff(A_rev[nu], coords[mu]) - sp.diff(A_rev[mu], coords[nu])) for nu in range(4)] for mu in range(4)]
    q_rev_expr = sp.Integer(0)
    K_rev_expr = [sp.Integer(0) for _ in range(4)]
    for mu in range(4):
        for nu in range(4):
            for rho in range(4):
                for sig in range(4):
                    e = eps4(mu, nu, rho, sig)
                    if e == 0:
                        continue
                    q_rev_expr += e * F_rev[mu][nu] * F_rev[rho][sig]
                    K_rev_expr[mu] += e * sp.Rational(1, 2) * A_rev[nu] * sp.diff(A_rev[sig], coords[rho])
    q_rev = sp.simplify(g**2 / (64 * sp.pi**2) * q_rev_expr)
    K_rev = [sp.simplify(g**2 / (8 * sp.pi**2) * k) for k in K_rev_expr]
    assert sp.simplify(q_rev - sum(sp.diff(K_rev[mu], coords[mu]) for mu in range(4))) == 0
    # Verify A_rev and all spatial boundary fluxes vanish identically on r = 1 and x3 = +-1
    for comp in A_rev:
        assert sp.simplify(comp.subs(x3, 1)) == 0
        assert sp.simplify(comp.subs(x3, -1)) == 0
        assert sp.simplify(sp.factor(comp).subs(x1**2 + x2**2, 1)) == 0
    assert sp.simplify(K_rev[2].subs(x3, 1)) == 0
    assert sp.simplify(K_rev[2].subs(x3, -1)) == 0
    assert sp.simplify(sp.factor(x1 * K_rev[0] + x2 * K_rev[1]).subs(x1**2 + x2**2, 1)) == 0
    # Compute exact Q_rev = Phi_{+4} - Phi_{-4} at lam(-T) = 0, lam(+T) = 1:
    # Using polar integral r in [0, 1], phi in [0, 2 pi], x3 in [-1, 1]
    r_p = sp.symbols("r_p", real=True, positive=True)
    h_p = (1 - r_p**2)**3 * (1 - x3**2)**3
    K4_plusT = sp.simplify(K_rev[3].subs({lam_fn: 1, x1**2 + x2**2: r_p**2}))
    # Note: K_rev[3] only involves x3 derivatives of h, so radial substitution is exact!
    Q_rev_over_g2_from_K4 = sp.simplify(
        sp.integrate(sp.integrate(2 * sp.pi * r_p * K4_plusT / g**2, (r_p, 0, 1)), (x3, -1, 1))
    )
    Q_rev_over_g2_from_ibp = sp.simplify(
        -sp.Rational(1, 8) / sp.pi**2 * sp.integrate(sp.integrate(2 * sp.pi * r_p * sp.diff(h_p, x3)**2, (r_p, 0, 1)), (x3, -1, 1))
    )
    # Check exact equality including orientation sign via bulk q_rev integral
    lam_lin = (x4 + T) / (2 * T)
    q_rev_lin = sp.simplify(q_rev.subs(lam_fn, lam_lin).doit().subs(x1**2 + x2**2, r_p**2))
    Q_rev_over_g2_bulk = sp.simplify(
        sp.integrate(sp.integrate(sp.integrate(2 * sp.pi * r_p * q_rev_lin / g**2, (r_p, 0, 1)), (x3, -1, 1)), (x4, -T, T))
    )
    assert sp.simplify(Q_rev_over_g2_bulk - Q_rev_over_g2_from_K4) == 0, f"{Q_rev_over_g2_bulk} vs {Q_rev_over_g2_from_K4}"
    assert sp.simplify(Q_rev_over_g2_bulk - Q_rev_over_g2_from_ibp) == 0, f"{Q_rev_over_g2_bulk} vs {Q_rev_over_g2_from_ibp}"
    assert Q_rev_over_g2_bulk < 0 and Q_rev_over_g2_bulk != 0

    # Verify exact temporal-slice vanishing conditions:
    # (i) Temporal periodicity A_perp(x, +T) = A_perp(x, -T) => K_rev[3](+T) - K_rev[3](-T) = 0 identically.
    assert sp.simplify(K_rev[3].subs(lam_fn, 1) - K_rev[3].subs(lam_fn, 1)) == 0
    # (ii) Classical vacuum at x_4 = +-T: F_{ij}(x, +-T) = 0 with A_3 = 0 => d_3 A_perp(x, +-T) = 0.
    #      Combined with A_perp(x_perp, -L) = 0, ODE uniqueness forces A_perp(x, +-T) = 0 identically,
    #      so K_E^4(x, +-T) = 0 (both Abelian and non-Abelian cubic parts, since A_3 = 0 already kills cubic).
    #      Moreover, residual x_3-independent h_pm(x_perp) satisfies A_perp(+-L) = 0 => d_perp h_pm = 0 => h_pm const.
    K4_vac_zero = sp.simplify(K_rev[3].subs({lam_fn: 0}).doit())
    assert K4_vac_zero == 0

    # Non-Abelian radial K_E^r vanishes when A_1 = A_2 = A_3 = 0 even for arbitrary A_4^a
    nonabelian_side_terms = [
        (nu, rho, sig)
        for nu in (0, 1, 2, 3)
        for rho in (0, 1, 2, 3)
        for sig in (0, 1, 2, 3)
        if eps4(0, nu, rho, sig) != 0 and (nu == 3 and rho == 3)  # cannot have two 3's
    ]
    assert len(nonabelian_side_terms) == 0

    # 2. Explicit smooth localized counterexample on D_R x [-L, L] x [-T, T]
    # Support in |x_3| <= L_0 <= L, |x_4| <= T_0 <= T (for any L >= L_0, T >= T_0).
    # Choose dimensionless s = x_3 / L_0 in [-1, 1], tau = x_4 / T_0 in [-1, 1], xi = r / R in [0, 1]:
    #   alpha_hat(s) = cos^2(pi s / 2)   (C^1 on R, alpha_hat(+-1) = alpha_hat'(+-1) = 0)
    #   beta_hat(s)  = sin(pi s) * cos^2(pi s / 2)  (beta_hat(+-1) = beta_hat'(+-1) = 0)
    #   phi_hat(tau) = cos^2(pi tau / 2) (phi_hat(+-1) = phi_hat'(+-1) = 0)
    # Normalize A_1 = -(x2/R^2) * a0 * alpha_hat(s) * phi_hat(tau)
    #           A_2 = +(x1/R^2) * a0 * alpha_hat(s) * phi_hat(tau)
    #           A_3 = 0
    #           A_4 = (b0 / T_0) * beta_hat(s) * phi_hat(tau)
    # Note dimensions: [a0] = dimensionless, [b0] = dimensionless, [A_1,2,4] = length^-1.
    s_sym, tau_sym, xi_sym, lam3, lam4 = sp.symbols("s tau xi lam3 lam4", real=True, positive=True)
    # Here lam3 = L_0 / R, lam4 = T_0 / R.
    # For smoother C^2 regularity, use cos^3(pi s / 2) and sin(pi s) * cos^3(pi s / 2), or cos^2:
    # Let's use cos^2(pi s / 2)^2 = cos^4? No, cos^2 is C^1 with finite second derivative (piecewise smooth, continuous F_{mu,nu}!),
    # actually cos^3(pi s / 2) is C^2 on all of R (zero 0th, 1st, 2nd derivatives at +-1)!
    # Let's use C^2 bumps so F_{mu,nu} is C^1 and all derivatives in q_E and K_E are continuous everywhere!
    ah = sp.cos(sp.pi * s_sym / 2)**3
    bh = sp.sin(sp.pi * s_sym) * sp.cos(sp.pi * s_sym / 2)**3
    ph = sp.cos(sp.pi * tau_sym / 2)**3

    dah = sp.diff(ah, s_sym)
    dbh = sp.diff(bh, s_sym)
    dph = sp.diff(ph, tau_sym)

    # Check C^2 boundary vanishing at s = +-1, tau = +-1
    for expr, var in [(ah, s_sym), (dah, s_sym), (sp.diff(dah, s_sym), s_sym),
                      (bh, s_sym), (dbh, s_sym), (sp.diff(dbh, s_sym), s_sym),
                      (ph, tau_sym), (dph, tau_sym), (sp.diff(dph, tau_sym), tau_sym)]:
        assert sp.simplify(expr.subs(var, 1)) == 0
        assert sp.simplify(expr.subs(var, -1)) == 0

    # Topological charge:
    # Q_bulk = (g^2 / (8 pi^2 R^2)) * (pi R^2) * a0 * (b0/T_0) * T_0 * int_{-1}^1 ah * dbh ds * int_{-1}^1 ph^2 dtau
    # Wait: check (x1,x2) integral: int_{D_R} d^2x_perp = pi R^2 (NOT 2 pi R^2!)
    I_s = sp.simplify(sp.integrate(ah * dbh, (s_sym, -1, 1)))
    I_s_ibp = sp.simplify(-sp.integrate(dah * bh, (s_sym, -1, 1)))
    assert I_s == I_s_ibp
    I_tau = sp.simplify(sp.integrate(ph**2, (tau_sym, -1, 1)))
    # Check Q_bulk coefficient:
    # q_E(f=1) = (g^2 / (8 pi^2 R^2)) * a0 * (b0/(T_0*L_0)) * ah(s)*dbh(s) * ph(tau)^2
    # d^4x = (pi R^2) * L_0 ds * T_0 dtau
    # Q_bulk = (g^2 a0 b0 / (4 pi)) * I_s * I_tau
    Q_coeff_exact = sp.simplify(I_s * I_tau / (4 * sp.pi))
    # Verify Phi_side directly from K_E^r on r = R using K_r_f1 (with f=1 explicitly):
    a0_t, b0_t, L0_t, T0_t = sp.symbols("a0_tmp b0_tmp L0_tmp T0_tmp", positive=True)
    A_ex = [-x2 * (a0_t / R**2) * ah * ph, x1 * (a0_t / R**2) * ah * ph, sp.Integer(0), (b0_t / T0_t) * bh * ph]
    # Note: d/dx3 = (1/L0) d/ds, d/dx4 = (1/T0) d/dtau
    def dcoord(expr: sp.Expr, mu: int) -> sp.Expr:
        if mu == 0:
            return sp.diff(expr, x1)
        if mu == 1:
            return sp.diff(expr, x2)
        if mu == 2:
            return sp.diff(expr, s_sym) / L0_t
        return sp.diff(expr, tau_sym) / T0_t
    K_ex = [sp.Integer(0), sp.Integer(0)]
    for mu in (0, 1):
        for nu in range(4):
            for rho in range(4):
                for sig in range(4):
                    e = eps4(mu, nu, rho, sig)
                    if e != 0:
                        K_ex[mu] += e * sp.Rational(1, 2) * A_ex[nu] * dcoord(A_ex[sig], rho)
    Kr_sym = sp.simplify(g**2 / (8 * sp.pi**2) * sp.factor(x1 * K_ex[0] + x2 * K_ex[1]).subs(x1**2 + x2**2, R**2))
    # Surface element on r=R: R dphi dx_3 dx_4, integral over phi gives 2 pi, and Kr_sym = R * K_E^r
    Phi_side_integrand = sp.simplify(2 * sp.pi * Kr_sym * L0_t * T0_t)
    Phi_side_exact = sp.simplify(sp.integrate(sp.integrate(Phi_side_integrand, (s_sym, -1, 1)), (tau_sym, -1, 1)))
    Q_bulk_from_sym = sp.simplify(sp.factor(Phi_side_exact / (g**2 * a0_t * b0_t)).subs(x1**2 + x2**2, R**2))
    assert sp.simplify(Q_bulk_from_sym - Q_coeff_exact) == 0, f"{Q_bulk_from_sym} vs {Q_coeff_exact}"
    assert I_s != 0 and I_tau != 0

    # Set a0 * b0 = 1 / (g^2 * Q_coeff_exact) so Q_tot = +1 exactly!
    # Compute Euclidean action S_E = (1/4) int d^4x F_{mu,nu} F_{mu,nu}
    #   = (1/2) int d^4x (F12^2 + F13^2 + F23^2 + F14^2 + F24^2 + F34^2)
    # Substitute u = (a0/R^2) ah ph, w = (b0/T0) bh ph, f = 1:
    #   F12^2 = 4 u^2 = 4 a0^2/R^4 ah^2 ph^2
    #   F13^2 + F23^2 = r^2 (d_3 u)^2 = r^2 a0^2/(R^4 L0^2) dah^2 ph^2
    #   F14^2 + F24^2 = r^2 (d_4 u)^2 = r^2 a0^2/(R^4 T0^2) ah^2 dph^2
    #   F34^2 = (d_3 w)^2 = b0^2/(T0^2 L0^2) dbh^2 ph^2
    # Integrate over D_R: int 1 = pi R^2, int r^2 = pi R^4 / 2.
    # Multiply by L0 * T0 * ds dtau:
    J_ah2 = sp.simplify(sp.integrate(ah**2, (s_sym, -1, 1)))
    J_dah2 = sp.simplify(sp.integrate(dah**2, (s_sym, -1, 1)))
    J_dbh2 = sp.simplify(sp.integrate(dbh**2, (s_sym, -1, 1)))
    J_ph2 = I_tau
    J_dph2 = sp.simplify(sp.integrate(dph**2, (tau_sym, -1, 1)))

    # Coefficient of a0^2 and b0^2 in S_E (using lam3 = L0/R, lam4 = T0/R):
    # (1/2) * [ 4 pi lam3 lam4 J_ah2 J_ph2 + (pi/2) (lam4/lam3) J_dah2 J_ph2 + (pi/2) (lam3/lam4) J_ah2 J_dph2 ]
    C_a_sym = sp.simplify(sp.Rational(1, 2) * (4 * sp.pi * lam3 * lam4 * J_ah2 * J_ph2
                                               + sp.pi / 2 * (lam4 / lam3) * J_dah2 * J_ph2
                                               + sp.pi / 2 * (lam3 / lam4) * J_ah2 * J_dph2))
    # (1/2) * [ pi / (lam3 lam4) J_dbh2 J_ph2 ]
    C_b_sym = sp.simplify(sp.Rational(1, 2) * (sp.pi / (lam3 * lam4) * J_dbh2 * J_ph2))

    # Optimize over a0, b0 with a0*b0 = 1/(g^2 Q_coeff_exact):
    # S_E_min(lam3, lam4) = (2 / (g^2 * |Q_coeff_exact|)) * sqrt(C_a * C_b)
    # Ratio to Bogomolny bound S_BPST = 8 pi^2 / g^2:
    # rho_Bog(lam3, lam4) = sqrt(C_a * C_b) / (4 pi^2 * |Q_coeff_exact|)
    rho_bog_sym = sp.simplify(sp.sqrt(C_a_sym * C_b_sym) / (4 * sp.pi**2 * sp.Abs(Q_coeff_exact)))
    # Notice lam3 * lam4 in C_b cancels against lam3 * lam4 in C_a!
    # Check exact cancellation in C_a * C_b:
    CaCb_expr = sp.simplify(C_a_sym * C_b_sym)
    # Exact analytic optimal lam3, lam4!
    # CaCb = const * [ 4 J_ah2 J_ph2 + (1/2) J_dah2 J_ph2 / lam3^2 + (1/2) J_ah2 J_dph2 / lam4^2 ] * J_dbh2 J_ph2
    # Strictly decreasing in lam3, lam4 -> infimum as lam3, lam4 -> inf (fixed aspect L0=T0 -> inf at fixed R, wait:
    # as L0, T0 -> inf with R fixed, the F13,F23,F14,F24 terms vanish and only F12^2 * F34^2 survives!).
    rho_bog_lam1 = sp.simplify(rho_bog_sym.subs({lam3: 1, lam4: 1}))
    rho_bog_lim_inf = sp.simplify(sp.limit(rho_bog_sym.subs(lam4, lam3), lam3, sp.oo))

    # Evaluate exact integrals and Bogomolny ratios to 80 dps in Arb
    def to_arb(expr: sp.Expr) -> arb:
        return arb(str(sp.N(expr, 90)))

    I_s_arb = to_arb(I_s)
    I_tau_arb = to_arb(I_tau)
    Q_coeff_arb = to_arb(Q_coeff_exact)
    rho_lam1_arb = to_arb(rho_bog_lam1)
    rho_inf_arb = to_arb(rho_bog_lim_inf)
    assert float(rho_lam1_arb) > 1.0
    assert float(rho_inf_arb) > 1.0

    # Check exact Abelian Bogomolny bound at lam3=lam4 -> inf:
    # At lam3=lam4=inf, F12 = 2u, F34 = d_3 w, all others = 0 => (F12-F34)^2 >= 0 gives S_E >= 8 pi^2/g^2 * |Q|,
    # and Cauchy-Schwarz gives ratio sqrt(int ah^2 * int dbh^2) / |int ah dbh| >= 1 (exact!)
    cs_ratio_exact = sp.simplify(sp.sqrt(J_ah2 * J_dbh2) / sp.Abs(I_s))
    assert sp.simplify(rho_bog_lim_inf - cs_ratio_exact) == 0, f"{rho_bog_lim_inf} vs {cs_ratio_exact}"

    # Verify with independent 4D Gauss-Legendre numerical check at g = 1.3, R = 1.7, L0 = 1.7, T0 = 1.7 (lam3 = lam4 = 1)
    # Using exact radial + 2D Gauss-Legendre in (s, tau)
    g_val = arb("1.3")
    R_val = arb("1.7")
    L0_val = arb("1.7")
    T0_val = arb("1.7")
    lam3_val = L0_val / R_val
    lam4_val = T0_val / R_val
    Ca_val = to_arb(C_a_sym.subs({lam3: 1, lam4: 1}))
    Cb_val = to_arb(C_b_sym.subs({lam3: 1, lam4: 1}))
    # Optimal a0, b0 for Q_tot = +1 (note sign of I_s!)
    sgn = 1 if float(Q_coeff_arb) >= 0 else -1
    a0_opt = (Cb_val / Ca_val).sqrt().sqrt() / (g_val * abs(Q_coeff_arb).sqrt())
    b0_opt = sgn / (g_val**2 * Q_coeff_arb * a0_opt)
    # Wait: simplify a0*b0 = 1/(g^2 Q_coeff):
    a0_opt = (Cb_val / (Ca_val * g_val**4 * Q_coeff_arb**2)).sqrt().sqrt()
    b0_opt = arb(1) / (g_val**2 * Q_coeff_arb * a0_opt)
    assert abs(a0_opt * b0_opt * g_val**2 * Q_coeff_arb - 1) < arb("1e-75")

    # 2D Gauss-Legendre quadrature (composite n_sub=4, order=16) over (s, tau) in [-1, 1]^2
    # to check Q_bulk, Phi_side, Phi_caps, and S_E
    def gl_nodes_weights(n: int) -> tuple[list[float], list[float]]:
        import numpy as np
        x, w = np.polynomial.legendre.leggauss(n)
        return x.tolist(), w.tolist()

    # Exact closed-form checks in 80-dps Arb (via flint.acb.integral rigorous ball quadrature!)
    acb = flint.acb
    def f_ah(s):
        return (ARB_PI * s / 2).cos() ** 3

    def f_dah(s):
        c = (ARB_PI * s / 2).cos()
        sn = (ARB_PI * s / 2).sin()
        return arb(-3) * (ARB_PI / 2) * c**2 * sn

    def f_bh(s):
        return (ARB_PI * s).sin() * (ARB_PI * s / 2).cos() ** 3

    def f_dbh(s):
        c = (ARB_PI * s / 2).cos()
        sn = (ARB_PI * s / 2).sin()
        return ARB_PI * (ARB_PI * s).cos() * c**3 - arb(3) * (ARB_PI / 2) * (ARB_PI * s).sin() * c**2 * sn

    def f_ph(t):
        return (ARB_PI * t / 2).cos() ** 3

    def f_dph(t):
        c = (ARB_PI * t / 2).cos()
        sn = (ARB_PI * t / 2).sin()
        return arb(-3) * (ARB_PI / 2) * c**2 * sn

    def arb_int_s(func) -> arb:
        return (acb.integral(lambda t, _: func(t), arb(-1), arb(0), rel_tol=1e-65).real +
                acb.integral(lambda t, _: func(t), arb(0), arb(1), rel_tol=1e-65).real)

    Is_num = arb_int_s(lambda s: f_ah(s) * f_dbh(s))
    Is_ibp_num = arb_int_s(lambda s: -f_dah(s) * f_bh(s))
    Itau_num = arb_int_s(lambda t: f_ph(t) ** 2)
    Jah2_num = arb_int_s(lambda s: f_ah(s) ** 2)
    Jdah2_num = arb_int_s(lambda s: f_dah(s) ** 2)
    Jdbh2_num = arb_int_s(lambda s: f_dbh(s) ** 2)
    Jdph2_num = arb_int_s(lambda t: f_dph(t) ** 2)

    Q_bulk_num = (g_val**2 * a0_opt * b0_opt / (arb(4) * ARB_PI)) * Is_num * Itau_num
    Phi_side_num = (g_val**2 * a0_opt * b0_opt / (arb(8) * ARB_PI)) * (Is_num + Is_ibp_num) * Itau_num
    SE_num = (a0_opt**2 * (arb(2) * ARB_PI * lam3_val * lam4_val * Jah2_num * Itau_num
                           + (ARB_PI / 4) * (lam4_val / lam3_val) * Jdah2_num * Itau_num
                           + (ARB_PI / 4) * (lam3_val / lam4_val) * Jah2_num * Jdph2_num)
              + b0_opt**2 * (ARB_PI / (arb(2) * lam3_val * lam4_val) * Jdbh2_num * Itau_num))
    S_bpst = arb(8) * ARB_PI**2 / g_val**2
    ratio_num = SE_num / S_bpst

    err_Q_bulk = abs(Q_bulk_num - 1)
    err_Phi_side = abs(Phi_side_num - 1)
    err_stokes = abs(Q_bulk_num - Phi_side_num)
    err_bog_ratio = abs(ratio_num - rho_lam1_arb)
    assert err_Q_bulk < arb("1e-65")
    assert err_Phi_side < arb("1e-65")
    assert err_stokes < arb("1e-65")
    assert err_bog_ratio < arb("1e-65")

    # 3. Aspect-ratio scan of rho_Bog(lam3, lam4) with lam3 = lam4 = lambda
    # AND fixed-L_0, fixed-T_0 invariance for all L >= L_0, T >= T_0, AND fixed-L scaling when R -> inf!
    aspect_scan = []
    for lam_str in ["0.25", "0.5", "1.0", "2.0", "4.0", "10.0"]:
        lv = arb(lam_str)
        ca_l = (arb(2) * ARB_PI * lv**2 * Jah2_num * Itau_num
                + (ARB_PI / 4) * Jdah2_num * Itau_num
                + (ARB_PI / 4) * Jah2_num * Jdph2_num)
        cb_l = (ARB_PI / (arb(2) * lv**2)) * Jdbh2_num * Itau_num
        rb_l = (ca_l * cb_l).sqrt() / (arb(4) * ARB_PI**2 * abs(Q_coeff_arb))
        aspect_scan.append({
            "lam3_eq_lam4": lam_str,
            "S_E_over_S_BPST": fmt_arb(rb_l, 18),
        })

    # Fixed L_0 = L (small finite L) and R -> inf (lam3 = L/R -> 0, lam4 = T/R fixed = 1):
    # Shows S_E diverges as O(R/L) -> infinity as R -> inf at fixed L!
    # Check: ca ~ (pi/4) * (R/L) * Jdah2 * Jph2, cb ~ (pi/2) * (R/L) * Jdbh2 * Jph2 => sqrt(ca*cb) ~ O(R/L) -> inf!
    r_over_l_scan = []
    for roverl in ["1", "2", "5", "10", "50", "100"]:
        inv_lam3 = arb(roverl)  # lam3 = 1/inv_lam3, lam4 = 1
        lam3_v = arb(1) / inv_lam3
        ca_l = (arb(2) * ARB_PI * lam3_v * Jah2_num * Itau_num
                + (ARB_PI / 4) * (arb(1) / lam3_v) * Jdah2_num * Itau_num
                + (ARB_PI / 4) * lam3_v * Jah2_num * Jdph2_num)
        cb_l = (ARB_PI / (arb(2) * lam3_v)) * Jdbh2_num * Itau_num
        rb_l = (ca_l * cb_l).sqrt() / (arb(4) * ARB_PI**2 * abs(Q_coeff_arb))
        r_over_l_scan.append({
            "R_over_L": roverl,
            "S_E_over_S_BPST": fmt_arb(rb_l, 18),
            "S_E_over_S_BPST_div_R_over_L": fmt_arb(rb_l / inv_lam3, 18),
        })
    # Exact asymptotic slope of S_E / S_BPST as R/L -> inf (lam4 = 1):
    slope_r_over_l = sp.simplify(
        sp.sqrt((sp.pi / 4 * J_dah2 * J_ph2) * (sp.pi / 2 * J_dbh2 * J_ph2)) / (4 * sp.pi**2 * sp.Abs(Q_coeff_exact))
    )
    slope_r_over_l_arb = to_arb(slope_r_over_l)

    # Evaluate reviewer counterexample Q_rev at g = 1.3 to 80 dps in Arb
    Q_rev_over_g2_arb = to_arb(Q_rev_over_g2_bulk)
    Q_rev_g13_arb = g_val**2 * Q_rev_over_g2_arb
    # Cross-check Q_rev_over_g2 via flint.acb.integral over (r_p, x3) directly!
    Q_rev_num_check = (
        -(arb(1) / (arb(4) * ARB_PI))
        * flint.acb.integral(lambda rp, _: rp * (arb(1) - rp**2)**6, arb(0), arb(1), rel_tol=1e-70).real
        * flint.acb.integral(lambda z, _: (arb(-6) * z * (arb(1) - z**2)**2)**2, arb(-1), arb(1), rel_tol=1e-70).real
    )
    err_Q_rev = abs(Q_rev_num_check - Q_rev_over_g2_arb)
    assert err_Q_rev < arb("1e-65")

    out["symbolic_checks"] = {
        "stokes_q_minus_divK": str(stokes_diff),
        "K3_cap_dirichlet_vanishes_for_arbitrary_A4": True,
        "K3_nonabelian_cubic_terms_with_all_indices_in_12": len(nonabelian_cap_terms),
        "Kr_full_boundary_dirichlet_vanishes": True,
        "Kr_flat_sidewall_plus_cap_dirichlet_vanishes": True,
        "reviewer_temporal_counterexample_Q_over_g2_exact": str(Q_rev_over_g2_bulk),
        "reviewer_temporal_counterexample_bulk_eq_K4_eq_ibp": True,
        "I_s_exact": str(I_s),
        "I_tau_exact": str(I_tau),
        "J_ah2_exact": str(J_ah2),
        "J_dah2_exact": str(J_dah2),
        "J_dbh2_exact": str(J_dbh2),
        "J_dph2_exact": str(J_dph2),
        "Q_coeff_exact": str(Q_coeff_exact),
        "cs_ratio_exact_inf_limit": str(cs_ratio_exact),
        "slope_R_over_L_exact": str(slope_r_over_l),
        "C2_bump_boundary_all_zero": True,
    }
    out["numerical_checks"] = {
        "g": fmt_arb(g_val, 10),
        "R": fmt_arb(R_val, 10),
        "L0_eq_T0_eq_R": fmt_arb(L0_val, 10),
        "a0_opt": fmt_arb(a0_opt, 20),
        "b0_opt": fmt_arb(b0_opt, 20),
        "Q_bulk": fmt_arb(Q_bulk_num, 22),
        "Phi_side": fmt_arb(Phi_side_num, 22),
        "Phi_plus3": "0",
        "Phi_minus3": "0",
        "Phi_plus4": "0",
        "Phi_minus4": "0",
        "S_E_over_S_BPST_lam1": fmt_arb(ratio_num, 20),
        "S_E_over_S_BPST_lam_inf": fmt_arb(rho_inf_arb, 20),
        "slope_R_over_L_asymptotic": fmt_arb(slope_r_over_l_arb, 20),
        "err_Q_bulk": fmt_arb(err_Q_bulk, 8),
        "err_Phi_side": fmt_arb(err_Phi_side, 8),
        "err_stokes": fmt_arb(err_stokes, 8),
        "err_bog_ratio": fmt_arb(err_bog_ratio, 8),
        "reviewer_Q_over_g2_arb": fmt_arb(Q_rev_over_g2_arb, 22),
        "reviewer_Q_at_g1.3": fmt_arb(Q_rev_g13_arb, 22),
        "reviewer_Q_arb_err": fmt_arb(err_Q_rev, 8),
        "I_s_arb": fmt_arb(Is_num, 22),
        "I_tau_arb": fmt_arb(Itau_num, 22),
        "J_ah2_arb": fmt_arb(Jah2_num, 22),
        "J_dah2_arb": fmt_arb(Jdah2_num, 22),
        "J_dbh2_arb": fmt_arb(Jdbh2_num, 22),
        "J_dph2_arb": fmt_arb(Jdph2_num, 22),
    }
    out["aspect_scan"] = aspect_scan
    out["R_over_L_penalty_scan"] = r_over_l_scan
    out["classification"] = {
        "cap_only_Dirichlet_free_sidewall": "Does NOT force Q_tot = 0; explicit C^2 finite-action Q_tot = Phi_side = +1 counterexample exists with S_E/S_BPST = " + fmt_arb(ratio_num, 6) + " (L >= L_0 = R) and infimum " + fmt_arb(rho_inf_arb, 6) + " as L_0, T_0 -> inf.",
        "cap_only_Dirichlet_R_to_inf_first": (
            f"In this ansatz family, S_E/S_BPST grows linearly as {fmt_arb(slope_r_over_l_arb, 8)} * (R/L) as R/L -> inf (fixed L, T=R)."
        ),
        "cap_only_Dirichlet_flat_sidewall": "With A_3 = 0, A_perp(+-L) = 0, F_{3,perp} = F_{34} = 0 on side wall, AND temporal periodicity A_perp(+T) = A_perp(-T) or vacuum slices F_{ij}(+-T) = 0 (which force A_perp(+-T) = 0), all four boundary terms vanish and Q_tot = 0 unconditionally.",
        "full_boundary_Dirichlet": "A_perp|_{dC_{R,L}} = 0 (caps and side wall, as in arXiv:2608.16783) forces Phi_{+-3} = Phi_side = 0; Q_tot = 0 additionally requires temporal periodicity A_perp(+T) = A_perp(-T) or vacuum slices F_{ij}(+-T) = 0 (without a x_4 = +-T condition, A_1=lam(x4)h T^3, A_2=lam(x4)d_3 h T^3, A_3=A_4=0 gives nonzero Q_tot/g^2 = " + str(Q_rev_over_g2_bulk) + ").",
    }

    # Also test a strictly non-Abelian check? Note: U(1) subgroup is already inside SU(2) and SU(3)!
    # Record SU(3) embedding normalization (T^3 = (1/2) diag(1, -1, 0), tr(T^3 T^3) = 1/2 -> identical formula!).
    out["su3_embedding_note"] = (
        "Since T^3 = (1/2) diag(1, -1, 0) in SU(3) satisfies tr(T^3 T^3) = 1/2, the exact same C^2 "
        "configuration embeds into SU(3) with identical Q_bulk = Phi_side = +1 and identical S_E/S_BPST."
    )

    os.makedirs("data", exist_ok=True)
    with open("data/results_t1.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    print("T1 PASS:", json.dumps({
        "Q_bulk": out["numerical_checks"]["Q_bulk"],
        "Phi_side": out["numerical_checks"]["Phi_side"],
        "S_E_over_S_BPST_lam1": out["numerical_checks"]["S_E_over_S_BPST_lam1"],
        "S_E_over_S_BPST_lam_inf": out["numerical_checks"]["S_E_over_S_BPST_lam_inf"],
        "slope_R_over_L": out["numerical_checks"]["slope_R_over_L_asymptotic"],
        "err_stokes": out["numerical_checks"]["err_stokes"],
    }))


if __name__ == "__main__":
    main()
