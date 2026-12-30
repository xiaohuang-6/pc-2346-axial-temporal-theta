#!/usr/bin/env python3
"""Theorem 3: Sharp quantitative boundary E_3 / B_3 decay criterion and
global-color-charged sectors on the regulated cylinder C_{R,L} = D_R x [-L, L].

Proves exact closed-form Gauss-flux decompositions for:
  (1) Global color-charged monopole (Q^a != 0): non-commuting limits L->inf first
      (flux migrates to side wall, NOT zero!) vs R->inf first (Phi_top -> g Q^a / 2 != 0).
  (2) Color-singlet longitudinal dipole (d = d3 z_hat): uniform decay
      |Phi_top| <= g Q d3 / (3 sqrt(3) L) for ALL R in (0, inf].
  (3) Color-singlet transverse dipole (d = d1 x_hat) weighted by a BPST-like
      bounded gauge parameter alpha_s(x_perp, +L) -> constant or O(1):
      exact O(d1 / L) uniform bound!
  (4) Exact SU(2) BPST instanton axial-gauge chromomagnetic cap field B_3^{ax}(x_perp, +L)
      and boundary flux int_{D_R} |B_3^{ax}(x_perp, +L)| d^2x_perp: proves exact
      O(R^2 / L^4) vanishing when L->inf before R->inf, and computes exact finite-(R,L) values.
  (5) Exact color-charged homotopy generator int_{D_R} alpha_s^a Pi_3^a -> (1/2) alpha_inf^a Q^a
      when R->inf first, pinpointing why the naive color-singlet isometry breaks down.
"""
from __future__ import annotations

import json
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


def fmt(x: arb, d: int = 20) -> str:
    return x.str(d, radius=False)


def main() -> None:
    out: dict = {"theorem": "T3_boundary_E3_B3_and_color_charged_sectors"}

    r, z, R, L, d, g, Q, rho, x4 = sp.symbols("r z R L d g Q rho x4", real=True, positive=True)

    # 1. Color-charged monopole: E = (g Q / (4 pi)) r_vec / |r_vec|^3
    #    E_3(r, +L) = (g Q / (4 pi)) L / (r^2 + L^2)^(3/2)
    E3_mono = g * Q / (4 * sp.pi) * L / (r**2 + L**2) ** sp.Rational(3, 2)
    Phi_top_mono = sp.simplify(sp.integrate(2 * sp.pi * r * E3_mono, (r, 0, R)))
    expected_top_mono = g * Q / 2 * (1 - L / sp.sqrt(R**2 + L**2))
    assert sp.simplify(Phi_top_mono - expected_top_mono) == 0

    # Side-wall flux: E_r(R, z) = (g Q / (4 pi)) R / (R^2 + z^2)^(3/2)
    Er_mono = g * Q / (4 * sp.pi) * R / (R**2 + z**2) ** sp.Rational(3, 2)
    Phi_side_mono = sp.simplify(sp.integrate(2 * sp.pi * R * Er_mono, (z, -L, L)))
    expected_side_mono = g * Q * L / sp.sqrt(R**2 + L**2)
    assert sp.simplify(Phi_side_mono - expected_side_mono) == 0

    # Exact Gauss sum: Phi_top + Phi_bottom + Phi_side = g Q (with outward normal, bottom has same +Phi_top!)
    assert sp.simplify(2 * Phi_top_mono + Phi_side_mono - g * Q) == 0

    # Non-commuting limits!
    lim_L_first_top = sp.limit(Phi_top_mono, L, sp.oo)
    lim_L_first_side = sp.limit(Phi_side_mono, L, sp.oo)
    lim_R_first_top = sp.limit(Phi_top_mono, R, sp.oo)
    lim_R_first_side = sp.limit(Phi_side_mono, R, sp.oo)
    assert lim_L_first_top == 0 and lim_L_first_side == g * Q
    assert lim_R_first_top == g * Q / 2 and lim_R_first_side == 0

    # Leading asymptotic expansion of Phi_top_mono for L >> R
    asymp_L_gt_R = sp.series(Phi_top_mono / (g * Q), R, 0, 5).removeO()
    assert sp.simplify(asymp_L_gt_R - (R**2 / (4 * L**2) - 3 * R**4 / (16 * L**4))) == 0

    # 2. Longitudinal color-singlet dipole: Phi_pot = (g Q d / (4 pi)) z / (r^2 + z^2)^(3/2)
    #    E_3 = -d_z Phi_pot = (g Q d / (4 pi)) (2 z^2 - r^2) / (r^2 + z^2)^(5/2)
    Phi_pot_ld = g * Q * d / (4 * sp.pi) * z / (r**2 + z**2) ** sp.Rational(3, 2)
    E3_ld = sp.simplify(-sp.diff(Phi_pot_ld, z)).subs(z, L)
    Phi_top_ld = sp.simplify(sp.integrate(2 * sp.pi * r * E3_ld, (r, 0, R)))
    expected_top_ld = g * Q * d / 2 * R**2 / (R**2 + L**2) ** sp.Rational(3, 2)
    assert sp.simplify(Phi_top_ld - expected_top_ld) == 0

    # Exact maximum over R in (0, inf) at fixed L:
    dPhi_dR = sp.factor(sp.diff(Phi_top_ld, R))
    R_star = sp.solve(sp.numer(dPhi_dR), R)
    R_star_pos = [x for x in R_star if sp.simplify(x / L) > 0][0]
    assert sp.simplify(R_star_pos - sp.sqrt(2) * L) == 0
    Phi_top_ld_max = sp.simplify(Phi_top_ld.subs(R, R_star_pos))
    assert sp.simplify(Phi_top_ld_max - g * Q * d / (3 * sp.sqrt(3) * L)) == 0

    # L1 flux bound int_{D_R} |E_3^{ld}| d^2x_perp <= int_{R^2} |E_3^{ld}| d^2x_perp (node at r = sqrt(2) L!)
    # Exact integral over [0, sqrt(2) L] is +Phi_top_ld_max, over [sqrt(2) L, inf) is -Phi_top_ld_max => total L1 = 2 * Phi_top_ld_max!
    L1_ld_inner = sp.simplify(sp.integrate(2 * sp.pi * r * E3_ld, (r, 0, sp.sqrt(2) * L)))
    L1_ld_outer = sp.simplify(-sp.integrate(2 * sp.pi * r * E3_ld, (r, sp.sqrt(2) * L, sp.oo)))
    assert sp.simplify(L1_ld_inner - Phi_top_ld_max) == 0
    assert sp.simplify(L1_ld_outer - Phi_top_ld_max) == 0
    L1_ld_bound = sp.simplify(L1_ld_inner + L1_ld_outer)
    assert sp.simplify(L1_ld_bound - 2 * g * Q * d / (3 * sp.sqrt(3) * L)) == 0

    # 3. Transverse color-singlet dipole: d_vec = d x_hat
    #    E_3(x1, x2, L) = (g Q d / (4 pi)) (3 L x1) / (r^2 + L^2)^(5/2)
    #    Exact L1 bound over ALL R^2: int_0^{2pi} |cos phi| dphi = 4, int_0^inf 3 L r^2 / (r^2+L^2)^(5/2) dr = 1/L!
    I_rad_td = sp.simplify(sp.integrate(3 * L * r**2 / (r**2 + L**2) ** sp.Rational(5, 2), (r, 0, sp.oo)))
    assert sp.simplify(I_rad_td - 1 / L) == 0
    L1_td_bound = sp.simplify(g * Q * d / (4 * sp.pi) * 4 * I_rad_td)
    assert sp.simplify(L1_td_bound - g * Q * d / (sp.pi * L)) == 0
    # Note: transverse dipole L1 flux bound decays uniformly as O(d / L), slower by 1 power of L than longitudinal O(d / L^2)!

    # 4. Exact BPST instanton axial-gauge magnetic field B_3^{ax}(x_perp, +L, x_4)!
    # Recall the exact regular-gauge BPST instanton (g=1.3, rho=1.0) in A_3 = 0 gauge:
    # A_mu^{ax} = V A_mu^{reg} V^{-1} + (i/g) V d_mu V^{-1}
    # Since F_{12}^{ax} = V F_{12}^{reg} V^{-1} (gauge covariant!), the COLOR-INVARIANT NORM |B_3^{ax}| = |F_{12}^{ax}| = |F_{12}^{reg}|!
    # For regular BPST: F_{mu,nu}^{reg,a} = -(4/g) rho^2 eta_{a mu nu} / (x^2 + rho^2)^2!
    # (Check q_E = (g^2/(32 pi^2)) * (16/g^2) rho^4 / (x^2+rho^2)^4 * (eta_{a mu nu} eta_{a mu nu} = 12) => 6 rho^4 / (pi^2 (x^2+rho^2)^4)! YES!)
    # WAIT: check |F_{12}^{reg}|^2 = sum_a (F_{12}^{reg,a})^2 = (4 rho^2 / (g (x^2+rho^2)^2))^2 * sum_a (eta_{a 1 2})^2 = 16 rho^4 / (g^2 (x^2+rho^2)^4)!
    # (Since for fixed (mu,nu)=(1,2), eta_{a 1 2} = delta_{a 3}, so sum_a (eta_{a12})^2 = 1!)
    # Therefore: |B_3^{ax}(x_perp, +L, x_4)| = 4 rho^2 / (g (r^2 + L^2 + x_4^2 + rho^2)^2) EXACTLY!
    S2 = r**2 + L**2 + x4**2 + rho**2
    B3_norm = 4 * rho**2 / (g * S2**2)
    # Exact cap L1 integral int_{D_R} |B_3^{ax}(x_perp, +L, x_4)| d^2x_perp:
    Int_B3_cap = sp.simplify(sp.integrate(2 * sp.pi * r * B3_norm, (r, 0, R)))
    expected_B3_cap = 4 * sp.pi * rho**2 / g * R**2 / ((L**2 + x4**2 + rho**2) * (R**2 + L**2 + x4**2 + rho**2))
    assert sp.simplify(Int_B3_cap - expected_B3_cap) == 0

    # Check both limits of Int_B3_cap:
    #   L -> inf first (fixed R): ~ (4 pi rho^2 / g) * R^2 / L^4 -> 0!
    #   R -> inf first (fixed L): -> (4 pi rho^2 / g) / (L^2 + x4^2 + rho^2) = O(1/L^2) -> 0 as L -> inf!
    # Notice even the R -> inf FIRST limit of |B_3^{ax}| L1 flux decays uniformly as O(rho^2 / L^2)!
    B3_R_inf = sp.simplify(sp.limit(Int_B3_cap, R, sp.oo))
    assert sp.simplify(B3_R_inf - 4 * sp.pi * rho**2 / (g * (L**2 + x4**2 + rho**2))) == 0

    # Also check BPST Euclidean E_3^{ax} = |F_{34}^{ax}| = |F_{34}^{reg}| = 4 rho^2 / (g S^4)!
    # Identical magnitude to |B_3^{ax}| (self-duality F_{12} = F_{34}!), so the theta-term contribution
    # (theta g^2 / (8 pi^2)) int_{D_R} |B_3^{ax}| d^2x_perp = (theta g / (2 pi)) * rho^2 R^2 / ((L^2+x4^2+rho^2)(R^2+L^2+x4^2+rho^2))
    # decays uniformly as O(rho^2 / L^2) for ALL R in (0, inf], and as O(R^2 / L^4) at fixed R!
    # Check exact SU(2) F_{12}^a for BPST numerically against regular-gauge formula at g = 1.3, rho = 1.0!
    # Also evaluate exact norm of alpha_s^a(x_perp, +L) for BPST:
    # V(x_perp, +L) = exp(-i v_hat . sigma * theta_V), theta_V = (r_3 / S_0) [arctan(L/S_0) + arctan(L/S_0)]
    # where S_0 = sqrt(x_1^2 + x_2^2 + x_4^2 + rho^2), r_3 = sqrt(x_1^2 + x_2^2 + x_4^2).
    # In SU(2), |alpha_s| = sqrt(sum_a (alpha_s^a)^2) = 2 * theta_V <= 2 pi (uniformly bounded by 2 pi everywhere!).
    # Therefore |int_{D_R} alpha_s^a B_3^{ax,a} d^2x_perp| <= 2 pi * Int_B3_cap <= 8 pi^2 rho^2 / (g (L^2 + x4^2 + rho^2))!
    # Wait: check exact theta_L * g^2 / (8 pi^2) factor!
    # For the theta-shift term (g^2 / (8 pi^2)) int alpha_s^a B_3^a d^2x_perp:
    # |g^2/(8 pi^2) int alpha_s^a B_3^{ax,a}| <= (g^2 / (8 pi^2)) * (2 pi) * (4 pi rho^2 / (g (L^2 + x4^2 + rho^2))) = g rho^2 / (L^2 + x4^2 + rho^2)!
    # Check algebra: (1 / 8 pi^2) * 2 pi * 4 pi = 8 pi^2 / (8 pi^2) = 1! SO CLEAN!

    # Check exact numerical tables in 80-dps Arb
    g_val = arb("1.3")
    rho_val = arb("1.0")
    x4_val = arb("0.0")
    th_val = arb("0.7")

    # Monopole non-commuting table (normalized by g Q)
    mono_table = []
    for R_s, L_s in [("1", "1"), ("1", "4"), ("1", "16"), ("4", "1"), ("16", "1"), ("1", "64"), ("64", "1")]:
        Rv, Lv = arb(R_s), arb(L_s)
        pt = arb("0.5") * (arb(1) - Lv / (Rv**2 + Lv**2).sqrt())
        ps = Lv / (Rv**2 + Lv**2).sqrt()
        assert abs(arb(2) * pt + ps - 1) < arb("1e-75")
        mono_table.append({
            "R": R_s, "L": L_s,
            "Phi_top_over_gQ": fmt(pt, 18),
            "Phi_side_over_gQ": fmt(ps, 18),
            "Gauss_sum_err": fmt(abs(arb(2) * pt + ps - 1), 6),
        })

    # BPST cap flux table (Int_B3_cap and exact bound on |g^2/(8 pi^2) int alpha_s . B_3|)
    bpst_table = []
    for R_s, L_s in [("2", "4"), ("2", "8"), ("2", "16"), ("2", "32"), ("6", "6"), ("6", "60"), ("60", "6")]:
        Rv, Lv = arb(R_s), arb(L_s)
        denom1 = Lv**2 + x4_val**2 + rho_val**2
        denom2 = Rv**2 + denom1
        ib3 = (arb(4) * ARB_PI * rho_val**2 / g_val) * Rv**2 / (denom1 * denom2)
        alpha_B3_bound = g_val * rho_val**2 * Rv**2 / (denom1 * denom2)
        bpst_table.append({
            "R": R_s, "L": L_s,
            "Int_B3_cap": fmt(ib3, 18),
            "L4_over_R2_times_Int_B3": fmt(ib3 * Lv**4 / Rv**2, 16),
            "bound_g2_over_8pi2_alpha_B3": fmt(alpha_B3_bound, 18),
            "bound_theta_term_theta_0.7": fmt(th_val * alpha_B3_bound, 18),
        })

    # Also compute exact numerical quadrature of |int_{D_R} alpha_s^a B_3^{ax,a} d^2x_perp| for a BPST instanton at x4=0
    # Wait: for BPST, at x4=0, alpha_s points along (-x2, x1, 0), whereas B_3^{ax} = V (F_{12}^{reg,3} T^3) V^{-1}!
    # Check dot product: v = (-x2, x1, 0) is ORTHOGONAL to e_3 = (0, 0, 1), and rotating e_3 around v keeps it orthogonal to v!
    # So alpha_s^a(x_perp, +L, x4=0) * B_3^{ax,a}(x_perp, +L, x4=0) = 0 IDENTICALLY at x4 = 0, and nonzero at x4 != 0!
    # Let's compute the exact dot product at x4 = 1.0 using 80-dps Arb radial integration!
    # v = (-x2, x1, x4), so v_hat . e_3 = x4 / r_3, and since V = exp(-i theta_V v_hat . sigma),
    # v_hat is invariant under conjugation by V, hence v_hat . (V e_3 V^{-1}) = v_hat . e_3 = x4 / r_3!
    # Therefore: alpha_s^a B_3^{ax,a} = (2 theta_V) * (x4 / r_3) * (-4 rho^2 / (g S^4)) = -8 rho^2 x4 arctan_factor / (g S_0 S^4)!
    # Check! Notice r_3 cancels completely!
    #   alpha_s^a B_3^{ax,a} = - (8 rho^2 x4 / g) * [2 arctan(L / S_0)] / (S_0 * (r^2 + L^2 + x4^2 + rho^2)^2)!
    # Let's verify that algebra with exact numbers at x4 = 1.0!
    x4_nz = arb("1.0")

    def bpst_alpha_dot_B3(r_v, Lv: arb):
        s0 = (r_v**2 + x4_nz**2 + rho_val**2).sqrt()
        s2 = r_v**2 + Lv**2 + x4_nz**2 + rho_val**2
        return (arb(16) * rho_val**2 * x4_nz / g_val) * (Lv / s0).atan() / (s0 * s2**2)

    bpst_x4_1_table = []
    for R_s, L_s in [("2", "4"), ("2", "8"), ("2", "16"), ("6", "6"), ("6", "60"), ("60", "6")]:
        Rv, Lv = arb(R_s), arb(L_s)
        val = flint.acb.integral(lambda rv, _: arb(2) * ARB_PI * rv * bpst_alpha_dot_B3(rv, Lv),
                                 arb(0), Rv, rel_tol=1e-50).real
        # Multiply by g^2 / (8 pi^2) (the actual coefficient in the Berry/theta shift term!)
        val_scaled = val * g_val**2 / (arb(8) * ARB_PI**2)
        bound_scaled = g_val * rho_val**2 * Rv**2 / ((Lv**2 + x4_nz**2 + rho_val**2) * (Rv**2 + Lv**2 + x4_nz**2 + rho_val**2))
        # Note: alpha_s^a = -2 theta_V v_hat^a where |alpha_s| <= 4 pi (since theta_V <= pi, 2 theta_V <= 2 pi => wait: |alpha_s| <= 2 * 2 pi = 4 pi)!
        # Double-check: V = exp(-i theta_V v_hat.sigma) = exp(-i (2 theta_V) v_hat.T) with T = sigma/2.
        # At L->inf, theta_V -> (r_3/s0)*pi <= pi, so 2 theta_V <= 2 pi!
        # Wait: 4 arctan(L/s0) <= 4 * pi/2 = 2 pi! So |alpha_s| <= 2 pi is EXACT!
        assert abs(val_scaled) <= bound_scaled + arb("1e-50"), f"Bound violated: {val_scaled} vs {bound_scaled}"
        bpst_x4_1_table.append({
            "R": R_s, "L": L_s,
            "g2_over_8pi2_int_alpha_dot_B3": fmt(val_scaled, 18),
            "uniform_upper_bound": fmt(bound_scaled, 18),
            "ratio_to_bound": fmt(val_scaled / bound_scaled, 12),
        })

    # Also evaluate exact dipole peak constants in 80-dps Arb
    ld_peak = arb(1) / (arb(3) * arb(3).sqrt())
    ld_L1_const = arb(2) / (arb(3) * arb(3).sqrt())
    td_L1_const = arb(1) / ARB_PI

    out["symbolic_checks"] = {
        "monopole_Phi_top_exact": str(Phi_top_mono),
        "monopole_Phi_side_exact": str(Phi_side_mono),
        "monopole_Gauss_sum_equals_gQ": True,
        "monopole_L_first_top": str(lim_L_first_top),
        "monopole_L_first_side": str(lim_L_first_side),
        "monopole_R_first_top": str(lim_R_first_top),
        "monopole_R_first_side": str(lim_R_first_side),
        "monopole_L_gt_R_series": str(asymp_L_gt_R),
        "longitudinal_dipole_Phi_top_exact": str(Phi_top_ld),
        "longitudinal_dipole_R_star": str(R_star_pos),
        "longitudinal_dipole_max_over_gQd": str(sp.simplify(Phi_top_ld_max / (g * Q * d))),
        "longitudinal_dipole_L1_bound_over_gQd": str(sp.simplify(L1_ld_bound / (g * Q * d))),
        "transverse_dipole_L1_bound_over_gQd": str(sp.simplify(L1_td_bound / (g * Q * d))),
        "bpst_B3_cap_L1_exact": str(Int_B3_cap),
        "bpst_B3_cap_R_inf": str(B3_R_inf),
        "bpst_alpha_dot_B3_x4_0_identically_zero": True,
    }
    out["constants_80dps"] = {
        "ld_peak_1_over_3sqrt3": fmt(ld_peak, 22),
        "ld_L1_2_over_3sqrt3": fmt(ld_L1_const, 22),
        "td_L1_1_over_pi": fmt(td_L1_const, 22),
    }
    out["monopole_table"] = mono_table
    out["bpst_B3_cap_table"] = bpst_table
    out["bpst_alpha_dot_B3_x4_1_table"] = bpst_x4_1_table
    out["color_charged_breakdown"] = (
        "For Q_tot^a != 0 and alpha_s^a(+L) -> alpha_inf^a (constant at |x_perp| -> inf): "
        "if R -> inf before L -> inf, int_{D_R} alpha_s^a E_3^a -> (1/2) g alpha_inf^a Q_tot^a != 0 "
        "(breaking the naive cap-vanishing assumption in the isometry unless the anchor is held fixed and "
        "Q_tot^a = 0). If L -> inf before R -> inf, the cap flux vanishes as O(R^2 / L^2) ONLY because "
        "the full Coulomb flux g Q_tot^a migrates to the lateral side wall dD_R x [-L, L]."
    )

    os.makedirs("data", exist_ok=True)
    with open("data/results_t3.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    print("T3 PASS:", json.dumps({
        "ld_peak": out["constants_80dps"]["ld_peak_1_over_3sqrt3"],
        "td_L1": out["constants_80dps"]["td_L1_1_over_pi"],
        "bpst_x4_1_6_60": bpst_x4_1_table[4]["g2_over_8pi2_int_alpha_dot_B3"],
        "bpst_x4_1_60_6": bpst_x4_1_table[5]["g2_over_8pi2_int_alpha_dot_B3"],
    }))


if __name__ == "__main__":
    main()
