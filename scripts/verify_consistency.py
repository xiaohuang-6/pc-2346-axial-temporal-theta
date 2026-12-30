#!/usr/bin/env python3
"""Master consistency checker for PC-2346: cross-checks data/results_t{1..4}.json,
data/audit_report.json, and independent zero-warning ISO C++17 output."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("Refusing to run with Python optimization enabled (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def parse_cpp(text: str) -> dict[str, float]:
    vals: dict[str, float] = {}
    for line in text.splitlines():
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    vals[k] = float(v)
                except ValueError:
                    pass
    return vals


def main() -> None:
    t1 = load_json("data/results_t1.json")
    t2 = load_json("data/results_t2.json")
    t3 = load_json("data/results_t3.json")
    t4 = load_json("data/results_t4.json")
    aud = load_json("data/audit_report.json")

    # Internal theorem invariants
    assert t1["symbolic_checks"]["stokes_q_minus_divK"] == "0"
    assert abs(float(t1["numerical_checks"]["Q_bulk"]) - 1.0) < 1e-18
    assert abs(float(t1["numerical_checks"]["Phi_side"]) - 1.0) < 1e-18
    assert abs(float(t1["numerical_checks"]["err_stokes"])) < 1e-18
    assert float(t1["numerical_checks"]["S_E_over_S_BPST_lam1"]) > 1.0
    assert float(t1["numerical_checks"]["S_E_over_S_BPST_lam_inf"]) > 1.0
    assert t1["symbolic_checks"]["K3_nonabelian_cubic_terms_with_all_indices_in_12"] == 0
    assert t1["symbolic_checks"]["reviewer_temporal_counterexample_bulk_eq_K4_eq_ibp"] is True
    assert float(t1["numerical_checks"]["reviewer_Q_over_g2_arb"]) < 0.0
    assert float(t1["numerical_checks"]["reviewer_Q_arb_err"]) < 1e-60

    assert t2["symbolic_checks"]["diga_c1_matches_I1_I0"] is True
    assert t2["symbolic_checks"]["diga_c2_matches_I1_I0"] is True
    assert float(t2["pendulum_ed"]["Z_Q0_shift_invariance_err_0.7"]) < 1e-13
    assert float(t2["pendulum_ed"]["Z_Q0_shift_invariance_err_pi"]) < 1e-13
    assert abs(float(t2["pendulum_ed"]["free_Q_theta_0.7"]["E_field"])) > 0.01
    assert abs(float(t2["pendulum_ed"]["free_Q_theta_0.7"]["sin_q_PT_odd"])) < 1e-13
    for row in t2["diga_bessel_checks"]:
        assert float(row["norm_err"]) < 1e-45

    assert t3["symbolic_checks"]["monopole_Gauss_sum_equals_gQ"] is True
    assert t3["symbolic_checks"]["monopole_L_first_top"] == "0"
    assert t3["symbolic_checks"]["monopole_R_first_top"] == "Q*g/2"
    assert t3["symbolic_checks"]["bpst_alpha_dot_B3_x4_0_identically_zero"] is True
    for row in t3["monopole_table"]:
        assert float(row["Gauss_sum_err"]) < 1e-70

    assert t4["weyl_haar_checks"]["SU2_symbolic_norm"] == "1"
    assert t4["weyl_haar_checks"]["SU3_symbolic_norm"] == "1"
    assert float(t4["weyl_haar_checks"]["SU2_arb80_err"]) < 1e-65
    assert float(t4["weyl_haar_checks"]["SU3_arb80_err"]) < 1e-65
    assert float(t4["su2_two_plaquette_ladder_ed"]["err_6j_vs_direct_Haar_3D_quadrature"]) < 1e-12
    assert float(t4["u1_cube_checks"]["exact_discrete_bianchi_div_B"]) < 1e-13
    assert float(t4["u1_cube_checks"]["max_plaq_diff_temporal_vs_axial_tree"]) < 1e-13
    ratio_b = float(t4["su2_lattice_bianchi_oa2"]["scaling_ratio_last_halving"])
    assert 3.5 < ratio_b < 4.5

    assert "theta = 0" in t4["scope_note"]
    assert "discretization error" in t4["scope_note"]

    # Dynamic audit schema checks (no hardcoded fake summaries!)
    assert aud["n_checked_by_calculation"] == len(aud["checked_by_calculation"])
    assert aud["n_flagged"] == sum(1 for x in aud["checked_by_calculation"] if x["flagged"])
    assert aud["n_manual_reading_only"] == len(aud["manual_reading_only"])
    assert aud["n_checked_by_calculation"] >= 12
    assert aud["n_flagged"] >= 3
    aud_by_id = {x["id"]: x for x in aud["checked_by_calculation"]}
    assert "AUD-11" in aud_by_id and aud_by_id["AUD-11"]["flagged"] is False
    assert "AUD-12" in aud_by_id and aud_by_id["AUD-12"]["flagged"] is False

    # Independent ISO C++17 cross-check
    cpp_bin = os.environ.get("PC2346_CPP_BIN", "./cpp/verify_pc2346")
    proc = subprocess.run([cpp_bin], check=True, capture_output=True, text=True)
    cv = parse_cpp(proc.stdout)

    t1_d_lam1 = abs(cv["T1_rho_lam1"] - float(t1["numerical_checks"]["S_E_over_S_BPST_lam1"]))
    t1_d_inf = abs(cv["T1_rho_inf"] - float(t1["numerical_checks"]["S_E_over_S_BPST_lam_inf"]))
    t1_d_slope = abs(cv["T1_slope_R_over_L"] - float(t1["numerical_checks"]["slope_R_over_L_asymptotic"]))
    t1_d_rev = abs(cv["T1_rev_Q_over_g2"] - float(t1["numerical_checks"]["reviewer_Q_over_g2_arb"]))
    t1_max = max(t1_d_lam1, t1_d_inf, t1_d_slope, t1_d_rev, cv["T1_Is_ibp_err"])

    # Parse both T2_L10 and T2_L40 lines cleanly
    t2_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("T2_")]
    t2_l10 = parse_cpp(t2_lines[0])
    t2_l40 = parse_cpp(t2_lines[1])
    t2_d_v10 = abs(t2_l10["T2_L10_var_ratio"] - float(t2["cpp_reference"]["diga_L10_f01_var_ratio"]))
    t2_d_tv10 = abs(t2_l10["tv"] - float(t2["cpp_reference"]["diga_L10_f01_tv"]))
    t2_d_v40 = abs(t2_l40["T2_L40_var_ratio"] - float(t2["cpp_reference"]["diga_L40_f0025_var_ratio"]))
    t2_d_tv40 = abs(t2_l40["tv"] - float(t2["cpp_reference"]["diga_L40_f0025_tv"]))
    t2_max = max(t2_d_v10, t2_d_tv10, t2_d_v40, t2_d_tv40)

    t3_d_6_60 = abs(cv["T3_R6_L60_alpha_B3"] - float(t3["bpst_alpha_dot_B3_x4_1_table"][4]["g2_over_8pi2_int_alpha_dot_B3"]))
    t3_d_60_6 = abs(cv["T3_R60_L6_alpha_B3"] - float(t3["bpst_alpha_dot_B3_x4_1_table"][5]["g2_over_8pi2_int_alpha_dot_B3"]))
    t3_max = max(t3_d_6_60, t3_d_60_6)

    t4_d_b0625 = abs(cv["T4_bianchi_a0.0625"] - float(t4["su2_lattice_bianchi_oa2"]["scan"][-1]["cent_div_B_norm"]))
    t4_d_rat = abs(cv["T4_bianchi_ratio"] - float(t4["su2_lattice_bianchi_oa2"]["scaling_ratio_last_halving"]))
    t4_max = max(cv["T4_SU2_haar_err"], cv["T4_SU3_haar_err"], t4_d_b0625, t4_d_rat)

    assert t1_max < 1e-13, f"T1 C++ mismatch: {t1_max}"
    assert t2_max < 1e-13, f"T2 C++ mismatch: {t2_max}"
    assert t3_max < 1e-13, f"T3 C++ mismatch: {t3_max}"
    # T4 Bianchi ratio divides O(a^2) clover differences by a^3 (1/0.0625^3 = 4096),
    # yielding expected ~1.2e-11 IEEE-754 cancellation floor between Python and C++17.
    assert t4_max < 1e-10, f"T4 C++ mismatch: {t4_max}"

    print(f"CONSISTENCY PASS: C++17 diffs T1={t1_max:.2e} T2={t2_max:.2e} T3={t3_max:.2e} T4={t4_max:.2e} | "
          f"audit checked={aud['n_checked_by_calculation']} flagged={aud['n_flagged']} manual={aud['n_manual_reading_only']}")


if __name__ == "__main__":
    main()
