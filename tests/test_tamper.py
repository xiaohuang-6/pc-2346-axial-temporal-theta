#!/usr/bin/env python3
"""Adversarial tamper test suite (35 tests) for PC-2346.

Every single test copies the required files into an isolated temporary directory,
injects a specific mathematical/data/manifest/optimization corruption, and asserts
that the corresponding verifier REJECTS it with a nonzero exit code.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("Refusing to run with Python optimization enabled (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)


def make_sandbox(repo: str, tmp: str) -> None:
    for sub in ("data", "scripts", "cpp"):
        dst = os.path.join(tmp, sub)
        if os.path.isdir(os.path.join(repo, sub)):
            shutil.copytree(os.path.join(repo, sub), dst)
    for fn in ("manifest.json",):
        src = os.path.join(repo, fn)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(tmp, fn))


def mutate_json(path: str, fn) -> None:
    with open(path) as f:
        d = json.load(f)
    fn(d)
    with open(path, "w") as f:
        json.dump(d, f, indent=2, sort_keys=True)


def run_check(cwd: str, cmd: list[str], env_extra: dict | None = None) -> int:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    return p.returncode


def check_manifest_in_dir(cwd: str) -> int:
    code = r"""
import hashlib, json, os, sys
m = json.load(open("manifest.json"))
for rel, exp in m["files"].items():
    p = os.path.join(".", rel)
    if not os.path.isfile(p):
        sys.exit(1)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if h != exp:
        sys.exit(1)
sys.exit(0)
"""
    return run_check(cwd, [sys.executable, "-c", code])


def main() -> None:
    repo = os.getcwd()
    cpp_bin = os.path.abspath("cpp/verify_pc2346")
    assert os.path.isfile(cpp_bin), f"Missing compiled C++ binary: {cpp_bin}"

    cases: list[tuple[str, object]] = []

    def add_data_tamper(name: str, rel_json: str, mutator) -> None:
        def _run() -> bool:
            with tempfile.TemporaryDirectory() as tmp:
                make_sandbox(repo, tmp)
                mutate_json(os.path.join(tmp, rel_json), mutator)
                rc = run_check(tmp, [sys.executable, "scripts/verify_consistency.py"],
                               {"PC2346_CPP_BIN": os.path.join(tmp, "cpp/verify_pc2346")})
                return rc != 0
        cases.append((name, _run))

    # T1 tampers (6)
    add_data_tamper("T01_t1_stokes_nonzero", "data/results_t1.json",
                    lambda d: d["symbolic_checks"].__setitem__("stokes_q_minus_divK", "1"))
    add_data_tamper("T02_t1_Q_bulk_corrupted", "data/results_t1.json",
                    lambda d: d["numerical_checks"].__setitem__("Q_bulk", "0.99"))
    add_data_tamper("T03_t1_Phi_side_zeroed", "data/results_t1.json",
                    lambda d: d["numerical_checks"].__setitem__("Phi_side", "0.0"))
    add_data_tamper("T04_t1_bogomolny_violated", "data/results_t1.json",
                    lambda d: d["numerical_checks"].__setitem__("S_E_over_S_BPST_lam1", "0.95"))
    add_data_tamper("T05_t1_rho_inf_corrupted", "data/results_t1.json",
                    lambda d: d["numerical_checks"].__setitem__("S_E_over_S_BPST_lam_inf", "1.5"))
    add_data_tamper("T06_t1_slope_corrupted", "data/results_t1.json",
                    lambda d: d["numerical_checks"].__setitem__("slope_R_over_L_asymptotic", "0.42"))

    # T2 tampers (6)
    add_data_tamper("T07_t2_diga_c1_flag_false", "data/results_t2.json",
                    lambda d: d["symbolic_checks"].__setitem__("diga_c1_matches_I1_I0", False))
    add_data_tamper("T08_t2_diga_norm_err_huge", "data/results_t2.json",
                    lambda d: d["diga_bessel_checks"][0].__setitem__("norm_err", "1e-3"))
    add_data_tamper("T09_t2_diga_L10_var_corrupted", "data/results_t2.json",
                    lambda d: d["cpp_reference"].__setitem__("diga_L10_f01_var_ratio", "0.85"))
    add_data_tamper("T10_t2_diga_L40_tv_corrupted", "data/results_t2.json",
                    lambda d: d["cpp_reference"].__setitem__("diga_L40_f0025_tv", "0.01"))
    add_data_tamper("T11_t2_pendulum_shift_err", "data/results_t2.json",
                    lambda d: d["pendulum_ed"].__setitem__("Z_Q0_shift_invariance_err_pi", "1e-4"))
    add_data_tamper("T12_t2_pendulum_Efield07_zeroed", "data/results_t2.json",
                    lambda d: d["pendulum_ed"]["free_Q_theta_0.7"].__setitem__("E_field", "0.0"))

    # T3 tampers (5)
    add_data_tamper("T13_t3_gauss_sum_false", "data/results_t3.json",
                    lambda d: d["symbolic_checks"].__setitem__("monopole_Gauss_sum_equals_gQ", False))
    add_data_tamper("T14_t3_L_first_nonzero", "data/results_t3.json",
                    lambda d: d["symbolic_checks"].__setitem__("monopole_L_first_top", "Q*g/2"))
    add_data_tamper("T15_t3_R_first_zero", "data/results_t3.json",
                    lambda d: d["symbolic_checks"].__setitem__("monopole_R_first_top", "0"))
    add_data_tamper("T16_t3_bpst_6_60_corrupted", "data/results_t3.json",
                    lambda d: d["bpst_alpha_dot_B3_x4_1_table"][4].__setitem__("g2_over_8pi2_int_alpha_dot_B3", "0.1"))
    add_data_tamper("T17_t3_bpst_60_6_corrupted", "data/results_t3.json",
                    lambda d: d["bpst_alpha_dot_B3_x4_1_table"][5].__setitem__("g2_over_8pi2_int_alpha_dot_B3", "0.0"))

    # T4 tampers (6)
    add_data_tamper("T18_t4_su2_haar_norm_bad", "data/results_t4.json",
                    lambda d: d["weyl_haar_checks"].__setitem__("SU2_symbolic_norm", "2"))
    add_data_tamper("T19_t4_su3_haar_err_large", "data/results_t4.json",
                    lambda d: d["weyl_haar_checks"].__setitem__("SU3_arb80_err", "1e-5"))
    add_data_tamper("T20_t4_6j_vs_haar_bad", "data/results_t4.json",
                    lambda d: d["su2_two_plaquette_ladder_ed"].__setitem__("err_6j_vs_direct_Haar_3D_quadrature", "1e-3"))
    add_data_tamper("T21_t4_u1_bianchi_bad", "data/results_t4.json",
                    lambda d: d["u1_cube_checks"].__setitem__("exact_discrete_bianchi_div_B", "1e-2"))
    add_data_tamper("T22_t4_su2_bianchi_val_bad", "data/results_t4.json",
                    lambda d: d["su2_lattice_bianchi_oa2"]["scan"][-1].__setitem__("cent_div_B_norm", "0.99"))
    add_data_tamper("T23_t4_su2_bianchi_ratio_bad", "data/results_t4.json",
                    lambda d: d["su2_lattice_bianchi_oa2"].__setitem__("scaling_ratio_last_halving", "2.0"))

    # Audit tampers (3)
    add_data_tamper("T24_audit_count_mismatch", "data/audit_report.json",
                    lambda d: d.__setitem__("n_checked_by_calculation", 99))
    add_data_tamper("T25_audit_flagged_mismatch", "data/audit_report.json",
                    lambda d: d.__setitem__("n_flagged", 0))
    add_data_tamper("T26_audit_manual_mismatch", "data/audit_report.json",
                    lambda d: d.__setitem__("n_manual_reading_only", 0))

    # Optimization refusal tests (3)
    def opt_flag_test(script: str, args: list[str], env_extra: dict | None = None) -> bool:
        rc = run_check(repo, [sys.executable, *args, script], env_extra)
        return rc == 2

    cases.append(("T27_refuse_python_O_verify_consistency",
                  lambda: opt_flag_test("scripts/verify_consistency.py", ["-O"])))
    cases.append(("T28_refuse_PYTHONOPTIMIZE_1_t1",
                  lambda: opt_flag_test("scripts/prove_theorem_1.py", [], {"PYTHONOPTIMIZE": "1"})))
    cases.append(("T29_refuse_python_O_audit",
                  lambda: opt_flag_test("scripts/audit_literature.py", ["-O"])))

    # Manifest SHA-256 tamper tests (3)
    def manifest_tamper_bitflip() -> bool:
        if not os.path.isfile(os.path.join(repo, "manifest.json")):
            return False
        with tempfile.TemporaryDirectory() as tmp:
            make_sandbox(repo, tmp)
            p = os.path.join(tmp, "data/results_t1.json")
            with open(p, "ab") as f:
                f.write(b" ")
            return check_manifest_in_dir(tmp) != 0

    def manifest_tamper_missing() -> bool:
        if not os.path.isfile(os.path.join(repo, "manifest.json")):
            return False
        with tempfile.TemporaryDirectory() as tmp:
            make_sandbox(repo, tmp)
            os.remove(os.path.join(tmp, "data/results_t2.json"))
            return check_manifest_in_dir(tmp) != 0

    def manifest_tamper_bad_hash() -> bool:
        if not os.path.isfile(os.path.join(repo, "manifest.json")):
            return False
        with tempfile.TemporaryDirectory() as tmp:
            make_sandbox(repo, tmp)
            mutate_json(os.path.join(tmp, "manifest.json"),
                        lambda d: d["files"].__setitem__("data/results_t3.json", "0" * 64))
            return check_manifest_in_dir(tmp) != 0

    cases.append(("T30_manifest_bitflip_rejected", manifest_tamper_bitflip))
    cases.append(("T31_manifest_missing_file_rejected", manifest_tamper_missing))
    cases.append(("T32_manifest_bad_hash_rejected", manifest_tamper_bad_hash))

    # iter102 repair regression tampers (3)
    add_data_tamper("T33_t1_rev_counterexample_false", "data/results_t1.json",
                    lambda d: d["symbolic_checks"].__setitem__("reviewer_temporal_counterexample_bulk_eq_K4_eq_ibp", False))
    add_data_tamper("T34_t4_scope_note_removed", "data/results_t4.json",
                    lambda d: d.__setitem__("scope_note", "unscoped claim"))
    add_data_tamper("T35_aud11_tail_flagged", "data/audit_report.json",
                    lambda d: next(x for x in d["checked_by_calculation"] if x["id"] == "AUD-11").__setitem__("flagged", True))

    passed = 0
    failed = []
    for name, fn in cases:
        ok = bool(fn())
        if ok:
            passed += 1
        else:
            failed.append(name)
    if failed:
        sys.stderr.write(f"TAMPER FAIL ({passed}/{len(cases)}): {failed}\n")
        sys.exit(1)
    print(f"TAMPER SUITE PASS: {passed}/{len(cases)} adversarial tests rejected.")


if __name__ == "__main__":
    main()
