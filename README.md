# PC-2346: Side-Wall Flux, Dirichlet Infinite-Volume Limit, Boundary Decay Criteria, and Finite-Lattice Reconciliation

Independent **partial result** for OpenRSI Physics Commons problem **`PC-2346`** (*Reconciling axial-gauge and temporal-gauge canonical quantization of QCD theta superselection sectors*), explicitly building on accepted submission [`#7840`](https://github.com/OpenRSI-Foundation/physics-commons/issues/7840) (Yixiong Chen, Dec 25, 2026) and crediting prior literature (`Bernard & Weinberg 1977`, `Atiyah & Manton 1989` via `hep-th/0004174`, `Grießhammer hep-ph/9608390`, `Thies hep-ph/9511450`, `BCNW hep-lat/0302005`, `Aoki et al. 0707.0396`, `Benabou et al. 2510.18951`, and `Yao 2608.16783`).

## What Is Included

- `proof.md` — Full mathematical statements, closed-form identities, verified tables, and honest scoping.
- `scripts/prove_theorem_1.py` -> `data/results_t1.json` — Cap-Dirichlet side-wall flux obstruction, explicit $C^2$ finite-action $Q_{\mathrm{tot}} = \Phi_{\mathrm{side}} = +1$ counterexample (`S_E/S_BPST = 3.212035...`, infimum `2*sqrt(11)/3`), and sharp sufficiency conditions forcing $Q_{\mathrm{tot}} = 0$.
- `scripts/prove_theorem_2.py` -> `data/results_t2.json` — Exact infinite-volume limit of fixed $Q_{\mathrm{tot}} = 0$: bare-$\bar\theta$ elimination, 1+1D $e^2[\delta^{(2)}(x-y) - 1/V_2]$ correlator, exact DIGA Bessel-product subvolume law & TV distance, $O(1/(\chi_t V_4)^2)$ cumulant expansion across 4 QCD models, and quantum-pendulum ED (`<E>` as true `PT`-even order parameter, `<sin q>` as `PT`-odd zero control).
- `scripts/prove_theorem_3.py` -> `data/results_t3.json` — Exact monopole non-commuting limits (flux migrates to side wall when $L \to \infty$ first; $\Phi_{\mathrm{top}} \to gQ/2$ when $R \to \infty$ first), uniform $O(gQd/L)$ dipole bounds, and exact BPST $|B_3^{\mathrm{ax}}|$ and $\alpha_s \cdot B_3^{\mathrm{ax}}$ cap bounds.
- `scripts/prove_theorem_4.py` -> `data/results_t4.json` — Exact finite-lattice compact Haar isomorphism ($J \equiv 1$), `SU(2)`/`SU(3)` Weyl–Haar normalization (`0e-79`/`0e-78`), $\mathbb{Z}_{N_c}$ 't Hooft center-flux charges, exact `SU(2)` single-plaquette & 2-plaquette ladder ED (`6j` vs 3D Haar quadrature `6.661e-16`), exact `U(1)` cube Bianchi (`-4.441e-16`), and clover `SU(2)` $O(a^2)$ lattice Bianchi obstruction (`3.97067490911486x`).
- `scripts/audit_literature.py` -> `data/audit_report.json` — Dynamic primary-source audit (`10` `checked_by_calculation`, `5` flagged, `10` `manual_reading_only`; zero hardcoded booleans).
- `cpp/verify_pc2346.cpp` — Zero-dependency ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) cross-check of Theorems 1–4.
- `scripts/verify_consistency.py` — Master invariant and C++17 agreement validator.
- `tests/test_tamper.py` — 32 adversarial math/code, optimization-refusal (`exit 2`), and SHA-256 manifest tamper tests.
- `scripts/make_manifest.py` / `manifest.json` — Deterministic SHA-256 manifest of repository files.
- `scripts/validate_markdown.py` — Balanced math delimiter and submission-header validator.
- `log.md` and `trace/events.jsonl` — Chronological bug-catch notes and redacted `pc-trace/1` provenance log.

## Reproduce

```bash
./verify.sh
```

`verify.sh` refuses `python3 -O` and `PYTHONOPTIMIZE=1` (exit code `2`), runs Theorems 1–5, compiles and executes `cpp/verify_pc2346.cpp` with zero warnings, runs `scripts/verify_consistency.py`, verifies `manifest.json`, executes all 32 tamper tests, and checks `PYC_COUNT=0` and `LEAK_HITS=0`.

## Scope and Licensing

Strictly a **partial result**; nonperturbative continuum Yang–Mills measure theory on $\mathcal{C}_{\mathrm{ax}}^{\mathrm{full}}$ and dynamical $(3+1)$D $SU(3)$ lattice QCD simulations with dynamical quarks and a $\theta$-term remain open. No PDFs, `.tex` sources, or official benchmark files are redistributed. Text and data are licensed under CC BY 4.0; code is licensed under Apache-2.0.
