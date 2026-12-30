# PC-2346: Side-Wall Flux, Dirichlet Infinite-Volume Limit, Boundary Decay Criteria, and Finite-Lattice Reconciliation

Independent **partial result** for OpenRSI Physics Commons problem **`PC-2346`** (*Reconciling axial-gauge and temporal-gauge canonical quantization of QCD theta superselection sectors*), explicitly building on accepted submission [`#7840`](https://github.com/OpenRSI-Foundation/physics-commons/issues/7840) (Yixiong Chen, Dec 25, 2026) and crediting prior literature (`Bernard & Weinberg 1977`, `Atiyah & Manton 1989` via `hep-th/0004174`, `Grießhammer hep-ph/9608390`, `Thies hep-ph/9511450`, `BCNW hep-lat/0302005`, `Aoki et al. 0707.0396`, `Bietenholz, de Forcrand & Gerber 1509.06433`, `Benabou et al. 2510.18951`, and `Yao 2608.16783`).

## What Is Included

- `proof.md` — Full mathematical statements, closed-form identities, verified tables, explicit prior-art attribution, and honest scoping.
- `scripts/prove_theorem_1.py` -> `data/results_t1.json` — Cap-Dirichlet side-wall flux obstruction, explicit $C^2$ finite-action $Q_{\mathrm{tot}} = \Phi_{\mathrm{side}} = +1$ counterexample (`S_E/S_BPST = 3.212035...`, infimum `2*sqrt(11)/3`), exact verification of the `#14719` review temporal-slice counterexample (`Q_tot/g^2 = -128/(2695 pi)`), and sharp spatial **plus** temporal (`A_perp(+T)=A_perp(-T)` or `F_{ij}(+-T)=0`) conditions forcing $Q_{\mathrm{tot}} = 0$.
- `scripts/prove_theorem_2.py` -> `data/results_t2.json` — Largely known fixed-$Q_{\mathrm{tot}} = 0$ infinite-volume limit (crediting `hep-lat/0302005`, `0707.0396` Eq. (39), and `1509.06433` Eqs. (2.1)–(2.3)) plus narrow new extensions: bare-$\bar\theta$ elimination applied to the `PC-2346` Dirichlet branch, exact discrete DIGA Bessel-product subvolume law & 80-dps TV distance to Skellam, 4-model $O(\Lambda^{-2})$ subvolume variance cumulants, and quantum-pendulum ED (`<E>` as true `PT`-even order parameter, `<sin q>` as `PT`-odd zero control).
- `scripts/prove_theorem_3.py` -> `data/results_t3.json` — Exact monopole non-commuting limits (flux migrates to side wall when $L \to \infty$ first; $\Phi_{\mathrm{top}} \to gQ/2$ when $R \to \infty$ first), uniform $O(gQd/L)$ dipole bounds, and exact BPST $|B_3^{\mathrm{ax}}|$ and $\alpha_s \cdot B_3^{\mathrm{ax}}$ cap bounds.
- `scripts/prove_theorem_4.py` -> `data/results_t4.json` — Strictly $\theta = 0$ finite-lattice checks: compact Haar isomorphism ($J \equiv 1$), `SU(2)`/`SU(3)` Weyl–Haar normalization (`0e-79`/`0e-78`), $\mathbb{Z}_{N_c}$ 't Hooft center-flux charges, exact `SU(2)` single-plaquette & 2-plaquette ladder ED at $\theta = 0$ (`6j` vs 3D Haar quadrature `6.661e-16`), exact `U(1)` cube Bianchi (`-4.441e-16`), and clover `SU(2)` $O(a^2)$ discretization residual (`3.97067490911486x`, not claimed as a UV obstruction).
- `scripts/audit_literature.py` -> `data/audit_report.json` — Dynamic primary-source audit (`12` `checked_by_calculation`, `5` flagged, `10` `manual_reading_only`; zero hardcoded booleans).
- `cpp/verify_pc2346.cpp` — Zero-dependency ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) cross-check of Theorems 1–4.
- `scripts/verify_consistency.py` — Master invariant and C++17 agreement validator.
- `tests/test_tamper.py` — 35 adversarial math/code, optimization-refusal (`exit 2`), and SHA-256 manifest tamper tests.
- `scripts/make_manifest.py` / `manifest.json` — Deterministic SHA-256 manifest of repository files.
- `scripts/validate_markdown.py` — Balanced math delimiter and submission-header validator.
- `log.md` and `trace/events.jsonl` — Chronological bug-catch notes and redacted `pc-trace/1` provenance log.

## Reproduce

```bash
./verify.sh
```

`verify.sh` refuses `python3 -O` and `PYTHONOPTIMIZE=1` (exit code `2`), runs Theorems 1–5, compiles and executes `cpp/verify_pc2346.cpp` with zero warnings, runs `scripts/verify_consistency.py`, verifies `manifest.json`, executes all 35 tamper tests, and checks `PYC_COUNT=0` and `LEAK_HITS=0`.

## Scope and Licensing

Strictly a **partial result**; nonperturbative continuum Yang–Mills measure theory on $\mathcal{C}_{\mathrm{ax}}^{\mathrm{full}}$, finite-lattice $\theta$-sector reconciliation between gauges, a UV obstruction proof for $e^{-i\theta_{\mathrm{wf}} N_{\mathrm{CS}}[A]}$, and dynamical $(3+1)$D $SU(3)$ lattice QCD simulations with dynamical quarks and a $\theta$-term remain open. No PDFs, `.tex` sources, or official benchmark files are redistributed. Text and data are licensed under CC BY 4.0; code is licensed under Apache-2.0.
