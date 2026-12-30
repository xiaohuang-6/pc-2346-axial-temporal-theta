# Beyond Formal Canonical Equivalence: Side-Wall Flux Obstructions, the Dirichlet Infinite-Volume Limit, Boundary Decay Criteria, and Finite-Lattice Quantum Reconciliation (`PC-2346`)

## Scope and Credit to Prior Work

This work delivers a **partial result** on Physics Commons problem **`PC-2346`** (*Reconciling axial-gauge and temporal-gauge canonical quantization of QCD theta superselection sectors*), building directly on:

- **Accepted Physics Commons submission `#7840`** (Yixiong Chen, Dec 25, 2026; [issue #7840](https://github.com/OpenRSI-Foundation/physics-commons/issues/7840)), which established at the formal canonical level on a regulated cylinder $C_{R,L} = D_R \times [-L, L]$ ($L \to \infty$ before $R \to \infty$, color-singlet sector) that allowing flat pure-gauge tails $A_\perp^{\mathrm{ax}}(x_\perp, +L) = (i/g) W^{-1}\partial_\perp W$ ($W \in \mathrm{Map}_*(S^2, SU(N_c))$) gives $\pi_1(\mathcal{C}_{\mathrm{ax}}^{\mathrm{full}}) = \pi_3(SU(N_c)) = \mathbb{Z}$ and maps formally to temporal gauge via $(\theta_L, \theta_{\mathrm{wf}}, M) \mapsto (\theta_L + \theta_{\mathrm{wf}}, 0, M)$, while imposing $A_\perp^{\mathrm{ax}}(\pm L) = 0$ (assuming no side-wall flux) forces $Q_{\mathrm{tot}} = 0$.
- **Earlier literature** (explicitly credited per the `#7840` review record): Bernard & Weinberg, *Phys. Rev. D* **15**, 3656 (1977) (`10.1103/PhysRevD.15.3656`, Crossref metadata verified; abstract summary only — paywalled full text not accessed); Atiyah & Manton, *Phys. Lett. B* **222**, 438–442 (1989) (`10.1016/0370-2693(89)90340-7`, instanton number as holonomy degree, described in Ioannidou `arXiv:hep-th/0004174v1`); Grießhammer, `arXiv:hep-ph/9608390v1` (Eqs. (4)–(9), Chern–Simons transformation law and winding/$\theta$ in modified axial gauge on $T^3$); Lenz, Naus, Thies (1994) summarized in Thies `arXiv:hep-ph/9511450v1`; Brower, Chandrasekharan, Negele, Wiese (`arXiv:hep-lat/0302005v1`, BCNW 2003); Aoki, Fukaya, Hashimoto, Onogi (`arXiv:0707.0396v2`); Benabou, Hook, Manzari, Murayama, Safdi (`arXiv:2510.18951v1`, App. A.1 fn. 16 posing the puzzle); Ai, Garbrecht, Tamarit (`arXiv:2403.00747v1`, `arXiv:2511.04216v1`); Aghaie & Sato (`arXiv:2601.18248v2`); Yao (`arXiv:2608.16783v1`, Aug 2026 Dirichlet axial-gauge lattice Hamiltonian for quantum simulation); and Ai (`arXiv:2609.00620v1`, Sep 2026 review).

We do **not** claim a constructive nonperturbative continuum Yang–Mills functional measure on $\mathcal{C}_{\mathrm{ax}}^{\mathrm{full}}$, nor a dynamical $(3+1)$D $SU(3)$ lattice simulation with dynamical quarks and a $\theta$-term. Instead, we resolve five specific open gaps explicitly left open by `#7840` and its review record.

---

## Theorem 1 — Side-Wall Flux Obstruction and Cap-Dirichlet Classification (`scripts/prove_theorem_1.py`, `data/results_t1.json`)

**Statement.** On the Euclidean 4-cylinder $C_{R,L} \times [-T, T]$ with $C_{R,L} = D_R \times [-L, L]$, axial gauge $A_3 \equiv 0$, and topological charge density $q_E = \frac{g^2}{32\pi^2} F_{\mu\nu}^a \tilde F_{\mu\nu}^a = \partial_\mu K_E^\mu$ with $K_E^\mu = \frac{g^2}{8\pi^2}\epsilon_{\mu\nu\rho\sigma}\mathrm{tr}(A_\nu\partial_\rho A_\sigma - \frac{2ig}{3} A_\nu A_\rho A_\sigma)$ ($\mathrm{tr}(T^a T^b) = \frac{1}{2}\delta^{ab}$):

1. **Cap-Dirichlet kills cap flux identically for arbitrary $A_4$.** For $\mu = 3$, every nonzero term in $\epsilon_{3\nu\rho\sigma}$ contains at least two indices in $\{1, 2\}$, so imposing $A_1 = A_2 = 0$ on $x_3 = \pm L$ forces $K_E^3|_{x_3 = \pm L} \equiv 0$ (both Abelian and non-Abelian cubic parts, zero surviving terms out of all index triples) even for arbitrary nonzero $A_4$.
2. **Cap-only Dirichlet with free side wall does NOT force $Q_{\mathrm{tot}} = 0$.** We construct an explicit $C^2$ (hence continuous $F_{\mu\nu}$ and $q_E$), vacuum-to-vacuum periodic, localized $U(1) \subset SU(2)$ (equivalently $SU(3)$ via $T^3 = \frac{1}{2}\mathrm{diag}(1, -1, 0)$) gauge field:
   $$A_1 = -\frac{x_2}{R^2} a_0 \hat\alpha(s)\hat\phi(\tau), \quad A_2 = +\frac{x_1}{R^2} a_0 \hat\alpha(s)\hat\phi(\tau), \quad A_3 \equiv 0, \quad A_4 = \frac{b_0}{T_0}\hat\beta(s)\hat\phi(\tau),$$
   with $s = x_3/L_0 \in [-1, 1]$, $\tau = x_4/T_0 \in [-1, 1]$, $\hat\alpha(s) = \cos^3(\frac{\pi s}{2})$, $\hat\beta(s) = \sin(\pi s)\cos^3(\frac{\pi s}{2})$, $\hat\phi(\tau) = \cos^3(\frac{\pi \tau}{2})$ (extended by $0$ outside $|x_3|\le L_0 \le L$ and $|x_4|\le T_0 \le T$). All 0th, 1st, and 2nd derivatives vanish at $s = \pm 1$ and $\tau = \pm 1$, giving $\Phi_{+3} = \Phi_{-3} = \Phi_{+4} = \Phi_{-4} = 0$ identically.
   - SymPy verifies $q_E - \partial_\mu K_E^\mu = 0$ identically and yields exact integrals:
     $$I_s = \int_{-1}^1 \hat\alpha\hat\beta'\,ds = \frac{15\pi}{64}, \quad I_\tau = J_{\hat\alpha^2} = \frac{5}{8}, \quad J_{(\hat\alpha')^2} = J_{(\hat\phi')^2} = \frac{9\pi^2}{32}, \quad J_{(\hat\beta')^2} = \frac{55\pi^2}{128}.$$
   - The exact charge coefficient is $Q_{\mathrm{tot}}/(g^2 a_0 b_0) = \frac{I_s I_\tau}{4\pi} = \frac{75}{2048}$ (matching direct side-wall flux $\Phi_{\mathrm{side}}/(g^2 a_0 b_0)$ identically). Optimizing $(a_0, b_0)$ at $Q_{\mathrm{tot}} = +1$ gives, for $g = 1.3$ and $L_0 = T_0 = R = 1.7$, $a_0^{\mathrm{opt}} = 3.8061113319200747892$, $b_0^{\mathrm{opt}} = 4.2452228844474054881$, with 80-dps `python-flint` ball integration verifying:
     $$Q_{\mathrm{bulk}} = \Phi_{\mathrm{side}} = 1.000000000000000000000, \qquad |Q_{\mathrm{bulk}} - \Phi_{\mathrm{side}}| = 0\times 10^{-78}.$$
   - The ratio of Euclidean action to the BPST Bogomolny bound $S_{\mathrm{BPST}} = 8\pi^2/g^2$ is scale-invariant (independent of $R$ and of $L \ge L_0$, $T \ge T_0$):
     $$\left.\frac{S_E}{S_{\mathrm{BPST}}}\right|_{\lambda_3=\lambda_4=1} = 3.2120353842210449923, \qquad \inf_{\lambda_3,\lambda_4}\frac{S_E}{S_{\mathrm{BPST}}} = \frac{2\sqrt{11}}{3} = 2.2110831935702665661.$$
   - Holding $L_0 = L$ fixed while sending $R \to \infty$ ($T_0 = R$) drives an asymptotically linear action penalty with exact slope $\frac{\sqrt{110}\,\pi}{20} = 1.6474650862156604805$:
     - $R/L = 1 \implies 3.212035$; $R/L = 5 \implies 8.686574$; $R/L = 10 \implies 16.703806$; $R/L = 50 \implies 82.419391$; $R/L = 100 \implies 164.769582$ ($S_E/(S_{\mathrm{BPST}}\,R/L) = 1.647696$).
3. **Sharp sufficiency conditions forcing $Q_{\mathrm{tot}} = 0$.** Either (a) full-boundary Dirichlet $A_\perp|_{\partial C_{R,L}} = 0$ (caps and side wall, as in `arXiv:2608.16783v1`), or (b) cap-only Dirichlet $A_\perp(\pm L) = 0$ together with vanishing side-wall longitudinal field strengths $F_{3\perp} = F_{34} = 0$ on $\partial D_R$ (forcing $A_\perp = 0$ and $\partial_3 A_4 = 0$ on the side wall), yields $K_E^r|_{\partial D_R} \equiv 0$, hence $\Phi_{\mathrm{side}} = 0$ and $Q_{\mathrm{tot}} = 0$ unconditionally.

---

## Theorem 2 — Infinite-Volume Limit of the Dirichlet ($Q_{\mathrm{tot}} = 0$) Sector (`scripts/prove_theorem_2.py`, `data/results_t2.json`)

**Statement.** Assume exact global $Q_{\mathrm{tot}} = 0$ on a 4-volume $V_4 = v + (V_4 - v)$ split into a finite local subvolume $\Omega$ ($|\Omega| = v$) and complement $\Omega^c$, with local additivity up to $\partial\Omega$ surface terms.

1. **Exact bare-$\bar\theta$ elimination in fixed $Q_{\mathrm{tot}} = 0$.** For every local gauge-invariant observable $\mathcal{O}_\Omega$ and every $\bar\theta \in [-\pi, \pi]$ (including $\bar\theta = \pi$), shifting the Fourier variable $\phi = \bar\theta - \alpha$ on $S^1$ yields:
   $$\langle \mathcal{O}_\Omega \rangle_{Q_{\mathrm{tot}}=0, V_4}(\bar\theta) = \frac{\int_{-\pi}^{\pi}\frac{d\phi}{2\pi}\, Z_{V_4}(\phi)\,\langle \mathcal{O}_\Omega\rangle_{V_4}(\phi)}{\int_{-\pi}^{\pi}\frac{d\phi}{2\pi}\, Z_{V_4}(\phi)} = \langle \mathcal{O}_\Omega \rangle_{Q_{\mathrm{tot}}=0, V_4}(0).$$
   Thus the global partition function and every subvolume expectation value are strictly independent of $\bar\theta$ and, whenever $\varepsilon(\phi)$ attains its unique minimum at $\phi = 0$ (Vafa–Witten), converge as $V_4 \to \infty$ to the $\bar\theta_{\mathrm{eff}} = 0$ vacuum rather than $\bar\theta$.
2. **Exact 1+1D $U(1)$ / quantum-rotor correlator.** With $\varepsilon(\theta) = \frac{e^2\theta^2}{8\pi^2}$ for $\theta \in (-\pi, \pi)$ and $\chi_t = e^2/(4\pi^2)$:
   $$\langle E(x)\rangle_{Q=0, V_2} \equiv 0, \qquad \langle E(x)E(y)\rangle_{Q=0, V_2} = e^2\!\left[\delta^{(2)}(x-y) - \frac{1}{V_2}\right], \qquad \langle Q_\Omega^2\rangle_{Q=0} = \chi_t v\!\left(1 - \frac{v}{V_2}\right).$$
   The local contact term preserves the canonical susceptibility $\chi_t = e^2/(4\pi^2)$ (reconciling `arXiv:2511.04216v1` and `arXiv:2601.18248v2`), while the $-1/V_2$ tail restores cluster decomposition to $\bar\theta_{\mathrm{eff}} = 0$ as $V_2 \to \infty$.
3. **Exact DIGA subvolume distribution and total-variation convergence.** In the dilute instanton gas with $\Lambda = \chi_t V_4$ and $f = v/V_4$:
   $$P(Q_\Omega = k \mid Q_{\mathrm{tot}} = 0) = \frac{I_k(f\Lambda)\,I_k((1-f)\Lambda)}{I_0(\Lambda)}, \qquad \frac{\langle Q_\Omega^2 \mid Q_{\mathrm{tot}} = 0\rangle}{\chi_t v} = (1 - f)\frac{I_1(\Lambda)}{I_0(\Lambda)}.$$
   Verified to 80 dps in `python-flint` (normalization error $\le 2\times 10^{-78}$):
   - $\Lambda = 2, f = 0.25$: var ratio `0.523330993473005987`, `TV = 0.12320214832299` ($\Lambda\cdot\mathrm{TV} = 0.246404$).
   - $\Lambda = 5, f = 0.20$: var ratio `0.714706509635268177`, `TV = 0.059535732607515` ($\Lambda\cdot\mathrm{TV} = 0.297679$).
   - $\Lambda = 10, f = 0.10$: var ratio `0.853739843359361363`, `TV = 0.025964199396127` ($\Lambda\cdot\mathrm{TV} = 0.259642$).
   - $\Lambda = 20, f = 0.05$: var ratio `0.925936982495316770`, `TV = 0.012265679730341` ($\Lambda\cdot\mathrm{TV} = 0.245314$).
   - $\Lambda = 40, f = 0.025$: var ratio `0.962734345302941892`, `TV = 0.0059722771423356` ($\Lambda\cdot\mathrm{TV} = 0.238891$).
   The distribution converges to the $\bar\theta_{\mathrm{eff}} = 0$ Skellam law $e^{-\chi_t v} I_k(\chi_t v)$ at rate $O(1/\Lambda)$.
4. **General $O(1/(\chi_t V_4)^2)$ cumulant expansion (extending BCNW `hep-lat/0302005v1` and Aoki et al. `0707.0396v2`).** Writing $\varepsilon(\phi) = \frac{1}{2}\chi_t\phi^2 + \frac{b_4}{24}\chi_t\phi^4 + \frac{b_6}{720}\chi_t\phi^6$ and $G(\phi) = G_0 + \frac{1}{2}G_2\phi^2 + \frac{1}{24}G_4\phi^4$, SymPy proves:
   $$\frac{\langle Q_\Omega^2\rangle_{Q=0}}{\chi_t v} = (1 - f)\!\left[1 + \frac{b_4}{2\Lambda} + \frac{b_6/8 - b_4^2/4}{\Lambda^2} + O(\Lambda^{-3})\right], \qquad \langle G\rangle_{Q=0} = G_0 + \frac{G_2}{2\Lambda} + \frac{G_4/8 - b_4 G_2/4}{\Lambda^2} + O(\Lambda^{-3}),$$
   matching the exact DIGA expansion ($b_4 = -1, b_6 = 1$) of $I_1(\Lambda)/I_0(\Lambda)$ identically. For four benchmark models:

   | Model | $b_4 = c_4/\chi_t$ | $b_6 = c_6/\chi_t$ | $b_2 = c_4/(12\chi_t)$ | Local $O(\Lambda^{-1})$ | Local $O(\Lambda^{-2})$ |
   |---|---:|---:|---:|---:|---:|
   | DIGA / pure YM | `-1` | `1` | `-0.0833333333333333333` | `-0.5` | `-0.125` |
   | $N_f=2$ ChPT ($m_u/m_d = 0.47$, illustrative) | `-0.347494099680688602` | `-0.133709751838981278` | `-0.0289578416400573835` | `-0.173747049840344301` | `-0.0469017563080957464` |
   | $N_f=2$ ChPT (degenerate $m_u = m_d$) | `-0.25` | `0.0625` | `-0.0208333333333333333` | `-0.125` | `-0.0078125` |
   | Large-$N_c$ quadratic | `0` | `0` | `0` | `0` | `0` |

5. **Exact quantum-pendulum ED verification ($I = 1.0, V_0 = 0.15, N_{\max} = 20, M_\phi = 512$).** Here the canonical electric field $E = n - \theta/(2\pi)$ is $P$-odd, $T$-odd ($PT$-even) — the true analog of $F\tilde F$ and $d_n$ — whereas $\sin q$ is $PT$-odd ($P$-odd, $T$-even) and vanishes identically for all $\theta$ by $PT$ invariance of $H(\theta)$ (kept as a zero control).
   - Free-$Q$ (Case A): at $\theta = 0$, $E_0 = 0.12831937872501$, gap `0.51793645958041`, $\langle E\rangle = -9.714\times 10^{-17}$; at $\theta = 0.7$, $E_0 = 0.13351818698819$, gap `0.42044872408927`, $\langle E\rangle = -0.09256114331889$; at $\theta = \pi$, $E_0 = 0.19478388786353$, avoided-crossing gap `0.14916208956811` (`0.288x` of $\theta=0$).
   - Fixed $Q_{\mathrm{tot}} = 0$ (Case C): shift invariance holds to `1.610e-15` ($\bar\theta = 0.7$) and `0.000e+00` ($\bar\theta = \pi$); across $T = 10 \to 400$, $\langle E\rangle_{Q=0} = O(10^{-16})$ identically, $f_{\mathrm{eff}} - E_0(0)$ drops from `1.988e-2` to `4.973e-3`, and $\langle\cos q\rangle_{Q=0} - \langle\cos q\rangle_0$ drops from `3.922e-2` to `2.753e-3` (matching the asymptotic prediction `2.656e-3` at $T=400$).

---

## Theorem 3 — Sharp Boundary $E_3, B_3$ Decay Criterion and Color-Charged Sectors (`scripts/prove_theorem_3.py`, `data/results_t3.json`)

**Statement.** On $C_{R,L} = D_R \times [-L, L]$:

1. **Global color-charged monopole ($Q^a \neq 0$) — non-commuting limits and side-wall flux migration.** For $E_i^a = \frac{g Q^a}{4\pi} x_i / |\mathbf{x}|^3$:
   $$\Phi_{\mathrm{top}} = \Phi_{\mathrm{bottom}} = \frac{g Q^a}{2}\!\left(1 - \frac{L}{\sqrt{R^2 + L^2}}\right), \qquad \Phi_{\mathrm{side}} = \frac{g Q^a L}{\sqrt{R^2 + L^2}}, \qquad 2\Phi_{\mathrm{top}} + \Phi_{\mathrm{side}} = g Q^a$$
   (80-dps Gauss-sum error `0e-80` across all aspect ratios). Taking $L \to \infty$ first gives $\Phi_{\mathrm{top}} \sim \frac{g Q^a R^2}{4 L^2} \to 0$ **only because the full flux $g Q^a$ migrates to the lateral side wall** ($\Phi_{\mathrm{side}} \to g Q^a$). Taking $R \to \infty$ first gives $\Phi_{\mathrm{top}} \to \frac{1}{2} g Q^a \neq 0$, invalidating the naive cap-vanishing assumption in the isometry unless $Q^a_{\mathrm{tot}} = 0$ (and $\alpha_s^a(+L) \to \alpha_\infty^a$ generates $\frac{1}{2}\alpha_\infty^a Q^a_{\mathrm{tot}}$).
2. **Color-singlet dipoles decay uniformly in $R$.**
   - Longitudinal dipole ($\mathbf{d} = d\hat z$): $\Phi_{\mathrm{top}} = \frac{g Q d R^2}{2(R^2 + L^2)^{3/2}}$, maximized at $R^* = \sqrt{2} L$, giving uniform bounds $|\Phi_{\mathrm{top}}| \le \frac{\sqrt{3}}{9}\frac{g Q d}{L} \approx 0.1924500897298752548364\frac{gQd}{L}$ and $\int_{D_R} |E_3|\,d^2x_\perp \le \frac{2\sqrt{3}}{9}\frac{gQd}{L} \approx 0.3849001794597505096728\frac{gQd}{L}$ for all $R \in (0, \infty]$.
   - Transverse dipole ($\mathbf{d} = d\hat x$): $\int_{D_R} |E_3|\,d^2x_\perp \le \frac{1}{\pi}\frac{gQd}{L} \approx 0.3183098861837906715378\frac{gQd}{L}$ for all $R \in (0, \infty]$.
3. **Exact BPST axial-gauge chromomagnetic cap bound.** For the regular-gauge $SU(2)$ BPST instanton ($g = 1.3, \rho = 1.0$) transformed to $A_3 = 0$:
   $$\int_{D_R} |B_3^{\mathrm{ax}}(x_\perp, +L, x_4)|\,d^2x_\perp = \frac{4\pi\rho^2 R^2}{g(L^2 + x_4^2 + \rho^2)(R^2 + L^2 + x_4^2 + \rho^2)},$$
   scaling as $O(R^2/L^4)$ when $L \to \infty$ first and $O(\rho^2/L^2)$ uniformly for all $R \in (0, \infty]$. With $|\alpha_s| \le 2\pi$, $\left|\frac{g^2}{8\pi^2}\int_{D_R}\alpha_s^a B_3^{\mathrm{ax},a}\,d^2x_\perp\right| \le \frac{g\rho^2 R^2}{(L^2+x_4^2+\rho^2)(R^2+L^2+x_4^2+\rho^2)}$. At $x_4 = 0$ the dot product vanishes identically; at $x_4 = 1.0$, exact 80-dps integration yields `9.06632427026984567e-7` at $(R, L) = (6, 60)$ (bound `3.57140785813513292e-6`) and `0.00410529568667598517` at $(R, L) = (60, 6)$ (bound `0.0338531871184282862`).

---

## Theorem 4 — Exact Finite-Lattice Quantum Reconciliation (`scripts/prove_theorem_4.py`, `data/results_t4.json`)

**Statement.** On a finite open cubic lattice $L_1 \times L_2 \times L_3$ ($V = L_1 L_2 L_3$) with compact gauge group $G = SU(N_c)$, no formal continuum measure assumption is needed:

1. **Exact axial maximal-tree Haar isomorphism ($J \equiv 1$).** Fixing all $L_1 L_2 (L_3 - 1)$ longitudinal $x_3$-links together with a 2D spanning tree of $L_1 L_2 - 1$ links on $z = 0$ fixes a spanning tree of $V - 1$ links. By bi-invariance of the compact Haar measure on $G$, the gauge-fixing Jacobian is identically $1$, yielding an exact unitary isomorphism onto $L^2(G^{N_{\mathrm{ind}}}, d\mu_{\mathrm{Haar}})$ with $N_{\mathrm{ind}} = 2V - L_1 L_2 - L_2 L_3 - L_1 L_3 + 1$ unconstrained links (vs $2V + 1$ on periodic $T^3$). For $SU(3)$ at $L = 8$ ($V = 512$), exact $8 N_{\mathrm{ind}} = 6664$ vs the bulk headline $16V = 8192$ in `arXiv:2608.16783v1` (a boundary reduction of `1528`, `18.65%`).
2. **$T^3$ Polyakov-loop Weyl–Haar normalization and $\mathbb{Z}_{N_c}$ 't Hooft fluxes.** Exact SymPy and 80-dps Arb integration verify normalized Weyl–Haar measures to `0e-79` ($SU(2)$) and `0e-78` ($SU(3)$, partial integral $4\pi(2\cos 3\phi_2 + 3)$). Pure Yang–Mills on $T^4$ admits fractional center-flux charges $Q \equiv -\mathrm{Pf}(m)/N_c \pmod 1$ ($\{0, 1/2\}$ for $SU(2)$, period $4\pi$; $\{0, 1/3, 2/3\}$ for $SU(3)$, period $6\pi$), whereas fundamental quarks force $m_{\mu\nu} = 0$, restoring $Q \in \mathbb{Z}$ and $2\pi$ periodicity.
3. **Exact non-Abelian $SU(2)$ quantum Kogut–Susskind Hamiltonian ED ($g = 1.1$).**
   - Single plaquette ($2 \times 2 \times 1$): character/axial basis converges to 14 digits by $j_{\max} = 4$ ($E_0 = 1.31467248941361$, $E_1 = 3.57985955656146$, $E_2 = 6.55773882481866$, $\langle\mathrm{tr}\,U_p\rangle = 0.74536284271515$), agreeing with 200-point Haar-weighted finite differences to `4.250e-5`.
   - Two-plaquette open ladder ($3 \times 2 \times 1$, 7 links, 6 vertices, 2 independent links in axial maximal-tree gauge, non-trivial shared-link Gauss law $E_m = -(E_1 + E_2)$): Wigner $6j$ recoupling matches direct 3D `SU(2) × SU(2) / SU(2)` Haar Gauss–Legendre quadrature to **`6.661e-16`**, and converges exponentially to `E_0 = 2.6274125059096`, `E_1 = 4.8243541177576`, `E_2 = 4.8941756450146` at $j_{\max} = 3.0$ ($\dim = 140$).
4. **Discrete Bianchi identity: Abelian exactness vs non-Abelian $O(a^2)$ UV obstruction.** On a $2\times 2\times 2$ compact $U(1)$ cube, discrete $\nabla \cdot B = -4.441\times 10^{-16}$ and axial maximal-tree gauge invariance holds to `1.776e-15`. On a smooth 4D $SU(2)$ BPST spatial slice ($g = 1.3, \rho = 1.0, x_0 = (0.3, -0.2, 0.5, 0.4)$) with covariant link $U_\mu = \exp(-iga A_\mu)$ and centered 4-plaquette clover field strength, the centered covariant lattice Bianchi residual scales as $O(a^2)$: `a = 0.5 -> 0.165042`, `0.25 -> 0.052335`, `0.125 -> 0.013554`, `0.0625 -> 0.003414` (halving ratio **`3.97067490911486`**), quantifying the exact lattice UV obstruction to defining the formal continuum operator $e^{-i\theta_{\mathrm{wf}} N_{\mathrm{CS}}[A]}$ directly on the lattice without a continuum/admissibility limit.

---

## Theorem 5 — Dynamic Primary-Source Literature Audit (`scripts/audit_literature.py`, `data/audit_report.json`)

Strictly separated into `10` `checked_by_calculation` entries (**`5` dynamically flagged**, zero hardcoded booleans) and `10` `manual_reading_only` entries:
- **`AUD-01` (FLAGGED):** `arXiv:2510.18951v1` App. A.2 Eqs. (A33) & (A37) (p. 19 PNG inspected): real $\tau = -e^2 L T / (2\pi)$ gives $|q'| = 1$ exactly; $|q'| \ll 1$ requires the implicit $T \to T(1 - i\epsilon)$ upper-half-plane regulator (giving `5.301e-5` at $\epsilon = 0.05$).
- **`AUD-02`:** `arXiv:2510.18951v1` Eqs. (A28)–(A33) Jacobi-theta exponent identity vanishes symbolically (`0`).
- **`AUD-03` (FLAGGED):** `arXiv:2608.16783v1` (Yao, Aug 2026): full-box Dirichlet BCs realize Case C ($Q_{\mathrm{tot}} = 0, \bar\theta_{\mathrm{eff}} = 0$) and omit $\theta$ and boundary pure-gauge tails; finite-size boundary reduction is `18.65%` at $L = 8$ (`6664` vs `8192`); p. 23 PNG shows unresolved `[? ]` citation.
- **`AUD-04` (FLAGGED):** `arXiv:hep-lat/0302005v1` Eq. (5.10) (p. 12 PNG inspected — confirmed $N_f^2$ is printed; text extractor dropped superscript!): `1/(16 * 4.75) = 0.013158` vs printed `0.013` (`1.2%` rounding); `6.81 * 0.70 = 4.767` vs printed `4.75`.
- **`AUD-05` (FLAGGED):** `arXiv:hep-lat/0302005v1` Eq. (6.6) (p. 13 PNG inspected): `1/(4 * 4.75) = 0.052632` vs printed `0.06` (`12.3%` rounding gap).
- **`AUD-06`:** `arXiv:0707.0396v2` Eq. (16) (p. 6 PNG inspected): $-1/8$ kurtosis coefficient matches identically.
- **`AUD-07`:** `arXiv:hep-ph/9608390v1` Eqs. (5)–(6) (p. 3 PNG inspected): matches standard $(g^2/8\pi^2)\epsilon\mathrm{tr}(A\partial A - \frac{2ig}{3}A^3)$ normalization.
- **`AUD-08`:** `#7840` Table 3B ($L=32, g=1.3, \rho=1.0$): matrix Frobenius norm $\|A_2^{\mathrm{reg}}\|_F = 0.03394581323$ matches printed `0.033946` (`5.50e-6` relative; vector norm is `0.04800662946`).
- **`AUD-09`:** `arXiv:2511.04216v1` / `arXiv:2601.18248v2` rotor susceptibility $\chi_t = 1/(4\pi^2 I)$ verified symbolically.
- **`AUD-10` (FLAGGED):** `arXiv:2609.00620v1` (Sep 2026 review): cites `2510.18951` and `2511.04216` with `0` `axial gauge` hits, confirming the fn. 16 reconciliation remains unreviewed there.

---

## Independent ISO C++17 Cross-Check (`cpp/verify_pc2346.cpp`)

Compiled cleanly with zero warnings under `g++ -std=c++17 -O2 -Wall -Wextra -Werror`. In the final verification run (`verify.sh`), `scripts/verify_consistency.py` asserts tight cross-language agreement across all four theorems (observed floors: `T1 ~ 1e-16`, `T2 ~ 1e-16`, `T3 = 2.2e-18`, `T4 = 1.23e-11` from the $1/a^3 = 4096$ finite-difference cancellation in the centered clover Bianchi ratio at $a = 0.0625$).
