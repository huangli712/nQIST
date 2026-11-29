# Specification notes for the nQIST equilibrium DLR-XCA port (reference: TRIQS/xca)

Status: living document. Every statement below was either read from the cited source or verified numerically
(the check is named). Items marked TODO are not yet established.

## 0. References and environment

| Item | Value |
|---|---|
| Reference implementation | TRIQS/xca v0.1.0, commit `35b0c59` (2026-10-01), `https://github.com/TRIQS/xca` |
| Papers | A = Huang, Golez, Strand, Kaye, arXiv:2503.19727 (SciPost Phys. 19, 121); B = Kaye, Strand, Golez, PRX 14, 031034 (2024), arXiv:2307.08566 |
| Build | TRIQS 4.0.2 + cppdlr 1.3.0 from conda-forge, adapol 0.2.x, pyed and GTest built as subprojects; 48/48 upstream tests pass |
| cppdlr source | `flatironinstitute/cppdlr`, branch `1.3.x` |
| Reference data | `data/triqs_xca/<case>/` in this repository (a subset of what `gen_refs.py` writes, see its README); `gen_refs.py` writes to `<repo>/target/triqs_xca_refs/<case>/`, one `case.json` per case |
| User decisions (2026-11-28) | reimplement by algorithm (no verbatim GPLv3 code); no new numeric dependencies; standalone equilibrium module mirroring `BlockSparseSolver`; BLOCK-SPARSE evaluator from the start; old equidistant `src/xca` untouched |

## 1. DLR imaginary-time primitives (cppdlr `imtime_ops`)

All verified numerically on 2026-11-28 (`gen_refs.py dlr`, see `data/dlr/*/case.json`).

* Scaled variables: reduced time `x` in `[-1/2, 1/2]`, scaled frequency `w` (physical frequency `w/beta`).
  cppdlr `get_itnodes()` returns reduced times; physical `tau = (x mod 1) * beta` (negative `x` is mapped to `x + 1`).
  In that mapping the node order is `tau` ascending.
* Basis: `f(tau) = sum_k g_k phi_k(tau/beta)`, `phi_k(x) = -exp(-w_k x)/(1 + exp(-w_k))`, i.e. in physical units
  `K(tau, om) = -exp(-om tau)/(1 + exp(-beta om))` with `om = w/beta` (the Lehmann kernel).
* `cf2it[i, k] = phi_k(tau_i)`. `cond(cf2it)` = 3.8e10 (beta=2, Lambda=40), 9.8e10 (16, 320): compare function values, never coefficients.
* values -> coefficients: solve `cf2it g = f` (LU with partial pivoting; cppdlr stores `it2cf_lu`, `it2cf_piv`).
* Evaluation at arbitrary `tau`: `f(tau) = sum_k g_k phi_k(tau/beta)`.
* Reflection: `f(beta - tau)`, no fermionic sign.
* Inner product (acts on COEFFICIENT vectors):
  `int_0^beta f g dtau = beta * Re(sum_kl conj(g_k) ipmat[k, l] f_l)`,
  `ipmat[k, l] = Ks(0,w_k) Ks(0,w_l)` if `w_k + w_l = 0`, `= -Ks(0,w_k) Ks(0,w_l) expm1(-s)/s` if `0 < |s| < 1`,
  `= (Ks(0,w_k) Ks(0,w_l) - Ks(1,w_k) Ks(1,w_l))/s` otherwise, with `s = w_k + w_l`, `Ks(x,w) = -exp(-w x)/(1+exp(-w))` (scaled kernel).
* Time-ordered convolution `(f * g)(tau) = int_0^tau f(tau - t') g(t') dt'` (input: coefficients; output: VALUES on the nodes):
  derived from the closed form for kernel functions (verified to 5e-16 against `ImTimeOps.convolve`):
  `(K_a * K_b)(tau) = [K(tau,b) K(0,a) - K(tau,a) K(0,b)] / (a - b)` for `a != b`, and `(K_a * K_a)(tau) = tau K(tau,a) K(0,a)`.
  With `f = sum_m f_m K_{om_m}`, `g = sum_l g_l K_{om_l}` (matrix-valued coefficients, physical frequencies `om`):
  `(f * g)(tau_i) = sum_l T[i,l] f_l g_l + sum_{m,l} K(tau_i, om_m) H[m,l] (f_m g_l + f_l g_m)`,
  `T[i,l] = tau_i K(tau_i,om_l) K(0,om_l)`, `H[m,l] = K(0,om_l)/(om_l - om_m)` (0 for `m = l`).
  Cost `O(r^2 n^3)` for `n x n` matrix-valued functions.
* Convolution matrix (values to values): `C_f` such that `(f * g)(tau_i) = sum_l C_f[i,l] g(tau_l)`:
  the expression above with `g_l` replaced by the coefficients of `g`, i.e. `C_f = D_f * it2cf` where
  `D_f[i,l] = T[i,l] f_l + sum_m K(tau_i,om_m) [ f_m H[m,l] + delta_ml sum_n H[m,n] f_n ]` (cppdlr `convmat`).
* TODO (to verify when implementing): the exact node-construction reproduction (composite Chebyshev fine grids + pivoted
  reorthogonalized Gram-Schmidt, cppdlr `build_dlr_rf` / `imtime_ops` constructor); source `c++/cppdlr/dlr_build.cpp`,
  `dlr_imtime.cpp`, `utils.hpp` (`pivrgs`). Expected: identical nodes for identical `(Lambda, eps)`.

## 2. Hybridization representation

* Input: `Delta(tau)` on the DLR nodes, flavour matrix (rows/cols = fundamental operators).
  Convention `G^-1 = i nu + mu - H_loc - Delta`, `Delta(i nu) = V^+ (i nu - H_b)^-1 V`, `Delta(tau) = sum_k V_k^2 K(tau, eps_k)`
  (Lehmann form WITH the Fermi factor `1/(1+exp(-beta eps))`).
* Pole representation used by the evaluator: `Delta(tau) = sum_{p=1}^{P} c_p K(tau, om_p)`, poles in physical units,
  `c_p` complex `n x n` matrices (`set_hybridization_poles_and_coefficients`).
  For a discrete bath: poles = bath eigenvalues, `c_p = V_p^+ V_p`.
  For a continuous bath: adapol compression with tolerance `hyb_tol = 0.1 * ppsc_tol` (warning only if unmet; fallback = full DLR basis).
* Order 1 (NCA) uses the node values directly, orders >= 2 use the pole representation.
* Cross-check used in the generator: node values vs `make_gf_dlr_imtime` of the Matsubara `Delta(i nu)` (agree to ~1e-10 at eps = 1e-10).

### 2.1 Compression of the bath to fewer poles (adapol, as TRIQS/xca's `fit_hybridization` calls it)

Read on 2026-11-28 from `deps/adapol/src/adapol/{triqs,sop_compr,_pipeline,aaa,bra,sop,imtime}.py`
(snapshot e601b82); the numbers are checked against `data/triqs_xca/compress` (generated by `gen_refs.py compress`).

* Call: `TriqsDLRCompression(Delta_tau, tol)` with its defaults `nonlinear_optimize = nonlinear_post_optimize = False`
  and `max_upwind_steps = 4` (the two-band DMFT reference was generated with 12, see `gen_dmft`).
  A `ValueError` of the compression makes TRIQS/xca fall back to the full DLR basis; an error above `tol` is a warning only.
* Input: the DLR coefficients `g_k` of `Delta(tau)`, read as a sum of simple poles `s(z) = sum_k R_k / (z - p_k)`
  with `p_k = w_k / beta` (the DLR frequencies) and `R_k = g_k` (`n x n`). Sample points `Z_j` (the DLR
  imaginary-frequency nodes, see below), values `F_j = s(Z_j)`.
* Error measure: the imaginary-time `L^2` norm `N = sqrt(sum_i w_i sum_ab |f_ab(tau_i)|^2)` on a dyadic composite
  Gauss-Legendre quadrature of `[0, beta]`: 12 nodes per panel, panels `[2^-k, 2^-(k-1)]` for `k = n_levels .. 1`
  mirrored about `1/2`, `n_levels = max(ceil(log2(Lambda)) - 2, 1)` with `Lambda = 2 max|p| beta`; `tau_i = t_i beta`.
* Kernel `K(t, w) = -e^(-t w) / (1 + e^(-w))` for `w > 0` and `-e^((1-t) w) / (1 + e^w)` for `w <= 0`
  (`t = tau / beta`, `w = p beta`): the Lehmann kernel with the Fermi factor.
* Pipeline for a fixed number `s` of AAA steps: (1) poles by the conjugate-pair constrained AAA; (2) residues by the
  linear least-squares fit `min_R sum_i w_i |f(tau_i) - sum_q R_q K(tau_i, q)|^2`, i.e. `lstsq(sqrt(w_i) K_iq, sqrt(w_i) f_i)`
  (SVD solution, `rcond = eps * max(M, N)`); (3) `err = N(f - f_approx)`.
* AAA, one step: take the fitting point with the largest `max_ab |R_ab|` (`R = F` before the first step), add it to the
  support `(z_j, f_j)`, drop it - and its conjugate partner if that is closer than 1e-12 - from the fitting set, refit
  the weights, `R = F - r(Z)` on the remaining fitting points, `residual = max |R|`.
* Rational approximant with `m` support points added in conjugate pairs:
  `r(z) = [sum_j f_j w_j / (z - z_j) + f_j^dagger wbar_j / (z - zbar_j)] / [sum_j w_j / (z - z_j) + wbar_j / (z - zbar_j)]`,
  `wbar_j = conj(w_j)`, so that `r(zbar) = r(z)^dagger`.
* Weights: the real unit vector `x = (Re w, Im w)` of length `2m` minimizing `||A^T x||`, where `A` is the real
  `2m x (2 N_fit n^2)` matrix `[Re A_c | Im A_c]` and
  `(A_c)_{xk} = sum' [(K C + Kbar Cbar)_{xk} F_k - K_{xj} f_j C_{jk} - Kbar_{xj} f_j^dagger Cbar_{jk}]` with
  `C_{jk} = 1 / (Z_k - z_j)`, `Cbar_{jk} = 1 / (Z_k - zbar_j)`, `K = [I; iI]`, `Kbar = [I; -iI]`; i.e. the left singular
  vector of `A` for its smallest singular value (`w = x K`, defined up to a real sign).
* Poles: the finite eigenvalues of the arrowhead pencil `A x = lambda B x`, `A = [[0, ww^T], [1, diag(zz)]]`,
  `B = diag(0, 1, .., 1)`, with `zz = (z_1, zbar_1, z_2, zbar_2, ..)` and `ww` interleaved the same way: the roots of
  `d(lambda) = sum_i ww_i / (lambda - zz_i)`, at most `2m - 1` of them, in conjugate pairs and real ones, sorted by real part.
* Residues of `r` at its poles (only used by the cleanup): adapol averages `dz r(pole + dz)` over
  `dz = 1e-5 * {+-1, +- i}`.
* Cleanup, repeated until nothing is removed: flag the poles with `max_ab |res_ab| < 1e-13` or `|Im pole| > 1e-4`;
  stop if at most one pole is flagged; otherwise move the support points closest to the flagged poles (unique indices)
  back into the fitting set and refit the weights. Afterwards the poles are replaced by their real parts.
* Search over the step count `s`. Bracket phase: run the pipeline with the AAA residual tolerance `tol` and no step
  limit; stop if `err < tol`, otherwise rerun with the step count fixed to (steps taken + 1); at most `max_upwind_steps`
  times, then `ValueError`. Bisection phase: the smallest step count between 1 and the bracket's whose pipeline meets
  `tol`. The result is its poles, residues and `error`.
* Orders above 1 use the compressed representation for every line (the root line through its node values); order 1 is
  not compressed, it uses the node values of the bath.
* Sample points: `Z_j = i (2 n_j + 1) pi / beta`, `n_j` the DLR imaginary-frequency node indices of cppdlr's `dlr_if`
  (`imfreq_ops`), NOT the DLR coefficient frequencies: `build_k_if(nmax, dlr_rf)` with `nmax = max(ceil(Lambda), 20)` has the rows
  `n = -nmax .. nmax-1` and entries `1 / ((2n+1) pi i - w_k)` (`w_k` = DLR frequencies scaled by `beta`); then `pivrgs(kmat, 1e-100)`
  on the COMPLEX matrix (`dotc(x, y) = sum conj(x) y`, `normsq = sum |x|^2`), pivots sorted ascending,
  `flip_to_mirror(piv, 2 nmax - 1)`, `n_j = piv_j - nmax`. The set is not symmetric under conjugation (two-band `beta = 5`:
  15 positive and 15 negative nodes of different magnitudes), so the conjugate partner of a new support point is almost
  never a fitting point and each AAA step removes one fitting point. `Z` equals the `nu.txt` of the DMFT cases.
* Quadrature of the residue step and of the error: `dyadic_panel_quadrature(12, n_levels)` sorted by node position (the
  left half `[0, 1/2]` panel by panel away from 0, then the right half panel by panel away from `1/2`),
  `n_levels = max(ceil(log2 Lambda) - 2, 1)`, `Lambda` clamped to at least 1. The fit uses `Lambda = 2 max|p_in| beta`; the
  error is `N(sop - sop_opt)`, the `L^2` norm of the difference on the quadrature of the DIFFERENCE, whose poles are the
  union of both sets. The least squares is numpy's `lstsq(rcond=None)`: singular values below `eps * max(M, N)` times the
  largest one are dropped.
* Residues of `r` at its poles: the 4-point rule is essential, not cosmetic. From the second AAA step on the poles come
  in nearly degenerate real pairs (the conjugate pairs have imaginary parts of 1e-16 .. 1e-11) whose individual analytic
  residues `n(p) / d'(p)` are large and cancel; averaging `dz r(p + dz)` over the circle of radius 1e-5 merges pairs closer
  than that and gives finite residues (analytic and 4-point residues differ by O(1) in the exported trace). In the
  exported baths the criterion `max |res| < 1e-13` never fires; the flags come from `|Im pole| > 1e-4`.
* Numerics of the pole problem, checked against the exported trace with numpy (`aaa_check.py`): the eigenvalues of `B A^-1`
  are useless (errors 1e-5 .. 2: the matrix is nearly singular when a pole lies close to zero); the standard problem
  obtained by eliminating the constraint is accurate (1e-15 .. 1e-12 relative at every non-degenerate step): with
  `e = ww^* / |ww|` and `V` an orthonormal basis of `e^perp = ker ww^T`, the finite eigenvalues are those of
  `H = V^H diag(zz) V - (V^H 1) (e^H diag(zz) V)^T / (e^H 1)`, of size `2m - 1`. When `|sum ww| / |ww|` is small (1e-10)
  `H` has a huge spurious eigenvalue and that pole is inaccurate; it is spurious anyway (imaginary part above 1e-4,
  the cleanup removes its support point). The reference's own poles also carry noise at steps where `sigma_min / sigma_max`
  is about 1e-13 (imaginary parts of order 1).
* Conditioning of the weights: `sigma_min / sigma_max` of `A` falls to 1e-11 at the steps that are used (1e-15 in the
  failing bath) with a gap `(sigma_2 - sigma_min) / sigma_max` of about 1e-10, so the smallest singular vector - and with
  it `w` - is determined only to about 1e-6 there. Forming `A A^T` and diagonalizing it is NOT enough (errors of O(1));
  an SVD is needed. A different SVD than LAPACK's therefore reproduces the reference weights to about 1e-6 at the last
  steps (exactly at the first ones); poles, residues and errors inherit that level.
* nQIST (`src/xca_dlr/compress.rs`, `grid::dlr_if`, linear algebra in `src/xca_dlr/spectral.rs`) runs the same pipeline:
  weights by a one-sided Jacobi SVD of `A^T`, poles by the standard problem `H` (balanced, complex Hessenberg QR),
  residues of `r` by the 4-point rule. The nonlinear variants of adapol are not ported, TRIQS/xca does not use
  them. In `BetheDmft` the compression is switched on with `hyb_compression = Some((tol, max_upwind_steps))`;
  the reference parameters are `(1e-9, 4)` for the single-band case and `(1e-8, 12)` for the two-band case.

## 3. Topologies and signs

* `all_connected_pairings(m)` enumerates the connected chord diagrams with `m` chords on `2m` vertices; each item is `(sign, pairing)`,
  `pairing` = list of `m` pairs `(i, j)`, `0 <= i < j < 2m`. Counts `C(m)` for `m = 1, 2, ...` = 1, 1, 4, 27, 248, 2830 (OEIS A000699, which starts with the empty diagram `C(0) = 1`).
  Signs: order 1: `+1`; order 2: `-1`; order 3: `+, -, +, +`.
* Per-order contributions (`block_sparse_solver.py`):
  `Sigma_m = sum_topologies (-1) * sign * raw_sigma(topology)`,
  `G_m      = sum_topologies (-1)^m * sign * raw_g(topology)`,
  where `raw_*` is the evaluator output for one topology (summed over all "backbones" = hybridization propagation
  directions and pole-expansion terms). Verified to 1e-14 for orders 1-3 (dimer) and 1e-15 (e_g).
* Pairing sign = sign of the permutation formed by the pairs sorted by first element (definition in 6.7); independently
  re-enumerated in `verify_case.py` for every order of every reference case.

## 4. Pseudo-particle propagator, Dyson equation, normalization

* Atomic propagator (`atomic_pseudo_particle_greens_function`): block-wise (symmetry sectors), with sector energies `E`
  measured from the ground state: `Z0 = sum_{blocks,i} exp(-beta E)`, `eta0 = -log(Z0)/beta`,
  `G0(tau) = U diag(-exp(-tau (E - eta0))) U^+`, i.e. the ppgf is stored IN THE FOCK BASIS of each symmetry block (not the eigenbasis).
  Equivalent closed form: `G0(tau) = -exp(-(H_loc - E0 - eta0) tau)` (verified to 0.0 on the reference cases; `gen_refs.py` asserts it
  for every case). pyed's and TRIQS's Fock bases coincide (H and all c matrices equal to 2e-16).
  NOTE: the DLR node sets need not contain tau = 0 or beta (first node ~3e-4 beta); values there are taken from the DLR
  representation (`make_gf_dlr(g)(beta)`), never from a node.
* Dyson equation (`dyson_it_ppsc::solve`), time-ordered Volterra form, per symmetry block:
  `G = G0 + K * G` with kernel `K = eta * G0 + G0 * Sigma`  (`*` = time-ordered convolution, matrix product in the block indices),
  solved as `(I - C_K) G = G0` with the convolution matrix `C_K` (section 1), LU factorization (`r * dim` unknowns), then
  hermitized: `G <- (G + G^+)/2`.
* 'classic' normalization (`normalize_pseudo_particle_gf`): `Z = -Tr G(beta)`, `deta = log|Z|/beta`,
  `G(tau) <- G(tau) exp(-tau deta)`, `eta <- eta + deta`. At self-consistency `-Tr G(beta) = 1`.
  Physical partition function `Z = -Tr G(beta) * exp(-beta eta)`.
* The other normalization schemes of TRIQS/xca (`normalization` of `solve()`), compared scheme by scheme with nQIST on
  `dimer/beta16` (orders 1-3) and `hubbard/beta50` (orders 1-3) in `norm/<scheme>/m<M>` (`gen_refs.py norm`); every solve
  of the reference starts from `eta = 0`, `G = G0`:
  - 'root': at fixed self-energy `eta` solves `Z_eta = 1`, `Z_eta = -Tr G_eta(beta)` with `G_eta` the solution of the Dyson
    equation at `eta`, with scipy's `root_scalar(method='halley')` (`xtol = 10 eps`, at most 50 iterations, started at the
    current `eta`; step `s / (1 - s f'' / (2 f'))` with `s = f/f'`), `Z' = -Tr (G*G)(beta)`, `Z'' = -2 Tr (G*G*G)(beta)`;
    then `G = G_eta`.
  - 'ode+root' / 'ode+classic': `eta` follows the root along the adiabatic switching `alpha Sigma`, `alpha: 0 -> 1`, by
    integrating `d eta/d alpha = -Tr[G_alpha * Sigma * G_alpha] / -Tr[G_alpha * G_alpha]` from `eta(0) = 0` (`G_alpha`
    solves the Dyson equation with `alpha Sigma`, the convolutions carry `Sigma` itself), with scipy's
    `solve_ivp(method='RK23')` (`atol = 100 eps`, `rtol = 1e-3`, Hairer's initial step, root-mean-square norm of the
    scaled error, safety 0.9, step factors 0.2 .. 10); then 'root' or 'classic'.
  - 'odeG+root' / 'odeG+classic': as above, but the propagator is integrated,
    `dG/d alpha = G * Sigma * G - (G * G) Tr[G * Sigma * G] / Tr[G * G]` from `G(0) = G0`, then
    `eta = Tr[G - G0 - G0 * Sigma * G] / Tr[G0 * G]` (traces at `beta`); then 'root' or 'classic'.
* Observables: `<O> = -Tr[O G(beta)]`; many-body density matrix `rho = -G(beta)` per block.
* Convergence criterion: `max |G_new - G_old|` on the nodes < `tol`; plain mixing `G <- mix * G_new + (1 - mix) * G`.

## 5. Self-consistent iteration (per expansion order m)

```
G = G0; eta = 0                       # start from the atomic propagator
repeat up to maxiter:
    Sigma = sum_{k=1..m} Sigma_k[G]   # sign convention section 3
    G_new = dyson_solve(Sigma, eta)   # section 4
    G_new = normalize(G_new)          # updates eta
    if max|G_new - G| < tol: break
    G = mix * G_new + (1 - mix) * G
G_tau = sum_{k=1..m} G_k[G]           # single-particle Green's function on the converged ppgf
```

## 6. Block-sparse diagram evaluator (`c++/triqs_xca/{hyb,backbone,block_sparse,block_sparse_backbone,atom_diag_utils}.*`)

### 6.1 Hybridization object (`hyb.cpp`)
* `poles` (scaled by beta), `coeffs[p]` (n x n), `values(t, a, b) = sum_p K(tau_t, om_p) coeffs[p](a, b)` on the nodes,
  `values_reflect = +/- reflect(values)` (`reflect(f) = f(beta - tau)`; the sign follows the backbone convention, see 6.3).
* Kernel tables `k_0_p/m(p) = K(0, +/- om_p)`, `k_it_p/m(t, p) = K(tau_t, +/- om_p)`.

### 6.2 Backbone (`backbone.hpp/.cpp`) - one ``backbone`` = one SOE-decomposed diagram with fixed line directions,
  pole indices and orbital indices; all choices are integer-indexed
* Contour vertices `0 .. 2m-1`; `topology(i, 0) < topology(i, 1)` are the two vertices of line `i`; line 0 touches vertex 0
  (the "special" line, kept on the grid as a pointwise factor); lines `1 .. m-1` are SOE-separated.
* Line directions `fb(i) in {0 = backward, 1 = forward}`.
  Operators at the vertices ("bar" = operator on the reflected segment):
  special line: no bars; forward -> annihilation on vertex 0, creation on the partner vertex; backward -> the reverse.
  Other lines: lower vertex unbarred, upper vertex barred; forward -> `c` (lower), `cbar^dag` (upper); backward -> `c^dag` (lower), `cbar` (upper).
* Pole decomposition of line `i >= 1` with pole `om_l` ("step 4(a)/(b)" of paper A sec. IV.2):
  forward line, `om_l <= 0`  (a): `K^- F` at the lower vertex, `K^+ Fbar^dag` at the upper vertex, prefactor `1/K^-(0)`;
  forward line, `om_l > 0`   (b): `Fbar` at the upper vertex, `K^+` on every edge between the two vertices,
                                    prefactor `1/(K^+(0))^(#edges - 1)`;
  backward line, `om_l >= 0` (a): `K^+ F^dag` at the lower vertex, `K^- Fbar` at the upper vertex, prefactor `-1/K^+(0)`;
  backward line, `om_l < 0`  (b): `Fbar` at the upper vertex, `K^-` on every edge, prefactor `-1/(K^-(0))^(#edges - 1)`;
  where `K^+/- = K(., +/- om_l)`, edge `j` = `(j, j+1)`, `#edges = topology(i,1) - topology(i,0)`.
* Orbital indices: one per non-special line, shared by its two vertices; `-1` on vertex 0 and its partner.
* Flat index `f_ix = o_ix + n^(m-1) p_ix + (n P)^(m-1) fb_ix` (digits: little-endian, `o_ix` in base n, `p_ix` in base P, `fb_ix` in base 2).
  Number of backbones: `(2 n P)^(m-1)` (self-energy); the correlator backbone has no special line, directions for `m-1` lines.
* `CorrelatorBackbone`: no line at vertex 0; creation operator on vertex 0 and annihilation on `topology(0,1)` (external operators).

### 6.3 Operators (`BlockOpSymQuartet Fq`, built by `get_operators(atom_diag, hyb_coeffs)`)
* Symmetry sets = connected components of the flavour graph induced by the hybridization (the coefficient matrices must be
  block diagonal w.r.t. the sets; checked by `check_sym_set_block_diagonal`). `sym_set_labels(o)`, `sym_set_inds(o)`, `sym_set_to_orb(p, i)`.
* For each set `q`: `Fs[q]`, `F_dags[q]` (unbarred `c`, `c^dag`) and `F_bars_refl[q]`, `F_dag_bars[q]` (barred, reflected convention).
  Each is block sparse: `get_block(b_ix)` = array `(orb, row, col)`, `get_block_index(ip)` = destination block when acting on
  block `ip` (-1 if none), `get_block_size(ip, 0/1)` = row/column dimension.
* Exact construction of the barred operators: see 6.6.

### 6.4 Self-energy evaluation (`block_sparse_backbone.cpp`, read up to line 300)
* Buffers `T`, `U`, `GKt` (`r x Nmax x Nmax`), `Tkaps` (`max set size x r x Nmax x Nmax`), `Tmu`.
* `find_path_self_energy(G, backbone, f_ix)`: for every block `b_ix` of Sigma and symmetry set `p_kap` at vertex 0, walk the
  block path: vertex 0: `F(w=0, p_kap).get_block_index(b_ix)`; then `F(w).get_block_index(ip)` for `w = 1 .. vct0-1`
  (`vct0 = topology(0,1)`); `ind_path(w)` = block of `G` on edge `(w, w+1)`; skip if any step is missing. Second half from
  `vct0` to `2m-1` (only `p_mu == p_kap` contributes) must return to `b_ix`.
  `block_dims(0)` = Sigma block dims, `block_dims(1)` = `G` block after vertex 0, `block_dims(w+2)` = row dim of the next factor.
* `multiply_left_vertex(v_ix)`: `T[v_ix+1] = F[v_ix] T[v_ix]` for all `t`, then multiply the vertex kernel
  `K(tau_t, Ksign * om_l)` (if `Ksign != 0`); `F` = one of `Fs / F_dags / F_bars_refl / F_dag_bars` (block `ind_path[v_ix-1]`, orbital `sym_set_inds(orb)`),
  barred operators carry the pole index as a second orbital index `(qo_ix, l_ix, _, _)`.
* `integrate_left_edge(e_ix)`: `GKt = G[block ind_path[e_ix]] * (product of the edge kernels K(tau_t, Ksign om_l))`, then
  `T[e_ix+1] = convolve(GKt, T[e_ix])` (time-ordered convolution, coefficients in / values out).
* `multiply_left_vertex_and_right_zero_vertex(is_forward, ...)`: closes the chain with the special line at the node values:
  `Tkaps[kap] = T[vct0] F_kap` (operator at vertex 0 from the right, `F` if forward else `F^dag`), then
  `Tmu = +/- sum_kap hyb_oo(t, mu, kap) Tkaps[kap]` pointwise, with `hyb_oo = values(t, mu, kap)` (forward) or
  `values_reflect(t, kap, mu)` (backward, index order transposed), sign `+1` forward / `-1` backward; then
  `T[vct0+1] += F_mu Tmu` (`F^dag` if forward else `F`) and continue the chain to the last vertex; apply the prefactor.
* `eval_self_energy_fixed_indices(G, backbone, b_ix, p_kap, p_mu)`: `T = G[ind_path(0)]`; for `v = 1 .. vct0-1`:
  `multiply_left_vertex(v)`, `integrate_left_edge(v)`; then `multiply_left_vertex_and_right_zero_vertex(is_forward = !has_dag(vertex 0))`;
  for `v = vct0+1 .. 2m-1`: `integrate_left_edge(v-1)`, `multiply_left_vertex(v)`; `multiply_prefactor()`;
  `T_out *= diag_order_sign * prefactor_sign` with `diag_order_sign = (-1)^m * (-1 if the special line is backward`);
  add to `Sigma` block `b_ix` if `max|T_out| > 1e-16`. The final edge convolution yields the values on the nodes.
  `compute_self_energy` = sum over all flat indices `f_ix in [0, (2 n P)^(m-1))` (MPI: scattered over ranks, reduced).

### 6.5 Single-particle Green's function (`eval_correlator`, `CorrelatorBackbone`)
* External operators `mu_ops = { c_o }`, `kap_ops = { c_o^dag }` (block-sparse, by orbital index `o < n`).
* Right half, vertices on `[tau, 0]`: for every block `b_ix` (block of `G` at the right end): path `ind_path(0) = b_ix`,
  `ind_path(w) = F(w).block_index(ind_path(w-1))` for `w = 1 .. vct0-1`; `T = G[ind_path(0)]`; for `v = 1 .. vct0-1`:
  `multiply_left_vertex(v)`, `integrate_left_edge(v)`; `multiply_prefactor`; `T_out *= prefactor_sign`; store `right[b_ix] = T_out`
  (shape `r x dim(ind_path(vct0-1)) x dim(b_ix)`), `right_inds(b_ix) = ind_path(vct0-1)`.
* Left half, vertices on `[beta, tau]`: for every block `b_ix`: `ind_path(vct0) = b_ix`, `ind_path(w) = F(w).block_index(ind_path(w-1))`
  for `w = vct0+1 .. 2m-1`; `U = G[ind_path(2m-1)]`; for `v = 2m-1 down to vct0+1`: `multiply_right_vertex(v)`
  (`U_v = U_v+1 F`, kernel `K(., -Ksign om_l)`), `integrate_right_edge(v-1)` (`U_e = convolve(U_e, G * edge kernels)`);
  `U = reflect(U)` (outer `[beta, tau]` integral runs backwards); `left[ind_path(vct0)] = U` (shape `r x dim(ind_path(2m-1)) x dim(b_ix)`),
  `left_inds(b_ix) = ind_path(2m-1)`.
* Join: for each `mu`, each right block `b_ix`: `ip = right_inds(b_ix)`, after `O_mu`: `ip2 = mu_ops[mu].block_index(ip)`,
  left block `c = left block whose left_inds == ip2`; `correlator(t, mu, kap) += Tr[left(t) O_mu right(t) O_kap]`
  for every `kap` with `kap_ops[kap].block_index(c) == b_ix`. Sum over all flat indices `(2 n P)^(m-2)`.
* `compute_one_time_correlator`: the same with arbitrary TRIQS operators at `tau` and at `0`.

### 6.6 Operator construction (`atom_diag_utils.cpp::get_operators_impl`, `block_sparse.cpp::BlockOpSymQuartet`)
* Symmetry sets: two flavours are in the same set iff their sparsity patterns coincide, i.e. `c_connection(o, s) == c_connection(o', s)`
  for every subspace `s` (the destination subspace of `c_o` acting on `s`). `sym_set_labels`, `sym_set_inds`, `sym_set_to_orb`.
* Operator blocks are in the FOCK BASIS restricted to the subspaces (NOT the eigenbasis): `get_full_operator_matrix_impl`
  transforms the eigenbasis block `c_matrix(o, s1)` with `U2 c U1^+` to the Fock basis and `get_operators_impl` picks the
  entries `(fock_states[s2][i], fock_states[s1][j])`, which returns the Fock-basis matrix. The same holds for `G0`, `G`, `Sigma`
  and every ppgf-space quantity of the solver (verified numerically: `G0 = -exp(-(H - E0 - eta0) tau)` in the exported basis).
  `Fs[q].block(b)` has shape `(set size, dim(c_connection), dim(b))`.
* Barred operators (on the reflected segment) ABSORB the hybridization coefficient and the pole index of their line:
  `F_dag_bars[q].block(b)[lam, l] = sum_nu hyb_coeffs[l](nu_orb, lam_orb) * F_dags[q].block(b)[nu]`,
  `F_bars_refl[q].block(b)[nu, l] = - sum_lam hyb_coeffs[l](nu_orb, lam_orb) * Fs[q].block(b)[lam]`  (note the minus sign),
  with `nu`, `lam` running inside the symmetry set `q` only (the coefficients must be block diagonal w.r.t. the sets up to
  `sym_set_coupling_tol = 1e-12` relative to `max|hyb_coeffs|`). This is why a backbone line carries ONE orbital index: the
  other one is summed over here.
* Utilities (`block_sparse.cpp`): `convolve_ppsc(G1, G2)` = blockwise time-ordered convolution of every matrix element;
  `trace(G)` = `sum_b Tr[G_b(beta)]`; `expectation_value(O, G)` = `- sum_b Tr[(U_b O_eig U_b^+) G_b(beta)]`, i.e. the operator block
  is rotated to the Fock basis of the block before contracting with the ppgf (also Fock basis).

### 6.7 Topologies and pairing sign (`python/triqs_xca/diag.py`)
* `all_pairings(m)`: recursive pairing of the vertex list `0 .. 2m-1`: pair the first unpaired element with the element at position
  `i` of the remaining list, flip the parity when `i` is even, start from `+1`. Equivalently the pairing sign is the sign of the
  permutation `(p_1.0, p_1.1, p_2.0, p_2.1, ...)` with the pairs sorted by their first element (checked by hand on two order-3 diagrams).
* `is_connected(pairing)`: the crossing graph of the chord diagram must be connected; start from the chords incident on vertex 0
  and flood through `is_crossing` (`a < c < b < d` or `c < a < d < b`).
* Test vector, order 3: `+1 [(0,2),(1,4),(3,5)]`, `-1 [(0,3),(1,4),(2,5)]`, `+1 [(0,3),(1,5),(2,4)]`, `+1 [(0,4),(1,3),(2,5)]`;
  counts 1, 1, 4, 27, 248, 2830 for m = 1..6 (OEIS A000699, indexed from the empty diagram).

### 6.8 Open point (to be settled numerically in the nQIST DLR module, not by reading)
* Whether the in-house node construction (fine Chebyshev grids + pivoted reorthogonalized Gram-Schmidt) reproduces the cppdlr
  node sets of the reference cases exactly; the exported `tau.txt` / `rfnodes` files are the yardstick.
* nQIST counterpart of `AtomDiag`: the sectors and verbose operators of `src/hamilton.rs` (to be inspected when implementing).

## 7. Reference cases

`hubbard/beta50/corr` (generator `gen_refs.py corr hubbard`): one-time correlators of TRIQS/xca (`eval_one_time_correlator`, the
same backbones and join as the single-particle Green's function with the operators `[S_z, S_+]` at `tau` and `[S_z, S_-]` at `0`,
`S_z = (n_up - n_down)/2`, `S_+ = c^dag_up c_down`; columns `(S_z,S_z), (S_z,S_-), (S_+,S_z), (S_+,S_-)`): `bare/corr_m<M>_topo<k>_raw.txt`
on the atomic propagator, `sc/corr_cum_m<M>.txt` and `sc/corr_inc_m<M>.txt` on the converged propagator of order `M`, and
`ed/corr_tau_dense.txt`. Sign: the library value is `-<T O(tau) O(0)>` for any two operators (with `c, c^dag` it is the
Green's function `G = -<T c c^dag>`), confirmed against the exact `<T S_z S_z>` and `<T S_+ S_->`: XCA `corr(0)` = -0.2027,
-0.1956, -0.1939 for orders 1-3 against the exact -0.193825. Only `(S_z,S_z)` and `(S_+,S_-)` are non-zero (S_z conservation).

| Case | Model | Parameters | Orders | Reference | Files |
|---|---|---|---|---|---|
| `dlr/beta{2,16,8,10}_...` | DLR primitives | (beta, Lambda, eps) = (2,40,1e-10), (16,320,1e-10), (8,80,1e-6), (10,60,1e-10) | - | closed forms | nodes, cf2it, ipmat, LU, test functions f1/f2, convolution |
| `dimer/beta2`, `dimer/beta16` | paper A sec. V.1 spinless dimer | t=1, t_b=1.5, v=1.5, U=4; Lambda=20 beta, eps=1e-10, tol=1e-9 | self-consistent 1-4, bare 1-4 (1-5 at beta=2) | ED | inputs, bare, sc/m*, ed |
| `eg_disc/beta2`, `eg_disc/beta16` | paper A sec. V.2 e_g, discrete bath | U=2, J_H=0.2, s=0.5, eps_k=+-2.3, mu=(3U-5J_H)/2-1.5; Lambda=10 beta, eps=1e-10, tol=1e-6 | 1-3 | ED | same |
| `eg_metal/beta8` | paper A sec. V.2 e_g, semicircular bath | D=2, s=1, beta=8; Lambda=80, eps=1e-6, tol=1e-7 (the committed data; tol=1e-4 was generated first and gave references at diff_G 5e-5); the compression fails at that tolerance, so the bath is the full DLR basis of 20 poles | 1-3 | none (MC in the paper) | same |
| `hubbard/beta50` | Hubbard atom at half filling (Kramers-degenerate ground state) with two bath levels per spin (`gen_refs.py hubbard`, `hubbard_models`) | U=4, mu=2, eps_b=+-1, V=1; Lambda=20 beta, eps=1e-10, tol=1e-9 | self-consistent 1-3 | ED (64 states) | inputs, sc/m*, ed; the low-temperature case of the normalization schemes |
| `dimer/beta16/norm`, `hubbard/beta50/norm` | the normalization schemes of TRIQS/xca other than 'classic' on those cases (`gen_refs.py norm`) | as the case | 1-3, `norm/<scheme>/m<M>` with the files of `sc/m<M>` plus `trace.txt` ('root' on the Hubbard atom: 20 iterations at most, it does not converge) | 'classic' of the same case | eta, G, Sigma, G_tau, summary, trace |
| `dmft_single/beta10`, `dmft_two/beta5` | Bethe-lattice DMFT, half filling, Delta(i nu) = t^2 G(i nu), t = 1 | single: U = 6, mu = U/2, beta = 10; two: Kanamori U = 3, J_H = 0.4, mu = (3U-5J_H)/2, beta = 5; Lambda = 20 beta, eps = 1e-10, ppsc tol = 1e-8, DMFT tol = 1e-7, mixing 0.5 | 1-3, each converged from the free bath | none | inputs, atom_diag basis, per order: ppgf, Sigma_pp, G, Delta (tau and i nu), hybridization poles used, DMFT history |

Convergence vs ED (max abs error of G on the dense grid), TRIQS/xca:
dimer beta=2: 3.25e-2, 6.71e-3, 1.08e-3, 1.60e-4 (orders 1-4); dimer beta=16: 1.30e-2, 3.51e-3, 8.03e-4, 1.79e-4;
e_g discrete beta=2: 1.22e-1, 4.63e-2, 1.57e-2 (orders 1-3); e_g discrete beta=16: 1.21e-1, 4.58e-2, 1.76e-2 (orders 1-3);
hubbard beta=50: 5.53e-2, 1.14e-2, 3.03e-3 (orders 1-3), double occupancy 0.0944, 0.1087, 0.1120 against 0.11235 (ED).

Basis of the exported arrays (all cases): `H_loc.txt`, `fundamental_<a>.txt` and every ppgf-space array (r, N_fock, N_fock) use one
Fock basis (the fundamental-operator order of `flavors`), block diagonal in the subspaces listed in `case.json:atom_diag`;
single-particle arrays are (r, n_flavor, n_flavor). Generator: `gen_refs.py`; independent checks: `verify_case.py <case_dir>`.

## 8. Discrepancies and pitfalls found

1. Paper A's displayed hybridization for the dimer, `2 t^2 (i nu I - H0)^-1` with `H0 = +t_b sigma_x`, is the `sigma_z` conjugate of
   the hybridization of the paper's own Hamiltonian (`2 t^2 (i nu I + t_b sigma_x)^-1`, bath hopping `-t_b`). They are different physical
   models. The reference cases use the Hamiltonian (off-diagonal element of `Delta(tau)` positive). With the displayed sign TRIQS/xca
   does not converge to the ED of the paper's Hamiltonian; with the consistent sign it converges by ~5x per order.
2. The imaginary-time hybridization must carry the Fermi factor (Lehmann form). Missing it gives self-consistent-looking nonsense.
3. `BlockGf` `G0`, `G`, `Sigma` are indexed by the AtomDiag block names; `Delta_tau`, `G_tau` by the `gf_struct` block names.
4. At large beta the order-m increment of G can be ~1e-9; differences of cumulative library results then carry ~1e-7 relative round-off.
5. pyed's `get_tau_greens_function_component` is too slow for 12 modes (4096 states) x 2001 time points; the generator uses a
   block-wise Lehmann sum in the conserved `(N_up, N_down)` sectors (`exact_greens_function`), cross-checked against pyed on the dimer.
6. DLR node sets need not include tau = 0 or beta: `G(0)`, `Tr G(beta)` etc. must be evaluated from the DLR representation.
7. The ppgf-space arrays of TRIQS/xca (operators, G0, G, Sigma) live in the Fock basis of each subspace, not the eigenbasis; a
   wrong assumption here produced a non-commuting `[H, G0]` until the raw stored arrays were tested against the Lehmann form.
8. The Adapol compression falls back to the FULL DLR basis when `hyb_tol` cannot be met (two-band Bethe DMFT at hyb_tol = 1e-9:
   "Compression failed ... after 4 steps, with final error 5.4e-5"); orders >= 2 then cost (r/p)^2 more. The full basis is exact in
   the DLR sense, so the reference stays well defined; the poles actually used are exported per DMFT order.
9. `hyb_comp=False` or a bath with ~r poles makes order >= 3 very slow for continuous baths (the dimer did not finish order 3 in
   5 min with 23 poles versus 0.3 s with the exact 2 poles); give exact or compressed poles.
10. The count table was first mis-transcribed here as `1, 1, 1, 4, 27, 248` for `m = 1..6`; the correct table is
    `1, 1, 4, 27, 248, 2830` (OEIS A000699 starts with the empty diagram). Confirmed by an independent enumeration and by the
    topology lists TRIQS/xca exported for orders 1-4 (`dimer/beta16/topologies.txt`).
11. The DLR solution of the Volterra equation is unreliable when `eta` is far from its self-consistent value `eta*`: the solution
    grows like `exp(beta |eta - eta*|)` and so does the condition number of `(I - C_K)`. On `hubbard/beta50` at `eta = 0`
    TRIQS/xca and nQIST both give `-Tr G(beta) = -1e12` where a quadrature solution of the same equation gives `+1.5e12`: the
    growing mode comes out with the wrong sign and the Volterra residual of the DLR solution is O(1). Consequences: 'root'
    started at `eta = 0` fails there (TRIQS/xca wanders to `eta = -9.2e+02`, or reports convergence at `4e+260` at order 3);
    'classic' still works because `log|Z|/beta` is right to 1% and points to `eta*` (0.55 against 0.70 at the first iteration);
    the adiabatic continuation keeps every evaluation near a root. `hubbard/beta50` has `beta eta*` = 35 .. 40 and is the
    reference case for all of this; the gapped dimer shows no such effect up to beta = 8192 (all six schemes converge there).
12. The magnitude `|Z|` in 'classic' is essential for that case: requiring `Z > 0` makes 'classic' fail in its first iteration.
13. Halley's step in scipy is `s / (1 - s f'' / (2 f'))` with `s = f/f'`. With a factor 2 too much the iteration oscillates around
    the root forever (found on the first iteration of `hubbard/beta50`, where the ODE start is 3.6e-5 from the root).
14. scipy's `norm` of the IVP module is the root mean square over the components, not the 2-norm; with the 2-norm RK23 takes
    different steps (found by comparing the number of evaluations and `y(1)` of `y' = y cos t` with `solve_ivp`).
15. `exact_greens_function` takes the two conserved number operators `N_up`, `N_down`, each annihilation lowering exactly one of
    them. Passing `(N_total, N_up)` silently drops every `c_up` contribution (`G_00 = 0`, `G_11` correct).
16. The Hubbard atom has to be coupled to spin-resolved bath levels (two per spin) for `Delta` to be proportional to the identity.
    A spinless bath coupled to both spins has `Delta` proportional to the all-ones matrix and breaks `S_z` conservation: the ED
    then has `G_up,down != 0` and the XCA error against it does not fall with the order.
17. 'ode+classic' and 'odeG+classic' carry the relative error (1e-3) of the continuation into `eta`: at the same `diff_G` their
    `eta` differs from the root by up to 2.4e-5. Compare `eta` of these two schemes with a 1e-6 bound; the root-finding schemes
    agree with TRIQS/xca to 1e-12 in `eta` and to `diff_G` itself in the propagators.
18. pyed's `get_tau_greens_function_component` returned 0 when called with a single time point in this version (it agrees with
    the block-wise Lehmann sum on the dimer when given several points). The generator cross-checks the Hubbard atom against an
    explicit dense Lehmann evaluation on the full Fock space instead (`explicit_greens_function`).
19. `gen_refs.py` wrote the dense-grid propagators with `.real`, which drops the imaginary part of a complex `G` (the triangle
    then showed a constant error of 0.247 against ED, the size of that imaginary part); the dense exports are complex now.
20. The three-orbital ring needs two bath levels that couple to linearly independent orbital combinations. With one common
    combination the impurity is a single channel and the order-2 self-energy vanishes identically (both evaluation paths of
    TRIQS/xca agree on that zero); the reference bath uses the phase patterns `e^{2 pi i theta_k a}` with `theta = (0.4, 0.7)`.
21. In an explicit Lehmann evaluation the eigenvector matrix of a Hermitian (complex) eigenproblem has to be put back as
    `V e^{-t w} V^+`; a transpose (harmless for real matrices) gave a wrong dense cross-check.
