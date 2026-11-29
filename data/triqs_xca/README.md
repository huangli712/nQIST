# TRIQS/xca reference data

Reference data generated with [TRIQS/xca](https://github.com/TRIQS/xca)
(commit `35b0c59`, v0.1.0, `BlockSparseSolver`) for the tests of
`src/xca_dlr`, the equilibrium XCA on the DLR grid that is ported after
it. The tests compare the nQIST implementation with these numbers; they
do not run TRIQS/xca.

## Provenance

- TRIQS/xca was built from source against TRIQS 4.0.2 and cppdlr 1.3.0
  (conda-forge), with adapol 0.2.x, pyed and GTest as build subprojects.
- The data was produced through the TRIQS/xca Python API; the exact
  diagonalizations use pyed. The generator (`gen_refs.py`), its
  independent checker (`verify_case.py`) and the importer of the DMFT
  orders (`import_dmft_order.py`) are in `scripts/triqs_xca`, together
  with the porting notes (`SPEC.md`).
- Every case was checked before it was imported: all stages completed,
  the self-consistent results converge order by order towards the exact
  diagonalization, the two sign-composition identities of the reference
  hold to 1e-14, and the atomic propagator equals its Lehmann form.
- The hybridization compression benchmarks (`compress/`) were generated
  with adapol itself, called as TRIQS/xca's `fit_hybridization` does
  (`gen_refs.py compress`).

## Format

- One row per DLR node; the times are `tau.txt` (`tau / beta` of the
  DLR nodes, increasing from 0 to `beta`; the nodes need not include
  either end).
- Entries are blank-separated. A complex array is stored as its real
  part in `<name>.txt` and, when not negligible, its imaginary part in
  `<name>.im.txt`. Lines starting with `#` are comments.
- Arrays over the pseudo-particle (Fock) space have `N * N` columns per
  row (`(i, j)` of the Fock basis), arrays over the flavours `n * n`
  columns.

Files of a case directory:

| file | content |
|---|---|
| `H_loc.txt` | local Hamiltonian, `N x N`, Hermitian (real symmetric except in `triangle/beta5`, whose imaginary part is `H_loc.im.txt`), Fock basis |
| `fundamental_a.txt` | annihilation operator `c_a` of flavour `a`, `N x N` |
| `eta0.txt`, `G0_nodes.txt` | atomic pseudo-particle chemical potential and propagator |
| `hyb_poles.txt`, `hyb_coefs.txt` | hybridization `sum_l c_l K(tau, om_l)`: physical poles, `P x (n*n)` coefficients |
| `delta_nodes.txt` | hybridization on the nodes |
| `bare/` | bare expansion on `G0`: increments and sums of the self-energy and the single-particle Green's function per order, and the raw value of every topology |
| `sc/m<M>/` | self-consistent solution of the orders `1..=M`: `eta.txt`, `G_nodes.txt`, `sigma_nodes.txt`, `G_tau_nodes.txt`, `summary.txt` (convergence, iteration counts, observables) |
| `ed/` | exact diagonalization of the full Hamiltonian (pyed): `G_tau_dense.txt` on the dense grid `tau_dense.txt`, and `summary.txt` with its observables and the error of the reference against it per order |
| `norm/<scheme>/m<M>/` | the self-consistent solution under another normalization scheme of TRIQS/xca (`root`, `ode+root`, `ode+classic`, `odeG+root`, `odeG+classic`; `sc/m<M>` is `classic`): the files of `sc/m<M>` and `trace.txt` (the iterations of the reference) |
| `corr/` | one-time correlators (`hubbard/beta50`): `bare/` the raw value of every topology on `G0`, `sc/` the sums and increments per order on the converged propagator, `ed/` the exact time-ordered correlator on the dense grid |
| `dlr/` | DLR primitives of four `(beta, Lambda, eps)` sets: nodes, basis matrices, test functions |

Every `sc/m<M>/` of the DMFT cases also stores the hybridization that
the reference used for that solution: `hyb_poles`, `hyb_coefs` (the
converged bath, compressed by the reference for the orders above 1) and
`delta_nodes`, `delta_iw_nodes` (the same bath before the compression),
the local Green's function on the Matsubara nodes (`G_iw_nodes`) and
those nodes (`nu.txt`, `nu.im.txt`, `i nu`).
`dimer/beta16/dyson/iter1.txt` is the pseudo-particle propagator after
the first self-consistency iteration of TRIQS/xca, before the
normalization step.

The dimer, `e_g` (discrete bath), Hubbard atom and triangle cases have
`ed/`: the Green's function of the exact diagonalization on 2001 points
from 0 to `beta`, computed with pyed from the full Hamiltonian (impurity
and bath), i.e. with a code independent of TRIQS/xca's solver. The cases
without an exact solution are `eg_metal/beta8` (the paper compares it with
Monte Carlo) and the two DMFT cases.

## Cases

| directory | model | beta | Lambda | r |
|---|---|---|---|---|
| `dimer/beta16`, `dimer/beta2` | fermion dimer of Sec. V.1 of the XCA paper (`t = 1`, `v = 1.5`, `U = 4`, `t_b = 1.5`), two bath poles | 16, 2 | 320, 40 | 41, 23 |
| `eg_disc/beta16`, `eg_disc/beta2` | two-band `e_g` model of Sec. V.2 (`U = 2`, `J_H = 0.2`, `s = 0.5`, bath levels `+-2.3 t`) | 16, 2 | 160, 20 | 34, 18 |
| `dmft_single/beta10` | single-band Hubbard `U = 6`, half filling, Bethe lattice `t = 1` | 10 | 200 | 36 |
| `dmft_two/beta5` | two-band Kanamori `U = 3`, `J_H = 0.4`, half filling, Bethe lattice `t = 1` | 5 | 100 | 30 |
| `eg_metal/beta8` | two-band `e_g` model with a semicircular bath (`D = 2`, `s = 1`); compressed by the reference only to its full DLR basis of 20 poles; reference converged to 4.5e-8 | 8 | 80 | 20 |
| `hubbard/beta50` | Hubbard atom `U = 4`, half filling (Kramers-degenerate ground state), two spin-resolved bath levels `+-1` with `V = 1`: the low-temperature case of the normalization schemes (`beta eta*` = 35..40) | 50 | 1000 | 50 |
| `triangle/beta5` | three spinless orbitals on a ring with flux (`v`, `v`, `v e^{0.4 pi i}`), nearest-neighbour repulsion `U = 2`, two shared bath levels `+-1` with complex couplings: a complex Hermitian `H_loc` and hybridization | 5 | 100 | 30 |
| `compress/<bath>` | hybridizations to compress (see below) | 10, 5, 16 | 200, 100, 320 | 36, 30, 41 |

Every set uses `eps = 1e-10`, except `eg_metal/beta8` (`1e-6`).

## Hybridization compression (`compress/`)

Benchmarks of the compression of a hybridization to a few poles, which
TRIQS/xca performs before every impurity solve of second order and above
(`fit_hybridization`, adapol's `TriqsDLRCompression`; see section 2.1 of
`SPEC.md`). Each bath is one directory with everything adapol computed for
it, so that every step of the nQIST port (`src/xca_dlr/compress.rs`) can
be compared:

| file | content |
|---|---|
| `dlr_rf.txt`, `coefs.txt` | the bath as a sum of poles on the DLR coefficient frequencies: scaled frequencies, `n*n` residues |
| `Z.txt`, `F.txt` | the sample points (the DLR imaginary-frequency nodes `i nu`) and the bath `s(Z)` |
| `quad_t.txt`, `quad_w.txt` | the dyadic Gauss-Legendre quadrature of the residue fit, nodes and weights on `[0, 1]` |
| `aaa_support.txt`, `aaa_weights.txt`, `aaa_residual.txt`, `aaa_fitting.txt`, `aaa_raw_poles.txt` | the AAA without cleanup after 1, 2, ... steps: support points (indices into `Z`), weights, largest residual, fitting points (0 or 1 per sample point), poles |
| `aaa_support_final.txt`, `aaa_weights_final.txt`, `aaa_residual_final.txt`, `aaa_poles.txt` | the same after the cleanup of Froissart doublets |
| `aaa_counts.txt` | per step count: (steps, support points before and after the cleanup, poles before and after) |
| `pass_steps.txt`, `pass_poles.txt`, `pass_error.txt`, `pass_aaa_error.txt`, `pass_counts.txt` | the passes of the search over the step count, by step count: (steps, poles, meets the tolerance), the error and the AAA residual |
| `poles.txt`, `residues.txt` | the result, when the compression succeeded |
| `summary.txt`, `case.json` | `beta`, `lambda`, `max_upwind_steps`, `tol`, `outcome` (1 or 0), `n_poles`, `aaa_steps`, `error` |

Padded arrays are filled with zeros; `aaa_counts.txt` and `pass_counts.txt`
give the lengths.

The 20 baths: the free Bethe baths (`*_free`) and the baths of iterations
1, 2, 4, 8 and the middle and last one of an order-1 DMFT run started
from them (`*_traj*`), the converged DMFT baths of orders 2 and 3
(`*_conv_m2`, `*_conv_m3`), the dimer bath (`dimer16`, two exact poles),
and the converged two-band bath of order 2 at the tolerance where the
compression of the reference fails (`two_conv_m2_tight`: `tol = 1e-9`
with 4 steps of the bracket phase; TRIQS/xca then falls back to the full
DLR basis). The others use what the reference runs use: `tol = 1e-9`
with 4 steps for the single band and the dimer, `tol = 1e-8` with 12 steps
for the two band. adapol compresses 19 of the 20: the single band to 9 or
13 poles in 5 or 7 AAA steps, the two band to 7, 9 or 11 poles in 4 to 6
steps, the dimer to 3 poles (the third with a residue of 2.4e-13), with
errors between 1.6e-11 and 5.2e-9.

## Conventions

- The dimer hybridization is `2 t^2 (i nu + t_b sigma_x)^-1`, which is
  the one consistent with the Hamiltonian of the paper. The formula
  displayed in the paper differs from it by a `sigma_z` conjugation
  (the sign of the off-diagonal elements); with the displayed formula
  the expansion does not converge order by order.
- Flavours of the `e_g` and two-band Kanamori models are ordered by
  orbital first: `a = 2 * orbital + spin` (`0 = up 0`, `1 = down 0`,
  `2 = up 1`, `3 = down 1`).
- The reference self-consistent solutions of `eg_disc` are converged to
  `diff_G` = 1.7e-7 (`beta16`) and 6.4e-8 (`beta2`) only; the
  corresponding tests bound the deviations relative to that.
- The hybridization coefficients are the residues of
  `Delta(i nu) = V g(i nu) V^+`, `c_l = V_{.l} V_{.l}^+` (complex Hermitian
  for the triangle; `hyb_coefs.im.txt`).
- The one-time correlator of TRIQS/xca follows the sign convention of the
  Green's function: its value is `-<T O(tau) O(0)>` for any two operators
  (with `c`, `c^dag` it is `G = -<T c c^dag>`). `hubbard/beta50/corr`
  stores the operators `[S_z, S_+]` at `tau` and `[S_z, S_-]` at `0`
  (`S_z = (n_up - n_down)/2`, `S_+ = c^dag_up c_down`); its exact
  reference is the time-ordered correlator itself, so the tests compare
  `-C` with it.
- The normalization schemes (`norm/`) are all started from the atomic
  propagator with `eta = 0`, as the reference does. Without a final root
  finding (`ode+classic`, `odeG+classic`) the solution keeps the relative
  error (1e-3) of the adiabatic continuation, and the two schemes are
  compared with a 1e-6 bound.

## Tests that use it

| test | data |
|---|---|
| `xca_dlr::grid`, `xca_dlr::imtime` | `dlr/`; the imaginary-frequency nodes of `dmft_*` (`nu.txt`) and `compress/*` (`Z.txt`) |
| `xca_dlr::compress` | `compress/` |
| `xca_dlr::sectors` | `G0_nodes`, `eta0`, `H_loc`, `fundamental_*` of `dimer/beta16`, `eg_disc/beta16` and `triangle/beta5` |
| `xca_dlr::hyb`, `xca_dlr::evaluator` | inputs and `bare/` of `dimer/beta16`, `dimer/beta2`, `eg_disc/beta16`, `eg_metal/beta8`, `triangle/beta5` |
| `xca_dlr::solver` | `sc/` and `ed/` of `dimer/beta16`, `dimer/beta2`, `eg_disc/beta16`, `eg_disc/beta2`, `hubbard/beta50`, `triangle/beta5`, and `dimer/beta16/dyson` |
| `xca_dlr::solver` (normalization) | `norm/` of `dimer/beta16` and `hubbard/beta50` |
| `xca_dlr::solver` (correlator) | `hubbard/beta50/corr` |
| `xca_dlr::analytic` (tests only) | inputs and `bare/` of `dimer/beta2`, `triangle/beta5`; the closed forms of `analytic_diagrams.py` of TRIQS/xca |
| `xca_dlr::dmft` | `dmft_single/beta10/sc/m1..m3`, `dmft_two/beta5/sc/m1..m3` |

`xca_dlr::solver` also checks the solutions against the exact
diagonalization: on the dense grid the error of `G` against `ed/` must
fall from order to order and must equal the error recorded for the
reference (dimer `beta16`: 1.30e-2, 3.51e-3, 8.03e-4, 1.79e-4; dimer
`beta2`: 3.24e-2, 6.71e-3, 1.08e-3, 1.60e-4; `e_g` `beta16`: 1.21e-1,
4.58e-2; `e_g` `beta2`: 1.22e-1, 4.63e-2, 1.57e-2; Hubbard atom
`beta50`: 5.53e-2, 1.14e-2, 3.03e-3; triangle `beta5`: 3.08e-2, 2.71e-3,
3.78e-4).

`xca_dlr::dmft` compares the DMFT loop itself for the single-band
orders `1..=3` and the two-band orders `1..=2`; the deviations lie within
the convergence of both DMFT solutions (`G` within 4e-8, the self-energy
within 1.5e-7, the hybridization on the Matsubara nodes within 3e-6
relative). Every stored order is also compared by one impurity solve at
the hybridization the reference used for it (`hyb_poles`, `hyb_coefs`
of `sc/m<M>/`): `eta`, the pseudo-particle propagator, the self-energy
and `G` on the imaginary-time nodes, `G` and the hybridization on the
Matsubara nodes, and the observables, to a relative bound of 1e-6. These
deviations are the convergence residual of the reference. For the orders
1 and 2 (`fixed_bath_matches_triqs_xca`), which it converged to at most
6.3e-9: at most 6.8e-9 for the propagators, the self-energy and `G`,
1.1e-8 for `G` on the Matsubara nodes and 2.4e-8 for the observables.
For the two-band order 3 (`dmft_two_band_third_order_matches_triqs_xca`),
converged to 5.1e-10: 5.1e-10 for the pseudo-particle propagator,
6.5e-10 for `G`, 1.8e-15 for the self-energy, and at most 1.9e-9 for `G`
on the Matsubara nodes and the observables.

`xca_dlr::compress` compares the port with the compression benchmarks:
the sample values and the quadrature to 2.7e-16 and 1.4e-16; the
residues fitted on adapol's poles to 1.2e-12, with the errors equal to
seven digits; the AAA step by step (the same support and fitting points
at all 121 steps, the weights up to their sign to 7.9e-8, the residuals
to 9.4e-15 and the poles to 7.9e-8 in the 111 steps that are not
degenerate, and the same cleanup in the failing bath); and the full
compression: 19 baths with the same number of poles and AAA steps as
adapol, poles to 8.7e-9 (4.7e-6 for the spurious third pole of the
dimer), residues to 1.1e-8 and the same passes of the search, while
`two_conv_m2_tight` fails like the reference (4 passes at 6 to 9 steps).
These are not round-off level comparisons: the smallest singular value
of the Loewner matrix is 1e-11 times the largest, so the weights are
determined only to about 1e-6. Ten degenerate steps are listed by the
test and not asserted.

The DMFT loop with the hybridization compressed before every impurity
solve (`dmft_with_compression_matches_triqs_xca`: single band orders
`1..=3`, two band orders `1..=2`) agrees with the reference as the
uncompressed loop does (relative deviations at most 3e-6 and 2.2e-7).
The compression of the final bath reaches the error the reference gets
for that bath (single band 3.38e-10 and 9.84e-11, two band 5.20e-9) and
represents the same function as the bath the reference used (normalized
`L^2` distance at most 1.1e-7, the difference of the two DMFT
trajectories). It takes 214 s in release mode, 168 s of them for the
single-band order 3, where the uncompressed loop takes 31 minutes.

The normalization schemes are compared scheme by scheme with `norm/`:
the iteration counts equal those of the reference and `eta` agrees to 12
digits (the root-finding schemes: `root` on `dimer/beta16`, orders 1-3;
`ode+root` and `odeG+root` on `hubbard/beta50`, orders 1-3); the
propagators agree to the convergence residual of the reference
(7.9e-10 on the dimer). `ode+classic` and `odeG+classic` keep the
integration error of the continuation in `eta` (1.6e-8 on the dimer) and
in the propagators (8.9e-8); their bound is 1e-6. On `hubbard/beta50`
the test also shows what the schemes are for: Halley's method started at
the atomic `eta = 0` fails there (the root is at `eta = 0.70`, `beta eta`
= 35, where the solution of the Dyson equation at `eta = 0` grows by
`exp(27.7)` and is ill-conditioned: `-Tr G(beta)` comes out as -1e12 in
both TRIQS/xca and nQIST), while started from the adiabatic continuation
it converges in two iterations to the root 0.669804915534 that the
reference reaches from the same start. The gapped dimer needs none of
this: all six schemes converge there up to `beta = 8192`.

The one-time correlator of the fundamental operators equals the
single-particle Green's function bit for bit. The spin correlators
`[S_z, S_+](tau) x [S_z, S_-](0)` of the Hubbard atom agree with the
reference to 3.2e-14 (bare, every topology of the orders 1-3) and to
6.3e-10 (self-consistent, relative), and `-C` approaches the exact
`<T O O>` order by order: 9.1e-2, 4.0e-2, 9.8e-3 on the dense grid.

`xca_dlr::analytic` (compiled for the tests only) evaluates every bare
diagram as the exact ordered-time integral of the operator chain in the
eigenbasis of `H_loc`: no DLR nodes, no coefficients, no convolutions. It
reproduces the hand-derived closed forms of the analytic test of TRIQS/xca
(`analytic_diagrams.py`, degenerate model `H_loc = 0`, constant
hybridization) for `n = 1, 2, 3` flavours and orders 1-3, self-energy and
Green's function, to 3.5e-16; the DLR evaluator deviates from those exact
forms by at most 2.4e-10, the first direct measurement of its
discretization error. Topology by topology against the DLR evaluator the
closed form agrees to 2.6e-11 (self-energy) and 1.6e-10 (Green's
function) up to order 5 (248 topologies, `n = 1, 2`) and order 4 on the
dimer, where the closed form also agrees with the stored reference values
of TRIQS/xca to 8.7e-11 while the evaluator agrees with them to 6.7e-16;
on the triangle (a complex Hermitian `H_loc`, complex eigenvectors) to
1.2e-10 up to order 3.

The tests of the highest orders, the normalization schemes, the closed
form at the highest orders and of the DMFT loops, with and without
hybridization compression, are `#[ignore]` and run in release mode:
`cargo test --release --lib xca_dlr -- --ignored --nocapture`, or one
after another with timings through `scripts/xca_dlr_heavy_gates.sh`
(`--list`, `--status`, `--background`, `--frozen`, `<filter>`). The
script lists the ten gates with their run times. The two-band order-3
loop with compression
(`dmft_two_band_third_order_with_compression_matches_triqs_xca`, 11 poles
instead of 30) passes in 7.2 h on a loaded machine (22 iterations,
converged to 6.6e-8, worst relative deviation from the reference 2.3e-7),
where the reference needed 10.4 h.

Size: about 27 MB.
