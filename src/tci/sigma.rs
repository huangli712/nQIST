// Project : nQIST
// File    : src/tci/sigma.rs
// Purpose : the self-energy of the skeleton diagrams of the hybridization
//           expansion on a state of propagators, component by component,
//           in the components nQIST stores.

use std::num::NonZeroUsize;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;

use super::contour::{Branch, Point};
use super::forms::{Chain, FormOptions, Stretch, integrate};
use super::integrand::{
    Coincident, Line, Nested, Reader, Skeleton, State, read_block, read_line, self_energy, step,
};
use super::interp::{Site, Smooth};
use super::options::TciError;
use super::weights::Weights;

/// The self-energy of the hybridization expansion on a state of
/// propagators, in the components nQIST stores.
pub struct Sigma<'a, 'p, 'l> {
    /// The state the chains are read on.
    pub state: &'a State<'p>,
    /// The hybridization lines.
    pub lines: &'a [Line<'l>],
    /// The reader of the lines and the propagators between the grid
    /// points.
    pub reader: Smooth,
    /// The options of the integrals on the unit cube.
    pub options: FormOptions,
    /// The steps of the imaginary and of the real grid.
    pub steps: (f64, f64),
    /// The weights of the rule of the grid, for the stretches it
    /// integrates, without the start-up rows: the window of the solver.
    pub weights: Weights,
    /// The number of steps within which the rule of the grid replaces
    /// the interpolation: within that distance of the start of the real
    /// axis and of the diagonal of the real times, the propagators a
    /// solver stored leave their smooth continuation (its start-up band),
    /// and the interpolation of a cube that reaches into the band is not
    /// accurate.
    pub layer: usize,
}

/// The powers of `i`.
const POWER_OF_I: [Complex; 4] = [
    Complex::new(1.0, 0.0),
    Complex::new(0.0, 1.0),
    Complex::new(-1.0, 0.0),
    Complex::new(0.0, -1.0),
];

/// Why a component is not built at an order.
const BEYOND: &str =
    "the chains of the fourth order and beyond are not built: their factor is not measured";

/// The component that is built, with the factors that turn the chains of
/// every order into what nQIST stores. The chains are read in the
/// primitive convention; the factor of every term was measured against
/// the native and the XCA kernels: a term of a component between real
/// points with `b` vertices on the backward branch and `f` on a forward
/// stretch carries `(-i)^b i^f`, a term of the Matsubara component
/// `1/i`.
#[derive(Clone, Copy)]
enum Stored {
    /// The Matsubara component: every order, the product of the first
    /// included, times `1/i`.
    Matsubara,
    /// The greater component on the forward branch: the product of the
    /// first order as it is; a term of the second order with `f` vertices
    /// on the real stretch times `i^f`.
    Greater,
    /// The left-mixing component: the product of the first order as it
    /// is; a term of the second order with `f` vertices on the real
    /// stretch times `i^f`.
    Left,
    /// The lesser component on the forward branch: the product of the
    /// first order as it is; a term of the second order with `b` vertices
    /// on the backward branch and `f` on the forward stretch times
    /// `(-i)^b i^f`.
    Lesser,
}

impl Stored {
    /// Whether the chains up to the order `order` are built into the
    /// component.
    fn check(self, order: NonZeroUsize) -> Result<(), TciError> {
        for level in 2..=order.get() {
            self.factor(level, 0, 0)?;
        }
        Ok(())
    }

    /// The factor of the product of the first order.
    fn first(self) -> Complex {
        match self {
            Stored::Matsubara => POWER_OF_I[3],
            _ => POWER_OF_I[0],
        }
    }

    /// The factor of the chains of the order `level`, from the second on,
    /// with `backward` vertices on the backward branch and `forward` on
    /// the forward stretch.
    fn factor(self, level: usize, backward: usize, forward: usize) -> Result<Complex, TciError> {
        match (self, level) {
            (Stored::Matsubara, 2..=3) => Ok(POWER_OF_I[3]),
            (Stored::Greater | Stored::Left, 2..=3) => Ok(POWER_OF_I[forward % 4]),
            (Stored::Lesser, 2..=3) => Ok(POWER_OF_I[(forward + 3 * backward) % 4]),
            _ => Err(TciError::BadOptions(BEYOND)),
        }
    }
}

/// A stretch of the grid an inner vertex of a chain runs in. A vertex
/// runs from the vertex before it up to `hi`, the first one of the
/// stretch from `lo`; with `down` it runs from `lo` up to the vertex
/// before it instead: the backward branch runs against the times.
#[derive(Clone, Copy)]
struct Run {
    branch: Branch,
    lo: usize,
    hi: usize,
    down: bool,
}

/// Adds the elements of `value`, times `scale`, to those of `data`.
fn accumulate(data: &mut [Complex], value: &[Complex], scale: Complex) {
    for (entry, element) in data.iter_mut().zip(value) {
        *entry += *element * scale;
    }
}

/// The ways `count` vertices in a row lie on `segments` stretches along
/// the contour: a non-decreasing choice of a stretch for every vertex,
/// given as the numbers of the stretches.
fn placements(count: usize, segments: usize) -> Vec<Vec<usize>> {
    let mut ways = vec![Vec::new()];
    for _ in 0..count {
        ways = ways
            .iter()
            .flat_map(|way| {
                (way.last().copied().unwrap_or(0)..segments).map(move |k| {
                    let mut next = way.clone();
                    next.push(k);
                    next
                })
            })
            .collect();
    }
    ways
}

/// The ways the inner vertices of a chain from the imaginary point `m`
/// to the forward point `n` can share the two stretches: `a` of them on
/// the imaginary stretch up to `end`, the others on the real stretch
/// from the origin, each way with the scale of its measure in the units
/// of the two grids. A stretch without length takes no vertex.
fn shares(inner: usize, m: usize, end: usize, n: usize, steps: (f64, f64)) -> Vec<(usize, f64)> {
    (0..=inner)
        .filter(|&a| (a == 0 || m < end) && (inner - a == 0 || n > 0))
        .map(|a| (a, steps.0.powi(a as i32) * steps.1.powi((inner - a) as i32)))
        .collect()
}

/// A site of the contour.
fn site(branch: Branch, time: f64) -> Site {
    Site { branch, time }
}

/// A point of the imaginary axis.
fn point(index: usize) -> Point {
    Point {
        branch: Branch::Imaginary,
        index,
    }
}

/// A point of the forward branch.
fn forward_point(index: usize) -> Point {
    Point {
        branch: Branch::Forward,
        index,
    }
}

/// Whether the vertex `pa` of a chain read at the sites `z` through
/// `smooth` comes after the vertex `pb`, as the nested sums of the rule of
/// the grid order them: on the contour when the two differ; at one point
/// of the real axis, for the chain that runs against the contour
/// ([`Coincident::Earlier`]), the vertices named on the backward branch
/// after the ones named on the forward branch and then in the order of
/// the positions, the start of the chain the latest of the forward
/// branch; in the order of the positions for any other pair at one point.
fn pair_later_at(
    latest_start: bool,
    smooth: &Smooth,
    z: &[(Site, u8)],
    pa: usize,
    pb: usize,
) -> bool {
    let (a, b) = (z[pa].0, z[pb].0);
    if !smooth.same(a, b) {
        return smooth.later(a, b);
    }
    if !latest_start || a.branch == Branch::Imaginary || b.branch == Branch::Imaginary {
        return pa > pb;
    }
    let key = |p: usize| {
        let position = if p == 0 { usize::MAX } else { p };
        (u8::from(z[p].0.branch == Branch::Backward), position)
    };
    key(pa) > key(pb)
}

impl Sigma<'_, '_, '_> {
    /// The chains of the order `order` that end in the sector `out`.
    fn chains(&self, out: usize, order: usize) -> Vec<Skeleton<'_>> {
        self_energy(self.state.hs, self.lines, order)
            .into_iter()
            .filter(|skeleton| skeleton.out == out)
            .collect()
    }

    /// The product of the chains at the two ends of the chain, two
    /// vertices at one point read with the order `tie`, times `factor`,
    /// added to the elements of `data`.
    fn product(
        &self,
        chains: &[Skeleton<'_>],
        ends: &[Point; 2],
        tie: Coincident,
        factor: Complex,
        data: &mut [Complex],
    ) {
        for skeleton in chains {
            let value = skeleton.value(self.state, ends, tie);
            accumulate(data, value.raw(), factor);
        }
    }

    /// The chains of the orders `1..=order` that end in the sector `out`,
    /// between the two ends `ends`: the product of the first order there,
    /// two vertices at one point read with the order `tie`, and, for the
    /// other orders, the sum over what `cubes` gives of the integral on
    /// each cube, with `forward` of its vertices on the real stretch,
    /// times its measure and its factor of the component `stored`. The
    /// factor of the third order on the real times was measured on the
    /// unit cube against the XCA engine too, at the price of seconds to
    /// minutes per entry in a release build.
    fn between(
        &self,
        out: usize,
        order: NonZeroUsize,
        ends: &[Point; 2],
        tie: Coincident,
        stored: Stored,
        cubes: &dyn Fn(usize) -> Vec<(Chain, f64, usize, usize)>,
    ) -> Result<DenseMat, TciError> {
        let dim = self.state.hs.sectors[out].dim;
        let mut data = vec![Complex::ZERO; dim * dim];
        for level in 1..=order.get() {
            let chains = self.chains(out, level);
            if chains.is_empty() {
                continue;
            }
            let inner = 2 * level - 2;
            if inner == 0 {
                self.product(&chains, ends, tie, stored.first(), &mut data);
                continue;
            }
            for (chain, measure, backward, forward) in cubes(inner) {
                let scale = stored.factor(level, backward, forward)? * Complex::new(measure, 0.0);
                for (k, entry) in data.iter_mut().enumerate() {
                    let (row, col) = (k / dim, k % dim);
                    // Two vertices at one point are read in the order of
                    // the chain, with the contour.
                    let integrand = |sites: &[Site]| -> Complex {
                        chains
                            .iter()
                            .map(|skeleton| {
                                skeleton
                                    .read(self.state, &self.reader, sites, Coincident::Later)
                                    .get(row, col)
                            })
                            .fold(Complex::ZERO, |sum, value| sum + value)
                    };
                    if let Some(integral) = integrate(&chain, &integrand, &self.options)? {
                        *entry += integral.value * scale;
                    }
                }
            }
        }
        Ok(DenseMat::from_vec(dim, dim, data))
    }

    /// The same chains by the rule of the grid alone: the product of the
    /// first order and, for the other orders, the sum over what `runs`
    /// gives of the nested Gregory integral over the vertices running in
    /// their stretches, with `backward` of them on the backward branch
    /// and `forward` on the forward stretch, times its measure and its
    /// factor of the component `stored`. The third order is taken over
    /// the stretches by the program along the chain ([`Self::program`]).
    fn on_the_grid(
        &self,
        out: usize,
        order: NonZeroUsize,
        ends: &[Point; 2],
        tie: Coincident,
        stored: Stored,
        runs: &dyn Fn(usize) -> Vec<(Vec<Run>, f64, usize, usize)>,
    ) -> Result<DenseMat, TciError> {
        let dim = self.state.hs.sectors[out].dim;
        let mut data = vec![Complex::ZERO; dim * dim];
        for level in 1..=order.get() {
            let chains = self.chains(out, level);
            if chains.is_empty() {
                continue;
            }
            let inner = 2 * level - 2;
            if inner == 0 {
                self.product(&chains, ends, tie, stored.first(), &mut data);
                continue;
            }
            if level == 3 {
                // The third order by the program along the chain, over the
                // intervals shorter than the window by subdivisions with
                // the interpolation of the window.
                self.third_order(&chains, ends, tie, stored, runs, &self.weights, &mut data)?;
                continue;
            }
            let held: Vec<&Skeleton<'_>> = chains.iter().collect();
            let mut nested = Nested::new(self.state, &held).in_order(tie);
            for (stretch, measure, backward, forward) in runs(inner) {
                let value = self.grid(&mut nested, ends, &stretch, dim * dim);
                accumulate(
                    &mut data,
                    &value,
                    stored.factor(level, backward, forward)? * Complex::new(measure, 0.0),
                );
            }
        }
        Ok(DenseMat::from_vec(dim, dim, data))
    }

    /// Adds to `data` the third order of the chains `chains` between the
    /// two ends `ends` along the stretches `runs` returns, by the program
    /// along the chain and the factor of the component `stored`.
    fn third_order(
        &self,
        chains: &[Skeleton<'_>],
        ends: &[Point; 2],
        tie: Coincident,
        stored: Stored,
        runs: &dyn Fn(usize) -> Vec<(Vec<Run>, f64, usize, usize)>,
        weights: &Weights,
        data: &mut [Complex],
    ) -> Result<(), TciError> {
        let most = if self.state.path.nt() == 0 {
            self.state.path.ntau()
        } else {
            self.state.path.nt().min(self.state.path.ntau())
        };
        let degree = weights.window().min(most).max(1);
        let smooth = Smooth::new(self.state.path, degree);
        let ends_sites = [
            site(ends[0].branch, ends[0].index as f64),
            site(ends[1].branch, ends[1].index as f64),
        ];
        for (stretch, measure, backward, forward) in runs(4) {
            let mut value = vec![Complex::ZERO; data.len()];
            self.program(
                chains,
                &ends_sites,
                &stretch,
                tie,
                &smooth,
                weights,
                &mut value,
            );
            accumulate(
                data,
                &value,
                stored.factor(3, backward, forward)? * Complex::new(measure, 0.0),
            );
        }
        Ok(())
    }

    /// Adds to `data` the third order of the chains `chains` between the
    /// two ends `ends` along the stretches `runs`, in the units of the
    /// grid, by a program along the chain: the sums over the inner
    /// vertices accumulated in the order of the chain, the places the
    /// chords still need carried in the state. Over an interval of the
    /// grid shorter than the window (or one off the grid) a vertex runs
    /// over `window` sub-intervals with the row of the window, the lines
    /// between read through the interpolation of the window (`smooth`);
    /// over a longer interval it runs over the nodes of the grid.
    #[allow(clippy::too_many_arguments)]
    fn program(
        &self,
        chains: &[Skeleton<'_>],
        ends: &[Site; 2],
        runs: &[Run],
        tie: Coincident,
        smooth: &Smooth,
        weights: &Weights,
        data: &mut [Complex],
    ) {
        use std::collections::HashMap;
        let hs = self.state.hs;
        let dim_out = hs.sectors[chains[0].out].dim;
        let latest_start = tie == Coincident::Earlier;
        let n = runs.len();
        let count = n + 2;
        let bits = |x: f64| if x == 0.0 { 0u64 } else { x.to_bits() };
        let mut points: Vec<(f64, f64)> = Vec::new();
        let mut block: Vec<Complex> = Vec::new();
        let mut stage: Vec<Complex> = Vec::new();
        let mut scratch: Vec<Complex> = Vec::new();
        for chain in chains {
            assert_eq!(chain.ops.len(), count, "a vertex for every op");
            assert_eq!(
                chain.gs.len(),
                count - 1,
                "a propagator for every op after the first"
            );
            // The level at which every chord is read.
            let settled: Vec<usize> = chain
                .lines
                .iter()
                .map(|chord| {
                    let (first, last) =
                        (chord.comes.min(chord.leaves), chord.comes.max(chord.leaves));
                    if last < count - 1 { last } else { first }
                })
                .collect();
            let mut z: Vec<(Site, u8)> = vec![(ends[0], 0); count];
            z[count - 1] = (ends[1], (count - 1) as u8);
            // The operator of the start and the chords read there already.
            let mut initial = chain.ops[0].raw().to_vec();
            for (i, chord) in chain.lines.iter().enumerate() {
                if settled[i] == 0 {
                    let later = pair_later_at(latest_start, smooth, &z, chord.comes, chord.leaves);
                    let bath = read_line(
                        smooth,
                        chord.line.bath,
                        z[chord.comes].0,
                        z[chord.leaves].0,
                        later,
                    );
                    for entry in initial.iter_mut() {
                        *entry *= bath;
                    }
                }
            }
            let mut keep_prev: Vec<usize> = Vec::new();
            let mut table: HashMap<(u64, u64), Vec<Complex>> = HashMap::new();
            table.insert((0, 0), initial);
            for k in 1..=n {
                let run = runs[k - 1];
                let length = (run.hi - run.lo) as f64;
                let mut keep: Vec<usize> = (1..k)
                    .filter(|&a| {
                        chain.lines.iter().enumerate().any(|(i, chord)| {
                            let (first, last) =
                                (chord.comes.min(chord.leaves), chord.comes.max(chord.leaves));
                            settled[i] > k && first == a && last < count - 1
                        })
                    })
                    .collect();
                keep.push(k);
                assert!(keep.len() <= 2, "two places at most");
                let dim = hs.sectors[chain.gs[k - 1]].dim;
                let mut next: HashMap<(u64, u64), Vec<Complex>> = HashMap::new();
                for (key, value) in table.iter() {
                    let mut old = [0.0f64; 2];
                    for (i, &a) in keep_prev.iter().enumerate() {
                        let x = f64::from_bits(if i == 0 { key.0 } else { key.1 });
                        old[i] = x;
                        let leg = runs[a - 1];
                        z[a] = (site(leg.branch, leg.lo as f64 + x), a as u8);
                    }
                    let previous = if k > 1 && runs[k - 2].branch == run.branch {
                        let i = keep_prev
                            .iter()
                            .position(|&y| y == k - 1)
                            .expect("the vertex before is kept");
                        old[i]
                    } else {
                        0.0
                    };
                    let (from, stop) = if run.down {
                        (0.0, previous)
                    } else {
                        (previous, length)
                    };
                    weights.nodes(&mut points, stop, from);
                    for &(r, weight) in points.iter() {
                        z[k] = (site(run.branch, run.lo as f64 + r), k as u8);
                        let later = pair_later_at(latest_start, smooth, &z, k, k - 1);
                        read_block(
                            smooth,
                            self.state.propagators[chain.gs[k - 1]],
                            dim,
                            z[k].0,
                            z[k - 1].0,
                            later,
                            &mut block,
                        );
                        let mut scalar = Complex::new(weight, 0.0);
                        for (i, chord) in chain.lines.iter().enumerate() {
                            if settled[i] == k {
                                let later = pair_later_at(
                                    latest_start,
                                    smooth,
                                    &z,
                                    chord.comes,
                                    chord.leaves,
                                );
                                scalar *= read_line(
                                    smooth,
                                    chord.line.bath,
                                    z[chord.comes].0,
                                    z[chord.leaves].0,
                                    later,
                                );
                            }
                        }
                        step(
                            &mut stage,
                            value,
                            &block,
                            dim,
                            &chain.ops[k],
                            dim_out,
                            &mut scratch,
                        );
                        let mut new_key = (0u64, 0u64);
                        for (i, &a) in keep.iter().enumerate() {
                            let x = if a == k {
                                r
                            } else {
                                old[keep_prev
                                    .iter()
                                    .position(|&y| y == a)
                                    .expect("a kept vertex was kept before")]
                            };
                            if i == 0 {
                                new_key.0 = bits(x);
                            } else {
                                new_key.1 = bits(x);
                            }
                        }
                        let entry = next
                            .entry(new_key)
                            .or_insert_with(|| vec![Complex::ZERO; stage.len()]);
                        for (at, source) in entry.iter_mut().zip(stage.iter()) {
                            *at += *source * scalar;
                        }
                    }
                }
                keep_prev = keep;
                table = next;
            }
            // The end of the chain.
            for (key, value) in table.iter() {
                let x = f64::from_bits(key.0);
                let last = runs[n - 1];
                z[n] = (site(last.branch, last.lo as f64 + x), n as u8);
                let later = pair_later_at(latest_start, smooth, &z, n + 1, n);
                let dim = hs.sectors[chain.gs[n]].dim;
                read_block(
                    smooth,
                    self.state.propagators[chain.gs[n]],
                    dim,
                    z[n + 1].0,
                    z[n].0,
                    later,
                    &mut block,
                );
                step(
                    &mut stage,
                    value,
                    &block,
                    dim,
                    &chain.ops[n + 1],
                    dim_out,
                    &mut scratch,
                );
                for (at, source) in data.iter_mut().zip(stage.iter()) {
                    *at += *source * chain.prefactor;
                }
            }
        }
    }

    /// The nested Gregory integral of the chains between the two ends
    /// `ends`, every inner vertex running in its stretch: the vertex of
    /// the level `level` runs in `runs[level - 1]`, from the vertex before
    /// it to the end of the stretch. An interval without length
    /// contributes nothing. The work behind the vertex of every level is
    /// kept in `nested` from one point to the next.
    fn grid(
        &self,
        nested: &mut Nested<'_, '_>,
        ends: &[Point; 2],
        runs: &[Run],
        size: usize,
    ) -> Vec<Complex> {
        let mut z = vec![ends[0]; runs.len() + 2];
        z[runs.len() + 1] = ends[1];
        // The sum of every level.
        let mut buffers: Vec<Vec<Complex>> = (0..=runs.len())
            .map(|_| vec![Complex::ZERO; size])
            .collect();
        nested.enter(0, &z);
        self.run_level(nested, &mut z, runs, 1, runs[0].lo, &mut buffers);
        std::mem::take(&mut buffers[0])
    }

    /// One level of [`Self::grid`]: the vertex `level` runs in its
    /// stretch from `previous`, the vertex before it; its sum lands in
    /// the first of `buffers`, the sums of the levels within in the ones
    /// after.
    fn run_level(
        &self,
        nested: &mut Nested<'_, '_>,
        z: &mut [Point],
        runs: &[Run],
        level: usize,
        previous: usize,
        buffers: &mut [Vec<Complex>],
    ) {
        let (here, deeper) = buffers.split_at_mut(1);
        if level + 1 == z.len() {
            nested.point(z, &mut here[0]);
            return;
        }
        let total = &mut here[0];
        total.fill(Complex::ZERO);
        let run = &runs[level - 1];
        // The interval the vertex runs in: from the vertex before it up to
        // the end of the stretch, or from the start of the stretch up to
        // the vertex before it when the stretch runs down.
        let (start, stop) = if run.down {
            (run.lo, previous)
        } else {
            (previous, run.hi)
        };
        if start == stop {
            return;
        }
        for x in start..=stop {
            z[level] = Point {
                branch: run.branch,
                index: x,
            };
            // The first vertex of a stretch starts from the start of the
            // stretch.
            let next = runs.get(level).map_or(x, |next| {
                if next.branch == run.branch {
                    x
                } else {
                    next.lo
                }
            });
            nested.enter(level, z);
            self.run_level(nested, z, runs, level + 1, next, deeper);
            accumulate(
                total,
                &deeper[0],
                Complex::new(self.weights.at(stop - start, x - start), 0.0),
            );
        }
    }

    /// The Matsubara component of the self-energy of the sector `out` at
    /// the point `m` of the imaginary axis, as nQIST stores it, summed
    /// over the orders `1..=order`: the chains from the origin to `I(m)`,
    /// the product of the first order and the integrals of the others on
    /// the ordered simplex between the two points, every order times
    /// `1/i`. The second order keeps the integral on the unit cube; the
    /// third order runs along the chain over the nodes of the grid, over
    /// an interval shorter than the window subdivided into five
    /// sub-intervals, with the weights of the window five.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order, and the errors of
    /// the integrals of the orders from the second on.
    pub fn matsubara(
        &self,
        out: usize,
        order: NonZeroUsize,
        m: usize,
    ) -> Result<DenseMat, TciError> {
        Stored::Matsubara.check(order)?;
        let ends = [point(0), point(m)];
        let dtau = self.steps.0;
        // Without a stretch there is no simplex to integrate on.
        let cubes = |inner: usize| {
            if m == 0 {
                Vec::new()
            } else {
                vec![(
                    Chain::along(Stretch::new(Branch::Imaginary, 0.0, m as f64), inner),
                    dtau.powi(inner as i32),
                    0,
                    0,
                )]
            }
        };
        if order.get() == 3 {
            // The first two orders keep the integrals on the unit cube; the
            // third runs along the chain over the grid nodes, subdividing an
            // interval shorter than the window five.
            let dim = self.state.hs.sectors[out].dim;
            let two = NonZeroUsize::new(2).unwrap();
            let lower = self.between(
                out,
                two,
                &ends,
                Coincident::Later,
                Stored::Matsubara,
                &cubes,
            )?;
            let mut data = lower.raw().to_vec();
            let chains = self.chains(out, 3);
            if !chains.is_empty() {
                let runs = |inner: usize| {
                    if m == 0 {
                        Vec::new()
                    } else {
                        vec![(
                            vec![
                                Run {
                                    branch: Branch::Imaginary,
                                    lo: 0,
                                    hi: m,
                                    down: false,
                                };
                                inner
                            ],
                            dtau.powi(inner as i32),
                            0,
                            0,
                        )]
                    }
                };
                let fast_weights =
                    Weights::new(5, self.state.path.nt().max(self.state.path.ntau()));
                self.third_order(
                    &chains,
                    &ends,
                    Coincident::Later,
                    Stored::Matsubara,
                    &runs,
                    &fast_weights,
                    &mut data,
                )?;
            }
            return Ok(DenseMat::from_vec(dim, dim, data));
        }
        self.between(
            out,
            order,
            &ends,
            Coincident::Later,
            Stored::Matsubara,
            &cubes,
        )
    }

    /// The greater component of the self-energy of the sector `out`
    /// between the forward steps `j <= n`, as nQIST stores it, summed
    /// over the orders `1..=order`: the chains from `F(j)` to `F(n)`
    /// along the contour; the chains of the second order enter with a
    /// minus sign. From the second order on, a stretch within `layer`
    /// steps is integrated by the rule of the grid and a longer one on
    /// the unit cube.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order, and the errors of
    /// the integrals.
    pub fn greater(
        &self,
        out: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
    ) -> Result<DenseMat, TciError> {
        Stored::Greater.check(order)?;
        let ends = [forward_point(j), forward_point(n)];
        let step = self.steps.1;
        if n.saturating_sub(j) <= self.layer {
            let runs = |inner: usize| {
                vec![(
                    vec![
                        Run {
                            branch: Branch::Forward,
                            lo: j,
                            hi: n,
                            down: false,
                        };
                        inner
                    ],
                    step.powi(inner as i32),
                    0,
                    inner,
                )]
            };
            return self.on_the_grid(out, order, &ends, Coincident::Later, Stored::Greater, &runs);
        }
        let stretch = Stretch::new(Branch::Forward, j as f64, n as f64);
        self.between(
            out,
            order,
            &ends,
            Coincident::Later,
            Stored::Greater,
            &|inner| {
                vec![(
                    Chain::along(stretch, inner),
                    step.powi(inner as i32),
                    0,
                    inner,
                )]
            },
        )
    }

    /// The lesser component of the self-energy of the sector `out`
    /// between the forward steps `j <= n`, as nQIST stores it, summed
    /// over the orders `1..=order`: the product of the first order, the
    /// chain read against the contour; from the second order on the chain
    /// the long way round the contour, from `F(n)` through the backward
    /// branch, the imaginary axis and the forward stretch up to `F(j)`,
    /// with the inner vertices on either stretch, and a term with `b`
    /// vertices on the backward branch and `f` on the forward stretch
    /// times `(-i)^b i^f`. The rule of the grid integrates it.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order.
    pub fn lesser(
        &self,
        out: usize,
        order: NonZeroUsize,
        n: usize,
        j: usize,
    ) -> Result<DenseMat, TciError> {
        Stored::Lesser.check(order)?;
        // The chain starts at `F(n)` and ends at `F(j)`, the long way
        // round: the backward branch, the imaginary axis, the forward
        // stretch. Two vertices at one point take the order of the lesser
        // component.
        let ends = [forward_point(n), forward_point(j)];
        let end = self.state.path.ntau();
        let steps = self.steps;
        let runs = |inner: usize| {
            placements(inner, 3)
                .into_iter()
                .map(|way| {
                    let mut stretch = Vec::with_capacity(inner);
                    let (mut measure, mut backward, mut forward) = (1.0, 0, 0);
                    for (k, segment) in way.into_iter().enumerate() {
                        // The first vertex on the backward branch lies
                        // anywhere up to `n`, a later one below the vertex
                        // before it.
                        let run = match segment {
                            0 => Run {
                                branch: Branch::Backward,
                                lo: 0,
                                hi: n,
                                down: k > 0,
                            },
                            1 => Run {
                                branch: Branch::Imaginary,
                                lo: 0,
                                hi: end,
                                down: false,
                            },
                            _ => Run {
                                branch: Branch::Forward,
                                lo: 0,
                                hi: j,
                                down: false,
                            },
                        };
                        measure *= if run.branch.is_real() {
                            steps.1
                        } else {
                            steps.0
                        };
                        if run.branch == Branch::Backward {
                            backward += 1;
                        }
                        if run.branch == Branch::Forward {
                            forward += 1;
                        }
                        stretch.push(run);
                    }
                    (stretch, measure, backward, forward)
                })
                .collect()
        };
        self.on_the_grid(
            out,
            order,
            &ends,
            Coincident::Earlier,
            Stored::Lesser,
            &runs,
        )
    }

    /// The left-mixing component of the self-energy of the sector `out`
    /// between the forward step `n` and the imaginary point `m`, as nQIST
    /// stores it, summed over the orders `1..=order`: the chains from
    /// `I(m)` to `F(n)`. From the second order on, the inner vertices lie
    /// on the imaginary stretch up to the end of the axis or on the real
    /// stretch from the origin, and a term with `f` vertices on the real
    /// stretch enters times `i^f`; within `layer` steps of the origin the
    /// rule of the grid integrates them and further on the unit cube.
    ///
    /// # Errors
    ///
    /// [`TciError::BadOptions`] beyond the third order, and the errors of
    /// the integrals.
    pub fn left(
        &self,
        out: usize,
        order: NonZeroUsize,
        n: usize,
        m: usize,
    ) -> Result<DenseMat, TciError> {
        Stored::Left.check(order)?;
        let ends = [point(m), forward_point(n)];
        // Two vertices at the point the two branches share take the order
        // of the left-mixing component.
        let end = self.state.path.ntau();
        let steps = self.steps;
        if n <= self.layer {
            let runs = |inner: usize| {
                shares(inner, m, end, n, steps)
                    .into_iter()
                    .map(|(a, measure)| {
                        let mut runs = vec![
                            Run {
                                branch: Branch::Imaginary,
                                lo: m,
                                hi: end,
                                down: false,
                            };
                            a
                        ];
                        runs.extend(vec![
                            Run {
                                branch: Branch::Forward,
                                lo: 0,
                                hi: n,
                                down: false,
                            };
                            inner - a
                        ]);
                        (runs, measure, 0, inner - a)
                    })
                    .collect()
            };
            return self.on_the_grid(out, order, &ends, Coincident::Earlier, Stored::Left, &runs);
        }
        self.between(
            out,
            order,
            &ends,
            Coincident::Earlier,
            Stored::Left,
            &|inner| {
                shares(inner, m, end, n, steps)
                    .into_iter()
                    .map(|(a, measure)| {
                        let first = (a, Stretch::new(Branch::Imaginary, m as f64, end as f64));
                        let second = (inner - a, Stretch::new(Branch::Forward, 0.0, n as f64));
                        let chain = Chain::across(
                            site(Branch::Imaginary, m as f64),
                            first,
                            second,
                            site(Branch::Forward, n as f64),
                        );
                        (chain, measure, 0, inner - a)
                    })
                    .collect()
            },
        )
    }
}
