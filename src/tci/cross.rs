// Project : nQIST
// File    : src/tci/cross.rs
// Purpose : the partial rank-revealing LU decomposition of a matrix and
//           the block rook search for its pivots, the two matrix tools
//           of the tensor cross interpolation (sections 3.3 and 4.3.4 of
//           Núñez Fernández et al., arXiv:2407.02454).

use super::lu::Lu;
use super::rng::Rng;
use super::value::Value;

/// The numbers of rows and columns of a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub cols: usize,
}

/// When a decomposition stops: at the tolerance on the largest element
/// left in the Schur complement, or at a rank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    pub tolerance: f64,
    pub max_rank: usize,
}

/// A partial rank-revealing LU decomposition `a ≈ l d u` of a matrix.
#[derive(Clone, Debug)]
pub struct PrrLu<T> {
    /// The pivot rows, in the order the pivots were chosen.
    pub rows: Vec<usize>,
    /// The pivot columns, in the same order.
    pub cols: Vec<usize>,
    /// `l`, `nrows × rank` row-major: unit lower trapezoidal once the
    /// pivot rows come first.
    pub l: Vec<T>,
    /// `d`: the pivots.
    pub d: Vec<T>,
    /// `u`, `rank × ncols` row-major: unit upper trapezoidal once the
    /// pivot columns come first.
    pub u: Vec<T>,
    /// The largest element left in the Schur complement, the error of
    /// `l d u` as an approximation of `a`.
    pub error: f64,
    /// Whether the decomposition stopped because no element was left, so
    /// that `error` does not bound the error outside the matrix read.
    pub exhausted: bool,
}

impl<T> PrrLu<T> {
    /// The number of pivots.
    pub fn rank(&self) -> usize {
        self.d.len()
    }
}

/// The decomposition of the `shape` matrix `a` (row-major) by Gaussian
/// elimination with complete pivoting, stopped by `limits`. A nonzero
/// matrix always gets its largest element as a first pivot, the zero
/// matrix none.
pub fn prr_lu<T: Value>(a: &[T], shape: Shape, limits: Limits) -> PrrLu<T> {
    let (m, n) = (shape.rows, shape.cols);
    debug_assert_eq!(
        a.len(),
        m * n,
        "prr_lu: the data does not have the stated shape"
    );
    let mut s = a.to_vec();
    let (mut live_row, mut live_col) = (vec![true; m], vec![true; n]);
    let mut lcols: Vec<Vec<T>> = Vec::new();
    let mut out = PrrLu {
        rows: Vec::new(),
        cols: Vec::new(),
        l: Vec::new(),
        d: Vec::new(),
        u: Vec::new(),
        error: 0.0,
        exhausted: false,
    };
    loop {
        // the largest live element
        let mut best: Option<(usize, usize, f64)> = None;
        for i in 0..m {
            if live_row[i] {
                for j in 0..n {
                    if live_col[j] {
                        let magnitude = s[i * n + j].magnitude();
                        if best.is_none_or(|(_, _, m)| magnitude > m) {
                            best = Some((i, j, magnitude));
                        }
                    }
                }
            }
        }
        let Some((p, q, magnitude)) = best else {
            out.exhausted = true;
            break;
        };
        if magnitude == 0.0 {
            // every live element vanishes: nothing is left to factor
            break;
        }
        if (!out.d.is_empty() && magnitude <= limits.tolerance) || out.rank() == limits.max_rank {
            out.error = magnitude;
            break;
        }
        let pivot = s[p * n + q];
        // the factors of this step: the pivot row over the pivot and the
        // pivot column over the pivot, zero outside the live rows and
        // columns
        let mut urow = vec![T::zero(); n];
        let mut lcol = vec![T::zero(); m];
        for j in 0..n {
            if live_col[j] {
                urow[j] = s[p * n + j].over(pivot);
            }
        }
        for i in 0..m {
            if live_row[i] {
                lcol[i] = s[i * n + q].over(pivot);
            }
        }
        // the elimination on the live submatrix
        for i in 0..m {
            if !live_row[i] || i == p {
                continue;
            }
            let f = s[i * n + q];
            if f.magnitude() == 0.0 {
                continue;
            }
            for j in 0..n {
                if live_col[j] && j != q {
                    s[i * n + j] = s[i * n + j].minus(f.times(urow[j]));
                }
            }
        }
        live_row[p] = false;
        live_col[q] = false;
        out.rows.push(p);
        out.cols.push(q);
        out.d.push(pivot);
        lcols.push(lcol);
        out.u.extend(urow);
    }
    // the columns of `l`, stored one by one, become its rows
    let rank = out.rank();
    out.l = Vec::with_capacity(m * rank);
    for i in 0..m {
        for column in &lcols {
            out.l.push(column[i]);
        }
    }
    out
}

/// The block rook search of one matrix: its shape, when the pivots
/// are enough, and how many rounds of rook moves are allowed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slice {
    pub shape: Shape,
    pub limits: Limits,
    pub sweeps: usize,
}

/// The pivots a search found: `rows` and `cols` of equal length, and
/// the error estimate, infinite when the search could not bound it.
#[derive(Clone, Debug)]
pub struct Found {
    pub rows: Vec<usize>,
    pub cols: Vec<usize>,
    pub error: f64,
}

/// The block rook search for the pivots of the `slice` matrix, read
/// through `entry(i, j)`, starting from the pivots `start` (algorithm 1
/// of the paper). A round reads every row on the pivot columns and as
/// many random ones, then every column on the new pivot rows; the search
/// settles when the rank stops changing and the residual on the random
/// columns is below the tolerance. A search that spends all `sweeps`
/// rounds without settling still moved its pivots and reports an infinite
/// error; from a single pivot the rank at most doubles in a round, so a
/// search needs about `log2(rank) + 2` rounds. It reads
/// `O(sweeps × rank × (rows + cols))` entries instead of all of them. The
/// random columns come from `rng`.
pub fn block_rook<T: Value>(
    slice: Slice,
    entry: &mut dyn FnMut(usize, usize) -> T,
    start: (&[usize], &[usize]),
    rng: &mut Rng,
) -> Found {
    let (m, n) = (slice.shape.rows, slice.shape.cols);
    let mut found = first_pivots(slice.shape, entry, start, rng);
    // Whether the rounds read every column: they turn to it once the
    // pivot columns and the random ones beside them vanish with every
    // row, and do not give the pivots up before the others are read.
    let mut every = false;
    for _ in 0..slice.sweeps {
        // every row against the pivot columns and as many random ones
        let room = n.saturating_sub(found.cols.len());
        let extra = if every {
            room
        } else {
            found.cols.len().min(room)
        };
        let candidates: Vec<usize> = found
            .cols
            .iter()
            .copied()
            .chain(rng.sample(n, extra, &found.cols))
            .collect();
        let odd = read(m, candidates.len(), slice.limits, &mut |i, c| {
            entry(i, candidates[c])
        });
        if odd.rows.is_empty() && !every && extra < room {
            every = true;
            continue;
        }
        let bounded = !odd.exhausted;
        let odd = Found {
            rows: odd.rows,
            cols: odd.cols.iter().map(|&c| candidates[c]).collect(),
            error: if bounded { odd.error } else { f64::INFINITY },
        };
        // every column against the new pivot rows
        let even = read(odd.rows.len(), n, slice.limits, &mut |r, j| {
            entry(odd.rows[r], j)
        });
        let settled =
            bounded && odd.error <= slice.limits.tolerance && even.rows.len() == found.rows.len();
        found = Found {
            rows: even.rows.iter().map(|&r| odd.rows[r]).collect(),
            cols: even.cols,
            error: odd.error,
        };
        if settled {
            return found;
        }
    }
    // the rounds ran out while the pivots still moved: no error is bounded
    found.error = f64::INFINITY;
    found
}

/// The pivots to start from: `start` when it is a pair of equal lists,
/// otherwise the largest entry of a random column. A slice without a row
/// or a column has no pivots and no bound on its error.
fn first_pivots<T: Value>(
    shape: Shape,
    entry: &mut dyn FnMut(usize, usize) -> T,
    start: (&[usize], &[usize]),
    rng: &mut Rng,
) -> Found {
    if !start.0.is_empty() && start.0.len() == start.1.len() {
        return Found {
            rows: start.0.to_vec(),
            cols: start.1.to_vec(),
            error: 0.0,
        };
    }
    if shape.rows == 0 || shape.cols == 0 {
        return Found {
            rows: Vec::new(),
            cols: Vec::new(),
            error: f64::INFINITY,
        };
    }
    let c = rng.below(shape.cols);
    let mut best = (0usize, T::zero());
    for i in 0..shape.rows {
        let v = entry(i, c);
        if v.magnitude() > best.1.magnitude() {
            best = (i, v);
        }
    }
    Found {
        rows: vec![best.0],
        cols: vec![c],
        error: 0.0,
    }
}

/// The decomposition of the `nrows × ncols` block read through `entry`.
fn read<T: Value>(
    nrows: usize,
    ncols: usize,
    limits: Limits,
    entry: &mut dyn FnMut(usize, usize) -> T,
) -> PrrLu<T> {
    let mut b = vec![T::zero(); nrows * ncols];
    for i in 0..nrows {
        for j in 0..ncols {
            b[i * ncols + j] = entry(i, j);
        }
    }
    prr_lu(
        &b,
        Shape {
            rows: nrows,
            cols: ncols,
        },
        limits,
    )
}

/// The largest deviation of the cross form `c p⁻¹ r` from the `shape`
/// matrix `a` (row-major), where `c` are its pivot columns, `r` its
/// pivot rows and `p` their intersection; `None` when `p` is singular.
pub fn cross_residual<T: Value>(
    a: &[T],
    shape: Shape,
    rows: &[usize],
    cols: &[usize],
) -> Option<f64> {
    let (m, n, k) = (shape.rows, shape.cols, rows.len());
    debug_assert_eq!(cols.len(), k, "cross_residual: unequal pivot lists");
    debug_assert_eq!(
        a.len(),
        m * n,
        "cross_residual: the data does not have the stated shape"
    );
    let mut p = vec![T::zero(); k * k];
    let mut r = vec![T::zero(); k * n];
    for (i, &ri) in rows.iter().enumerate() {
        for j in 0..n {
            r[i * n + j] = a[ri * n + j];
        }
        for (c, &cj) in cols.iter().enumerate() {
            p[i * k + c] = a[ri * n + cj];
        }
    }
    // x = p⁻¹ r, so that c x is the cross form
    let x = Lu::factor(&p, k)?.solve(&r, n);
    let mut worst = 0.0f64;
    for i in 0..m {
        for j in 0..n {
            let value = cols.iter().enumerate().fold(T::zero(), |acc, (c, &cj)| {
                acc.plus(a[i * n + cj].times(x[c * n + j]))
            });
            worst = worst.max(value.minus(a[i * n + j]).magnitude());
        }
    }
    Some(worst)
}
