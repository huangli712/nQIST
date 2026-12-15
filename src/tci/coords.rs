// Project : nQIST
// File    : src/tci/coords.rs
// Purpose : the vertices of a skeleton in the coordinates of the
//           intervals between them, on the blocks of the contour where
//           every vertex keeps its branch.

//! The vertices of a skeleton lie in contour order, and a two-time
//! function is analytic in the times of its points as long as those
//! stay on one branch of the contour. [`Intervals`] describes the
//! vertices of one skeleton on one block of the contour, a nondecreasing
//! tuple of branches, in the coordinates of the intervals between them:
//! the path position of the first vertex and the nonnegative interval
//! from every vertex to the next one. The coordinates of a block span a
//! box; the tuples of the box where a vertex does not stay on its branch
//! are no configuration of the block ([`Intervals::positions`] reports
//! them), and what the integrand is taken to be on them is left to
//! whoever interpolates it. The view maps coordinates to points and
//! nothing else: the value of a skeleton at the points is
//! [`super::integrand`].

use super::contour::{Branch, Path, Point};

/// The first and the last path position of the vertices of one block.
type Span = (usize, usize);

/// The vertices of one skeleton on one block of the contour, in the
/// coordinates of the intervals between the vertices: the path position
/// of the first vertex and the nonnegative interval from every vertex to
/// the next one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Intervals {
    /// The contour.
    path: Path,
    /// The first and the last path position of every vertex.
    span: Vec<Span>,
    /// The number of values of every coordinate.
    shape: Vec<usize>,
    /// The branch of every vertex.
    branch: Vec<Branch>,
}

impl Intervals {
    /// The blocks of `vertices` vertices on the contour `path`: every
    /// nondecreasing tuple of branches with a position, in lexicographic
    /// order.
    pub fn blocks(path: Path, vertices: usize) -> Vec<Self> {
        Self::blocks_within(
            path,
            vertices,
            path.point(0),
            path.point(path.npoints() - 1),
        )
    }

    /// The blocks of `vertices` vertices on the stretch of the contour
    /// `path` from the point `first` to the point `last`: every
    /// nondecreasing tuple of branches with a position on the stretch,
    /// in lexicographic order, a vertex ranging over the positions of
    /// its branch on the stretch. The vertices of a block on a stretch
    /// are the inner vertices of a skeleton whose outer vertices sit at
    /// the ends of the stretch. A point two branches share belongs to
    /// the branch of the name it is given at an end of the stretch, and
    /// to the one of its first end when it is the whole stretch; inside
    /// the stretch it keeps the name the path gives it, that of the
    /// branch it closes. The stretch from [`Branch::Imaginary`] `0` thus
    /// lies on the imaginary axis alone, the one from [`Branch::Backward`]
    /// `0` opens with a backward point.
    pub fn blocks_within(path: Path, vertices: usize, first: Point, last: Point) -> Vec<Self> {
        let (from, to) = (path.order(first), path.order(last));
        assert!(
            from <= to && to < path.npoints(),
            "Intervals::blocks_within: the stretch from {:?} to {:?} is not a stretch of a path of {} positions",
            first,
            last,
            path.npoints()
        );
        let branch_of = |position: usize| {
            if position == from {
                first.branch
            } else if position == to {
                last.branch
            } else {
                path.point(position).branch
            }
        };
        // the first and the last position of every branch on the stretch
        let mut stretch: [Option<Span>; 3] = [None; 3];
        for position in from..=to {
            let slot = &mut stretch[place(branch_of(position))];
            *slot = Some(match *slot {
                Some((low, _)) => (low, position),
                None => (position, position),
            });
        }
        let mut out = Vec::new();
        grow(&stretch, vertices, &mut Vec::new(), &mut out);
        out.into_iter()
            .map(|span| {
                let branch = span.iter().map(|&(low, _)| branch_of(low)).collect();
                Self::on(path, span, branch)
            })
            .collect()
    }

    /// The block of the vertices with the spans `span` on the branches
    /// `branch`, in contour order.
    fn on(path: Path, span: Vec<Span>, branch: Vec<Branch>) -> Self {
        let shape = span
            .iter()
            .enumerate()
            .map(|(j, &(low, high))| {
                let start = if j == 0 { low } else { span[j - 1].0 };
                high - start + 1
            })
            .collect();
        Self {
            path,
            span,
            shape,
            branch,
        }
    }

    /// The contour.
    pub fn path(&self) -> Path {
        self.path
    }

    /// The number of vertices.
    pub fn vertices(&self) -> usize {
        self.span.len()
    }

    /// The branch of every vertex.
    pub fn branches(&self) -> Vec<Branch> {
        self.branch.clone()
    }

    /// The first and the last path position of every vertex.
    pub fn spans(&self) -> &[(usize, usize)] {
        &self.span
    }

    /// The number of values of every coordinate: the positions of the
    /// first vertex, then the intervals from every vertex to the next
    /// one, an interval running from `0` up to the one that takes the
    /// next vertex from the first position of its predecessor to its
    /// own last one.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The path positions of the vertices at the coordinates `coords`,
    /// or `None` where a vertex does not stay on its branch: the
    /// coordinates are those of a configuration of the block in that
    /// case and no others.
    pub fn positions(&self, coords: &[usize]) -> Option<Vec<usize>> {
        assert_eq!(
            coords.len(),
            self.span.len(),
            "Intervals::positions: a coordinate for every vertex"
        );
        for (&coordinate, &extent) in coords.iter().zip(&self.shape) {
            assert!(
                coordinate < extent,
                "Intervals::positions: the coordinate {coordinate} is not below its {extent} values"
            );
        }
        let mut positions = Vec::with_capacity(self.span.len());
        let mut previous = 0;
        for (j, &(low, high)) in self.span.iter().enumerate() {
            let position = if j == 0 {
                low + coords[j]
            } else {
                previous + coords[j]
            };
            if position < low || position > high {
                return None;
            }
            positions.push(position);
            previous = position;
        }
        Some(positions)
    }

    /// The points of the vertices at the coordinates `coords`
    /// ([`Self::positions`]).
    pub fn points(&self, coords: &[usize]) -> Option<Vec<Point>> {
        let positions = self.positions(coords)?;
        Some(
            positions
                .into_iter()
                .map(|position| self.path.point(position))
                .collect(),
        )
    }

    /// The coordinates of the configuration of the block whose vertices
    /// sit at the positions `positions`.
    pub fn coordinates(&self, positions: &[usize]) -> Vec<usize> {
        assert_eq!(
            positions.len(),
            self.span.len(),
            "Intervals::coordinates: a position for every vertex"
        );
        self.span
            .iter()
            .zip(positions)
            .enumerate()
            .map(|(j, (&(low, _), &position))| {
                position - if j == 0 { low } else { positions[j - 1] }
            })
            .collect()
    }

    /// The number of configurations of the block.
    pub fn count(&self) -> usize {
        let Some(&(low, high)) = self.span.first() else {
            return 1;
        };
        // the configurations of the vertices after the ones taken care
        // of, as a function of the position of the last one of those:
        // one with no vertex left
        let mut ways = vec![1usize; self.path.npoints()];
        for &(low_j, high_j) in self.span.iter().skip(1).rev() {
            ways = behind(&ways, low_j, high_j);
        }
        // the first vertex takes any of its positions
        let sums = suffix_sums(&ways);
        sums[low] - sums[high + 1]
    }

    /// Every configuration of the block, in lexicographic order of the
    /// positions: `visit` gets the path positions of the vertices of
    /// each.
    pub fn each(&self, mut visit: impl FnMut(&[usize])) {
        let mut positions = vec![0usize; self.span.len()];
        self.walk(0, &mut positions, &mut visit);
    }

    /// The configurations of the vertices `j..` once the earlier ones
    /// sit in `positions`.
    fn walk(&self, j: usize, positions: &mut [usize], visit: &mut impl FnMut(&[usize])) {
        if j == positions.len() {
            visit(positions);
            return;
        }
        let (low, high) = self.span[j];
        let first = if j == 0 {
            low
        } else {
            positions[j - 1].max(low)
        };
        for position in first..=high {
            positions[j] = position;
            self.walk(j + 1, positions, visit);
        }
    }
}

/// The place of a branch in the order of the contour.
fn place(branch: Branch) -> usize {
    match branch {
        Branch::Forward => 0,
        Branch::Backward => 1,
        Branch::Imaginary => 2,
    }
}

/// The nondecreasing tuples of the branches with a position on the
/// stretch, as the spans of their vertices, appended to `out`.
fn grow(stretch: &[Option<Span>], left: usize, span: &mut Vec<Span>, out: &mut Vec<Vec<Span>>) {
    match stretch.split_first() {
        None => {
            if left == 0 {
                out.push(span.clone());
            }
        }
        Some((None, rest)) => grow(rest, left, span, out),
        Some((Some(range), rest)) => {
            // the most vertices on this branch first: the blocks come out
            // in lexicographic order of their branches
            for count in (0..=left).rev() {
                span.extend(std::iter::repeat_n(*range, count));
                grow(rest, left - count, span, out);
                span.truncate(span.len() - count);
            }
        }
    }
}

/// The suffix sums of `ways`: `out[r]` is the sum of `ways[r..]`, closed
/// by a zero.
fn suffix_sums(ways: &[usize]) -> Vec<usize> {
    let mut out = vec![0usize; ways.len() + 1];
    for r in (0..ways.len()).rev() {
        out[r] = out[r + 1] + ways[r];
    }
    out
}

/// The configurations behind one more vertex of the positions
/// `low..=high`, from the ones `ways` of the vertices behind it: the
/// vertex takes a position from the larger of the position of its
/// predecessor and `low` up to `high`.
fn behind(ways: &[usize], low: usize, high: usize) -> Vec<usize> {
    let sums = suffix_sums(ways);
    (0..ways.len())
        .map(|r| {
            let from = r.max(low);
            if from <= high {
                sums[from] - sums[high + 1]
            } else {
                0
            }
        })
        .collect()
}

#[cfg(test)]
#[path = "../../tests/units/tci/coords_tests.rs"]
mod tests;
