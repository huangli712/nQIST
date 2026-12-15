// Project : nQIST
// File    : tests/units/tci/coords_tests.rs
// Purpose : the vertices of a skeleton in the coordinates of the
//           intervals between them, on the blocks of the contour

use super::Intervals;
use crate::tci::contour::{Branch, Path, Point};

/// The positions of the vertices of every configuration of every block
/// of `vertices` vertices on the stretch of `path`, in the order they
/// are visited.
fn configurations(path: Path, vertices: usize, first: Point, last: Point) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for block in Intervals::blocks_within(path, vertices, first, last) {
        block.each(|positions| out.push(positions.to_vec()));
    }
    out
}

/// Every nondecreasing tuple of `n` positions in `first..=last`, in
/// lexicographic order, by brute force.
fn tuples(first: usize, last: usize, n: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new()];
    for _ in 0..n {
        out = out
            .into_iter()
            .flat_map(|tuple| {
                let from = tuple.last().copied().unwrap_or(first);
                (from..=last).map(move |position| {
                    let mut longer = tuple.clone();
                    longer.push(position);
                    longer
                })
            })
            .collect();
    }
    out
}

/// Every tuple of the box of `shape` values per coordinate.
fn box_tuples(shape: &[usize]) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new()];
    for &extent in shape {
        out = out
            .into_iter()
            .flat_map(|tuple| {
                (0..extent).map(move |coordinate| {
                    let mut longer = tuple.clone();
                    longer.push(coordinate);
                    longer
                })
            })
            .collect();
    }
    out
}

#[test]
fn the_blocks_are_the_nondecreasing_tuples_of_the_stretch() {
    for (nt, ntau) in [(3, 5), (0, 8), (4, 1)] {
        let path = Path::new(nt, ntau);
        let last = path.npoints() - 1;
        for n in 0..=4 {
            let blocks = Intervals::blocks(path, n);
            let counted: usize = blocks.iter().map(Intervals::count).sum();
            // every block visits its configurations in lexicographic
            // order; the blocks are ordered by their branches, so the
            // configurations of all of them are sorted before they
            // compare with the tuples
            let mut got = Vec::new();
            for block in &blocks {
                let mut seen = Vec::new();
                block.each(|positions| seen.push(positions.to_vec()));
                let mut sorted = seen.clone();
                sorted.sort();
                assert_eq!(
                    seen,
                    sorted,
                    "nt = {nt}, ntau = {ntau}, {n} vertices: the block {:?} does not visit its configurations in lexicographic order",
                    block.branches()
                );
                got.extend(seen);
            }
            got.sort();
            let want = tuples(0, last, n);
            assert_eq!(got, want, "nt = {nt}, ntau = {ntau}, {n} vertices");
            assert_eq!(
                counted,
                want.len(),
                "nt = {nt}, ntau = {ntau}, {n} vertices"
            );
        }
    }
}

#[test]
fn the_blocks_of_a_stretch_of_the_contour_stay_on_it() {
    let path = Path::new(3, 5);
    let (first, last) = (2, 8);
    for n in 0..=3 {
        let mut got = configurations(path, n, path.point(first), path.point(last));
        got.sort();
        assert_eq!(got, tuples(first, last, n), "{n} vertices");
        let whole = path.npoints() - 1;
        assert_eq!(
            Intervals::blocks(path, n),
            Intervals::blocks_within(path, n, path.point(0), path.point(whole)),
            "{n} vertices"
        );
    }
}

#[test]
#[should_panic = "is not a stretch"]
fn a_stretch_off_the_contour_is_refused() {
    let path = Path::new(3, 5);
    let at = |branch: Branch, index: usize| Point { branch, index };
    let _ = Intervals::blocks_within(path, 2, at(Branch::Forward, 2), at(Branch::Forward, 1));
}

#[test]
fn a_shared_point_at_an_end_of_the_stretch_takes_the_branch_of_its_name() {
    // `0` closes the backward branch and opens the imaginary one. Named
    // on the imaginary axis it makes the stretch from it lie on that
    // axis alone; named on the backward branch the point is the whole
    // backward part of the stretch. Both cover the stretch between the
    // two ends.
    let path = Path::new(3, 5);
    let at = |branch: Branch, index: usize| Point { branch, index };
    let top = at(Branch::Imaginary, 3);
    let axis = Intervals::blocks_within(path, 2, at(Branch::Imaginary, 0), top);
    assert_eq!(axis.len(), 1);
    assert_eq!(axis[0].branches(), [Branch::Imaginary; 2]);
    assert_eq!(axis[0].spans(), &[(6, 9), (6, 9)][..]);
    let split = Intervals::blocks_within(path, 2, at(Branch::Backward, 0), top);
    assert_eq!(split.len(), 3);
    assert_eq!(split[0].branches(), [Branch::Backward; 2]);
    assert_eq!(split[0].spans(), &[(6, 6), (6, 6)][..]);
    assert_eq!(split[1].branches(), [Branch::Backward, Branch::Imaginary]);
    assert_eq!(split[1].spans(), &[(6, 6), (7, 9)][..]);
    assert_eq!(split[2].branches(), [Branch::Imaginary; 2]);
    assert_eq!(split[2].spans(), &[(7, 9), (7, 9)][..]);
    let covered = |blocks: &[Intervals]| {
        let mut out = Vec::new();
        for block in blocks {
            block.each(|positions| out.push(positions.to_vec()));
        }
        out.sort();
        out
    };
    assert_eq!(covered(&axis), tuples(6, 9, 2));
    assert_eq!(covered(&split), covered(&axis));
    // `t_max` closes the forward branch and opens the backward one: of a
    // stretch of that point alone the first name decides, inside a
    // stretch the point keeps the name the path gives it
    let (forward, backward) = (at(Branch::Forward, 3), at(Branch::Backward, 3));
    for ((first, last), branch) in [
        ((forward, backward), Branch::Forward),
        ((backward, forward), Branch::Backward),
    ] {
        let blocks = Intervals::blocks_within(path, 1, first, last);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].branches(), [branch]);
    }
    let across = Intervals::blocks_within(path, 2, at(Branch::Forward, 1), at(Branch::Backward, 2));
    assert_eq!(across.len(), 3);
    assert_eq!(across[0].spans(), &[(1, 3), (1, 3)][..]);
    assert_eq!(across[1].spans(), &[(1, 3), (4, 4)][..]);
    assert_eq!(across[2].spans(), &[(4, 4), (4, 4)][..]);
}

#[test]
fn every_configuration_keeps_its_vertices_on_their_branches() {
    let path = Path::new(3, 5);
    for n in 1..=4 {
        for block in Intervals::blocks(path, n) {
            let branches = block.branches();
            let mut visited = 0usize;
            block.each(|positions| {
                visited += 1;
                for (j, &position) in positions.iter().enumerate() {
                    assert_eq!(path.point(position).branch, branches[j]);
                }
                let coords = block.coordinates(positions);
                assert_eq!(block.positions(&coords).as_deref(), Some(positions));
                let points = block
                    .points(&coords)
                    .unwrap_or_else(|| panic!("a configuration of the block has no points"));
                for (point, &position) in points.iter().zip(positions) {
                    assert_eq!(path.order(*point), position);
                }
            });
            assert_eq!(
                visited,
                block.count(),
                "{n} vertices, the block {branches:?}"
            );
        }
    }
}

#[test]
fn a_vertex_off_its_branch_is_refused_and_nothing_else_is() {
    let path = Path::new(3, 5);
    for n in 1..=4 {
        for block in Intervals::blocks(path, n) {
            let branches = block.branches();
            let spans = block.spans().to_vec();
            let mut taken = 0usize;
            for coords in box_tuples(block.shape()) {
                // the positions the coordinates add up to, whether or
                // not they lie on the contour
                let (mut previous, mut inside, mut summed) = (0usize, true, Vec::with_capacity(n));
                for (j, &coordinate) in coords.iter().enumerate() {
                    let position = if j == 0 {
                        spans[0].0 + coordinate
                    } else {
                        previous + coordinate
                    };
                    inside &=
                        position < path.npoints() && path.point(position).branch == branches[j];
                    previous = position;
                    summed.push(position);
                }
                let got = block.positions(&coords);
                assert_eq!(
                    got.is_some(),
                    inside,
                    "{n} vertices, the block {branches:?}, the coordinates {coords:?}"
                );
                if let Some(positions) = got {
                    taken += 1;
                    assert_eq!(positions, summed);
                }
            }
            assert_eq!(taken, block.count(), "{n} vertices, the block {branches:?}");
        }
    }
}

#[test]
fn on_one_branch_the_coordinates_are_the_positions_and_the_intervals() {
    let path = Path::new(3, 5);
    let blocks = Intervals::blocks_within(path, 2, path.point(4), path.point(6));
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].branches(), [Branch::Backward; 2]);
    assert_eq!(blocks[0].shape(), &[3, 3][..]);
    assert_eq!(blocks[0].count(), 6);
    assert_eq!(blocks[0].positions(&[1, 2]), None);
    assert_eq!(blocks[0].positions(&[1, 1]).as_deref(), Some(&[5, 6][..]));
    let axis = Path::new(0, 8);
    let blocks = Intervals::blocks_within(axis, 3, axis.point(1), axis.point(8));
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].branches(), [Branch::Imaginary; 3]);
    assert_eq!(blocks[0].shape(), &[8, 8, 8][..]);
    assert_eq!(blocks[0].count(), 120);
}

#[test]
fn no_vertex_is_one_empty_block() {
    let blocks = Intervals::blocks(Path::new(3, 5), 0);
    assert_eq!(blocks.len(), 1);
    assert!(blocks[0].shape().is_empty());
    assert_eq!(blocks[0].count(), 1);
    let mut visited = 0;
    blocks[0].each(|positions| {
        assert!(positions.is_empty());
        visited += 1;
    });
    assert_eq!(visited, 1);
    assert_eq!(blocks[0].positions(&[]).as_deref(), Some(&[][..]));
}
