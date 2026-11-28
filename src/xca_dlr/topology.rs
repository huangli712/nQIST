// Project : nQIST
// File    : src/xca_dlr/topology.rs
// Purpose : connected chord diagrams of the skeleton hybridization expansion

//! Connected chord diagrams ("topologies") of the order-`m` skeleton
//! diagrams and their pairing signs, enumerated as in TRIQS/xca
//! (`triqs_xca/diag.py`).
//!
//! The `2m` vertices of a diagram lie on the pseudo-particle ring and the
//! `m` hybridization lines are chords joining them in pairs. A diagram is
//! connected iff the crossing graph of its chords is connected; their
//! numbers for `m = 1, 2, ...` are 1, 1, 4, 27, 248, 2830 (OEIS A000699,
//! whose index starts at the empty diagram).

/// One connected chord diagram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    /// The lines `(i, j)`, `i < j`: line `k` joins the ring vertices `i`
    /// and `j`. Sorted by `i`, so line 0 is the line at vertex 0.
    pub pairs: Vec<(usize, usize)>,
    /// Pairing sign: the sign of the permutation `(i_0, j_0, i_1, j_1, ..)`
    /// formed by the pairs sorted by their first element.
    pub sign: i32,
}

/// All connected chord diagrams with `m` lines, in the enumeration order
/// of TRIQS/xca.
pub fn connected_topologies(m: usize) -> Vec<Topology> {
    assert!(m >= 1, "the expansion order must be at least 1");
    let mut out = Vec::new();
    let mut remaining: Vec<usize> = (0..2 * m).collect();
    let mut pairs = Vec::with_capacity(m);
    pair_recursively(&mut remaining, &mut pairs, &mut out);
    out
}

/// Pairs the first remaining vertex with every other remaining vertex, in
/// ascending order, and recurses on the rest.
fn pair_recursively(
    remaining: &mut Vec<usize>,
    pairs: &mut Vec<(usize, usize)>,
    out: &mut Vec<Topology>,
) {
    if remaining.is_empty() {
        if is_connected(pairs) {
            out.push(Topology {
                sign: pairing_sign(pairs),
                pairs: pairs.clone(),
            });
        }
        return;
    }
    let first = remaining[0];
    for i in 1..remaining.len() {
        let second = remaining.remove(i);
        remaining.remove(0);
        pairs.push((first, second));
        pair_recursively(remaining, pairs, out);
        pairs.pop();
        remaining.insert(0, first);
        remaining.insert(i, second);
    }
}

/// The sign of the permutation `(i_0, j_0, .., i_{m-1}, j_{m-1})` formed
/// by pairs sorted by their first element.
pub fn pairing_sign(pairs: &[(usize, usize)]) -> i32 {
    let flat: Vec<usize> = pairs.iter().flat_map(|&(i, j)| [i, j]).collect();
    let inversions = (0..flat.len())
        .map(|a| (a + 1..flat.len()).filter(|&b| flat[a] > flat[b]).count())
        .sum::<usize>();
    if inversions % 2 == 0 { 1 } else { -1 }
}

/// Whether the chords `(a, b)` and `(c, d)`, `a < b` and `c < d`, cross.
fn crossing(a: usize, b: usize, c: usize, d: usize) -> bool {
    (a < c && c < b && b < d) || (c < a && a < d && d < b)
}

/// Whether the crossing graph of the chords is connected.
fn is_connected(pairs: &[(usize, usize)]) -> bool {
    let n = pairs.len();
    let mut reached = vec![false; n];
    reached[0] = true; // line 0 carries vertex 0
    let mut grew = true;
    while grew {
        grew = false;
        for j in 1..n {
            let (c, d) = pairs[j];
            if !reached[j] && (0..n).any(|k| reached[k] && crossing(pairs[k].0, pairs[k].1, c, d)) {
                reached[j] = true;
                grew = true;
            }
        }
    }
    reached.iter().all(|&r| r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xca_dlr::testdata;
    use std::collections::BTreeMap;

    type SignedPairs = (i32, Vec<(usize, usize)>);

    #[test]
    fn counts_of_connected_chord_diagrams() {
        let counts: Vec<usize> = (1..=6).map(|m| connected_topologies(m).len()).collect();
        println!("connected chord diagrams for m = 1..6: {counts:?}");
        assert_eq!(counts, vec![1, 1, 4, 27, 248, 2830]);
    }

    #[test]
    fn third_order_diagrams_and_signs() {
        let want: [SignedPairs; 4] = [
            (1, vec![(0, 2), (1, 4), (3, 5)]),
            (-1, vec![(0, 3), (1, 4), (2, 5)]),
            (1, vec![(0, 3), (1, 5), (2, 4)]),
            (1, vec![(0, 4), (1, 3), (2, 5)]),
        ];
        let got = connected_topologies(3);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            println!("order 3: sign {:+}, lines {:?}", g.sign, g.pairs);
            assert_eq!((g.sign, g.pairs.clone()), w.clone());
        }
    }

    /// TRIQS/xca's own enumeration, which flips a parity whenever the
    /// first remaining vertex is paired with the vertex at an even
    /// position of the remaining list.
    fn enumerate_with_parity(
        remaining: &[usize],
        pairs: &mut Vec<(usize, usize)>,
        parity: i32,
        out: &mut Vec<SignedPairs>,
    ) {
        if remaining.is_empty() {
            if is_connected(pairs) {
                out.push((parity, pairs.clone()));
            }
            return;
        }
        for i in 1..remaining.len() {
            let mut rest = remaining[1..i].to_vec();
            rest.extend_from_slice(&remaining[i + 1..]);
            pairs.push((remaining[0], remaining[i]));
            enumerate_with_parity(&rest, pairs, if i % 2 == 0 { -parity } else { parity }, out);
            pairs.pop();
        }
    }

    #[test]
    fn permutation_signs_equal_the_enumeration_parity() {
        for m in 1..=6 {
            let mut by_parity = Vec::new();
            enumerate_with_parity(
                &(0..2 * m).collect::<Vec<_>>(),
                &mut Vec::new(),
                1,
                &mut by_parity,
            );
            let got: Vec<SignedPairs> = connected_topologies(m)
                .into_iter()
                .map(|t| (t.sign, t.pairs))
                .collect();
            assert_eq!(got, by_parity, "order {m}");
            println!(
                "order {m}: {} diagrams, permutation signs equal the enumeration parity",
                got.len()
            );
        }
    }

    #[test]
    fn match_the_triqs_xca_enumeration() {
        // One line per topology of the bare expansion of the reference case:
        // "order index sign i_0 j_0 i_1 j_1 ..."
        let text = std::fs::read_to_string(testdata::dir("dimer", "beta16").join("topologies.txt"))
            .unwrap();
        let mut by_order: BTreeMap<usize, Vec<SignedPairs>> = BTreeMap::new();
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            let mut tokens = line.split_whitespace();
            let order: usize = tokens.next().unwrap().parse().unwrap();
            let index: usize = tokens.next().unwrap().parse().unwrap();
            let sign: i32 = tokens.next().unwrap().parse().unwrap();
            let ends: Vec<usize> = tokens.map(|t| t.parse().unwrap()).collect();
            let list = by_order.entry(order).or_default();
            assert_eq!(list.len(), index, "topology indices must be consecutive");
            list.push((sign, ends.chunks(2).map(|p| (p[0], p[1])).collect()));
        }
        for (order, want) in &by_order {
            let got: Vec<SignedPairs> = connected_topologies(*order)
                .into_iter()
                .map(|t| (t.sign, t.pairs))
                .collect();
            println!(
                "order {order}: {} topologies compared with TRIQS/xca",
                got.len()
            );
            assert_eq!(got, want.clone(), "order {order}");
        }
        assert_eq!(
            by_order.keys().copied().collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
    }
}
