// Project : nQIST
// File    : src/tci/quantics.rs
// Purpose : the quantics (bit-split) view of a function of integer
//           indices: every index in binary, one tensor mode per bit (or
//           per scale), section 6.1 of arXiv:2407.02454.

use std::fmt::{Display, Formatter};

/// The order of the binary modes of a quantics tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unfolding {
    /// The bits of every physical index stand together.
    Grouped,
    /// The bits of one scale of all physical indices stand together.
    Interleaved,
    /// The bits of one scale of all physical indices are fused into one
    /// mode of `2^nvars` values.
    Fused,
}

/// Why a quantics grid cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridError {
    /// No physical index.
    Empty,
    /// Not one number of bits per physical index.
    LengthMismatch,
    /// The extent of the variable is zero.
    ZeroExtent { variable: usize },
    /// The bits do not cover the extent of the variable.
    TooFewBits { variable: usize },
}

impl Display for GridError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            GridError::Empty => write!(f, "a quantics grid needs at least one physical index"),
            GridError::LengthMismatch => {
                write!(f, "one number of bits per physical index is needed")
            }
            GridError::ZeroExtent { variable } => {
                write!(f, "the extent of the variable {variable} is zero")
            }
            GridError::TooFewBits { variable } => write!(
                f,
                "the bits of the variable {variable} do not cover its extent"
            ),
        }
    }
}

impl std::error::Error for GridError {}

/// The grid of a function of `nvars` physical indices, each of an extent
/// at most `2^bits` on a uniform mesh, seen as a tensor of binary modes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuanticsGrid {
    extents: Vec<usize>,
    bits: Vec<usize>,
    unfolding: Unfolding,
}

impl QuanticsGrid {
    /// The grid of the extents `extents` on `bits` bits each, with the
    /// modes in the order `unfolding`.
    ///
    /// # Errors
    ///
    /// [`GridError`] when the lists do not match or the bits do not cover
    /// an extent.
    pub fn new(extents: &[usize], bits: &[usize], unfolding: Unfolding) -> Result<Self, GridError> {
        if extents.is_empty() || bits.is_empty() {
            return Err(GridError::Empty);
        }
        if extents.len() != bits.len() {
            return Err(GridError::LengthMismatch);
        }
        for (variable, (&extent, &count)) in extents.iter().zip(bits).enumerate() {
            if extent == 0 {
                return Err(GridError::ZeroExtent { variable });
            }
            if count >= usize::BITS as usize || (1usize << count) < extent {
                return Err(GridError::TooFewBits { variable });
            }
        }
        Ok(QuanticsGrid {
            extents: extents.to_vec(),
            bits: bits.to_vec(),
            unfolding,
        })
    }

    /// The number of physical indices.
    pub fn nvars(&self) -> usize {
        self.extents.len()
    }

    /// The largest number of bits of a physical index.
    fn scales(&self) -> usize {
        self.bits.iter().copied().max().unwrap_or(0)
    }

    /// The dimensions of the binary modes.
    pub fn mode_dims(&self) -> Vec<usize> {
        match self.unfolding {
            Unfolding::Grouped => vec![2; self.bits.iter().sum()],
            Unfolding::Interleaved => vec![2; self.scales() * self.nvars()],
            Unfolding::Fused => vec![1 << self.nvars(); self.scales()],
        }
    }

    /// The bit `r` (the most significant one first) of the variable `n`,
    /// zero beyond its number of bits.
    fn bit(&self, physical: &[usize], n: usize, r: usize) -> usize {
        if r < self.bits[n] {
            (physical[n] >> (self.bits[n] - 1 - r)) & 1
        } else {
            0
        }
    }

    /// The (variable, scale) of every one-bit mode; empty when fused.
    fn positions(&self) -> Vec<(usize, usize)> {
        let nvars = self.nvars();
        match self.unfolding {
            Unfolding::Grouped => (0..nvars)
                .flat_map(|n| (0..self.bits[n]).map(move |r| (n, r)))
                .collect(),
            Unfolding::Interleaved => (0..self.scales())
                .flat_map(|r| (0..nvars).map(move |n| (n, r)))
                .collect(),
            Unfolding::Fused => Vec::new(),
        }
    }

    /// The modes of the physical index.
    ///
    /// # Panics
    ///
    /// When the index does not have one entry per variable, inside its
    /// extent.
    pub fn encode(&self, physical: &[usize]) -> Vec<usize> {
        assert_eq!(
            physical.len(),
            self.nvars(),
            "QuanticsGrid::encode: an index per variable"
        );
        assert!(
            physical.iter().zip(&self.extents).all(|(&p, &e)| p < e),
            "QuanticsGrid::encode: index {physical:?} outside the extents {:?}",
            self.extents
        );
        if self.unfolding == Unfolding::Fused {
            return (0..self.scales())
                .map(|r| {
                    (0..self.nvars()).fold(0, |acc, n| acc + (1 << n) * self.bit(physical, n, r))
                })
                .collect();
        }
        self.positions()
            .iter()
            .map(|&(n, r)| self.bit(physical, n, r))
            .collect()
    }

    /// The bits (variable, scale, value) of the modes, in the order of the
    /// variables and scales of the grid.
    fn bits_of(&self, modes: &[usize]) -> Vec<(usize, usize, usize)> {
        let nvars = self.nvars();
        match self.unfolding {
            Unfolding::Grouped | Unfolding::Interleaved => self
                .positions()
                .iter()
                .zip(modes)
                .map(|(&(n, r), &m)| (n, r, m))
                .collect(),
            Unfolding::Fused => (0..self.scales())
                .flat_map(|r| (0..nvars).map(move |n| (n, r, (modes[r] >> n) & 1)))
                .collect(),
        }
    }

    /// The physical index of the modes; `None` in the padded region, where
    /// an index lies beyond its extent or a padding bit is set.
    ///
    /// # Panics
    ///
    /// When the modes do not have the dimensions of [`Self::mode_dims`].
    pub fn decode(&self, modes: &[usize]) -> Option<Vec<usize>> {
        let dims = self.mode_dims();
        assert_eq!(
            modes.len(),
            dims.len(),
            "QuanticsGrid::decode: the modes of the grid"
        );
        assert!(
            modes.iter().zip(&dims).all(|(&m, &d)| m < d),
            "QuanticsGrid::decode: mode value outside the dimensions {dims:?}"
        );
        let mut physical = vec![0usize; self.nvars()];
        for (n, r, bit) in self.bits_of(modes) {
            if r < self.bits[n] {
                physical[n] = (physical[n] << 1) | bit;
            } else if bit != 0 {
                return None;
            }
        }
        let inside = physical.iter().zip(&self.extents).all(|(&p, &e)| p < e);
        inside.then_some(physical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_cannot_exceed_its_bits() {
        assert_eq!(
            QuanticsGrid::new(&[], &[], Unfolding::Grouped),
            Err(GridError::Empty)
        );
        assert_eq!(
            QuanticsGrid::new(&[4, 4], &[2], Unfolding::Grouped),
            Err(GridError::LengthMismatch)
        );
        assert_eq!(
            QuanticsGrid::new(&[0], &[2], Unfolding::Grouped),
            Err(GridError::ZeroExtent { variable: 0 })
        );
        assert_eq!(
            QuanticsGrid::new(&[5, 4], &[2, 2], Unfolding::Grouped),
            Err(GridError::TooFewBits { variable: 0 })
        );
        assert_eq!(
            QuanticsGrid::new(&[4], &[2], Unfolding::Grouped).map(|g| g.nvars()),
            Ok(1)
        );
    }

    #[test]
    fn the_leading_bits_come_first() {
        let grid =
            QuanticsGrid::new(&[8], &[3], Unfolding::Grouped).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(grid.encode(&[5]), vec![1, 0, 1]);
        assert_eq!(grid.decode(&[0, 1, 1]), Some(vec![3]));
    }
}
