// Project : nQIST
// File    : src/tci/value.rs
// Purpose : the numbers the TCI core interpolates: `f64` or the
//           `Complex` of KadanoffBaym.

use kadanoffbaym::complex::Complex;
use std::fmt::Debug;

/// A number the TCI core interpolates: a real or a complex `f64`.
pub trait Value: Copy + Default + Debug {
    /// The additive identity.
    fn zero() -> Self;
    /// The multiplicative identity.
    fn one() -> Self;
    /// `self + rhs`.
    fn plus(self, rhs: Self) -> Self;
    /// `self - rhs`.
    fn minus(self, rhs: Self) -> Self;
    /// `self * rhs`.
    fn times(self, rhs: Self) -> Self;
    /// `self / rhs`.
    fn over(self, rhs: Self) -> Self;
    /// `s * self`.
    fn scaled(self, s: f64) -> Self;
    /// The modulus.
    fn magnitude(self) -> f64;
}

impl Value for f64 {
    fn zero() -> Self {
        0.0
    }

    fn one() -> Self {
        1.0
    }

    fn plus(self, rhs: Self) -> Self {
        self + rhs
    }

    fn minus(self, rhs: Self) -> Self {
        self - rhs
    }

    fn times(self, rhs: Self) -> Self {
        self * rhs
    }

    fn over(self, rhs: Self) -> Self {
        self / rhs
    }

    fn scaled(self, s: f64) -> Self {
        self * s
    }

    fn magnitude(self) -> f64 {
        self.abs()
    }
}

impl Value for Complex {
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }

    fn one() -> Self {
        Complex::new(1.0, 0.0)
    }

    fn plus(self, rhs: Self) -> Self {
        self + rhs
    }

    fn minus(self, rhs: Self) -> Self {
        self - rhs
    }

    fn times(self, rhs: Self) -> Self {
        self * rhs
    }

    fn over(self, rhs: Self) -> Self {
        self / rhs
    }

    fn scaled(self, s: f64) -> Self {
        self.scale(s)
    }

    fn magnitude(self) -> f64 {
        self.abs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arithmetic_of_both_numbers_agrees_with_the_operators() {
        let z = Complex::new(0.5, -1.5);
        let w = Complex::new(-2.0, 0.25);
        assert_eq!(z.plus(w), z + w);
        assert_eq!(z.minus(w), z - w);
        assert_eq!(z.times(w), z * w);
        assert_eq!(z.over(w), z / w);
        assert_eq!(z.scaled(3.0), z * 3.0);
        assert_eq!(z.magnitude(), z.abs());
        assert_eq!(Complex::zero() + Complex::one(), Complex::one());
        assert_eq!(0.25f64.over(0.5), 0.5);
        assert_eq!(2.0f64.scaled(0.5), 1.0);
        assert_eq!((-3.0f64).magnitude(), 3.0);
    }
}
