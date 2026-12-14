// Project : nQIST
// File    : src/tci/bath.rs
// Purpose : the hybridization of discrete bath levels in closed form,
//           as a stored two-time function on the contour grid.

//! A bath level `eps f^dag f` coupled to an impurity flavor with the
//! amplitude `v` adds `v(z1) k(z1, z2) v(z2)` to the hybridization,
//! with `k` the Green's function of the free level in the primitive
//! convention of [`super::contour`],
//! `k_C(z1, z2) = -i <T_C f(z1) f^dag(z2)>`. On the contour time
//! `z = t - i tau` the operators evolve as `f(z) = f e^{-i eps z}` and
//! `f^dag(z) = f^dag e^{i eps z}`, and the level is occupied with the
//! probability `n = 1 / (1 + e^{beta eps})`; the components as
//! KadanoffBaym stores them are
//!
//! * `k^>(t1, t2) = -i (1 - n) e^{-i eps (t1 - t2)}`,
//! * `k^<(t1, t2) = i n e^{-i eps (t1 - t2)}`,
//! * `L(t, tau) = i n e^{eps tau} e^{-i eps t}`,
//! * `R(tau, t) = -i (1 - n) e^{-eps tau} e^{i eps t}`,
//! * `k^M(tau) = -(1 - n) e^{-eps tau}`.
//!
//! A level may change its coupling at the time `0`: the initial one on
//! the imaginary axis and at the real time `0`, the final one from the
//! first real time step on. The joins of the contour stay exact.

use kadanoffbaym::complex::Complex;

use super::contour::{Element, Stored};

/// One bath level: its energy and its coupling to an impurity flavor
/// before and after the time `0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// The energy of the level.
    pub eps: f64,
    /// The coupling on the imaginary axis and up to the time `0`.
    pub v_initial: f64,
    /// The coupling from the first real time step on.
    pub v_final: f64,
}

/// The thermal weights of a level at the inverse temperature `beta`,
/// the exponential of an imaginary time folded in so that neither an
/// empty level far above the chemical potential nor an occupied one far
/// below it overflows.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Thermal {
    eps: f64,
    beta: f64,
    /// `1 + e^{-|beta eps|}`.
    norm: f64,
}

impl Thermal {
    fn new(eps: f64, beta: f64) -> Self {
        Self {
            eps,
            beta,
            norm: 1.0 + (-(beta * eps).abs()).exp(),
        }
    }

    /// The probability `1 - n` of finding the level empty.
    fn empty(&self) -> f64 {
        if self.eps >= 0.0 {
            1.0 / self.norm
        } else {
            (self.beta * self.eps).exp() / self.norm
        }
    }

    /// The probability `n` of finding the level occupied.
    fn filled(&self) -> f64 {
        if self.eps >= 0.0 {
            (-(self.beta * self.eps)).exp() / self.norm
        } else {
            1.0 / self.norm
        }
    }

    /// `(1 - n) e^{-eps tau}`.
    fn empty_at(&self, tau: f64) -> f64 {
        if self.eps >= 0.0 {
            (-(self.eps * tau)).exp() / self.norm
        } else {
            (self.eps * (self.beta - tau)).exp() / self.norm
        }
    }

    /// `n e^{eps tau}`.
    fn filled_at(&self, tau: f64) -> f64 {
        if self.eps >= 0.0 {
            (-(self.eps * (self.beta - tau))).exp() / self.norm
        } else {
            (self.eps * tau).exp() / self.norm
        }
    }
}

/// A level with its thermal weights.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Coupled {
    level: Level,
    thermal: Thermal,
}

impl Coupled {
    /// The coupling at the real time of index `t`.
    fn coupling(&self, t: usize) -> f64 {
        if t == 0 {
            self.level.v_initial
        } else {
            self.level.v_final
        }
    }
}

/// The hybridization of discrete bath levels on a contour grid, a
/// fermionic two-time function with `1 x 1` blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct Bath {
    levels: Vec<Coupled>,
    beta: f64,
    /// The real time step.
    h: f64,
    /// The imaginary time step.
    dtau: f64,
}

impl Bath {
    /// The hybridization of `levels` at the inverse temperature `beta`,
    /// on a grid of the real time step `h` and `ntau` imaginary
    /// intervals. A bath without levels is the hybridization zero.
    pub fn new(levels: Vec<Level>, beta: f64, h: f64, ntau: usize) -> Self {
        assert!(
            ntau >= 1,
            "Bath::new: the imaginary axis needs at least one imaginary interval"
        );
        assert!(
            h > 0.0 && h.is_finite(),
            "Bath::new: the real time step must be positive and finite"
        );
        assert!(
            beta > 0.0 && beta.is_finite(),
            "Bath::new: the inverse temperature must be positive and finite"
        );
        let levels = levels
            .into_iter()
            .map(|level| {
                assert!(
                    level.eps.is_finite()
                        && level.v_initial.is_finite()
                        && level.v_final.is_finite(),
                    "Bath::new: the energy and the couplings of a level must be finite"
                );
                Coupled {
                    level,
                    thermal: Thermal::new(level.eps, beta),
                }
            })
            .collect();
        Self {
            levels,
            beta,
            h,
            dtau: beta / ntau as f64,
        }
    }

    /// The levels of the bath.
    pub fn levels(&self) -> impl Iterator<Item = Level> + '_ {
        self.levels.iter().map(|c| c.level)
    }

    /// The inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// The real time step.
    pub fn h(&self) -> f64 {
        self.h
    }

    /// The imaginary time step.
    pub fn dtau(&self) -> f64 {
        self.dtau
    }

    /// The real time of the index `t`.
    fn time(&self, t: usize) -> f64 {
        t as f64 * self.h
    }

    /// The sum over the levels of their couplings at the real times `t1`
    /// and `t2`, the thermal weight `weight` and the phase
    /// `e^{-i eps (t1 - t2)}`.
    fn real_sum(&self, t1: usize, t2: usize, weight: fn(&Thermal) -> f64) -> Complex {
        let (time1, time2) = (self.time(t1), self.time(t2));
        self.levels.iter().fold(Complex::ZERO, |sum, c| {
            let amplitude = c.coupling(t1) * c.coupling(t2) * weight(&c.thermal);
            sum + Complex::from_polar(amplitude, -c.level.eps * (time1 - time2))
        })
    }

    /// The sum over the levels of their couplings at the imaginary time
    /// `tau` and the real time of index `t`, the thermal weight `weight`
    /// at `tau` and the phase `e^{-i sign eps t}`.
    fn mixed_sum(
        &self,
        t: usize,
        tau: f64,
        sign: f64,
        weight: fn(&Thermal, f64) -> f64,
    ) -> Complex {
        self.levels.iter().fold(Complex::ZERO, |sum, c| {
            let amplitude = c.level.v_initial * c.coupling(t) * weight(&c.thermal, tau);
            sum + Complex::from_polar(amplitude, -sign * c.level.eps * self.time(t))
        })
    }
}

impl Stored for Bath {
    fn greater(&self, at: Element, t1: usize, t2: usize) -> Complex {
        assert_eq!(at, Element::SCALAR, "the blocks of a bath are 1 x 1");
        Complex::new(0.0, -1.0) * self.real_sum(t1, t2, Thermal::empty)
    }

    fn lesser(&self, at: Element, t1: usize, t2: usize) -> Complex {
        assert_eq!(at, Element::SCALAR, "the blocks of a bath are 1 x 1");
        Complex::I * self.real_sum(t1, t2, Thermal::filled)
    }

    fn left(&self, at: Element, t: usize, tau: usize) -> Complex {
        assert_eq!(at, Element::SCALAR, "the blocks of a bath are 1 x 1");
        Complex::I * self.mixed_sum(t, tau as f64 * self.dtau, 1.0, Thermal::filled_at)
    }

    fn right(&self, at: Element, tau: usize, t: usize) -> Complex {
        assert_eq!(at, Element::SCALAR, "the blocks of a bath are 1 x 1");
        Complex::new(0.0, -1.0) * self.mixed_sum(t, tau as f64 * self.dtau, -1.0, Thermal::empty_at)
    }

    fn matsubara(&self, at: Element, s: usize) -> Complex {
        assert_eq!(at, Element::SCALAR, "the blocks of a bath are 1 x 1");
        let sum: f64 = self
            .levels
            .iter()
            .map(|c| {
                let v = c.level.v_initial;
                -(v * v) * c.thermal.empty_at(s as f64 * self.dtau)
            })
            .sum();
        Complex::new(sum, 0.0)
    }

    fn exchange(&self) -> f64 {
        -1.0
    }
}

#[cfg(test)]
#[path = "../../tests/units/tci/bath_tests.rs"]
mod tests;
