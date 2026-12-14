// Project : nQIST
// File    : src/tci/rng.rs
// Purpose : the seeded random numbers of the pivot searches: a small
//           generator without a dependency, reproducible from its seed.

/// A generator of SplitMix64: the state is one word, a run is
/// reproducible from its seed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rng(u64);

impl Rng {
    /// The generator of the seed `seed`.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next uniformly distributed word.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0x0BF5_8476_D1CE_4E5B);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniformly distributed index in `0..n`; `n` must be positive.
    ///
    /// The cast from `usize` widens on every supported target.
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "Rng::below needs a positive bound");
        usize::try_from(self.next_u64() % (n as u64)).unwrap_or(0)
    }

    /// A uniformly distributed number in `0..1` with 52 bits: a double
    /// of `1..2` with random fraction bits, minus one.
    pub fn unit(&mut self) -> f64 {
        f64::from_bits(0x3FF0_0000_0000_0000 | (self.next_u64() >> 12)) - 1.0
    }

    /// `k` distinct indices of `0..n`, none of them in `excluded`, in
    /// ascending order; fewer than `k` when the pool is smaller.
    pub fn sample(&mut self, n: usize, k: usize, excluded: &[usize]) -> Vec<usize> {
        let mut pool: Vec<usize> = (0..n).filter(|i| !excluded.contains(i)).collect();
        let k = k.min(pool.len());
        for i in 0..k {
            let j = i + self.below(pool.len() - i);
            pool.swap(i, j);
        }
        pool.truncate(k);
        pool.sort_unstable();
        pool
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_reproduces_its_sequence() {
        fn words(seed: u64) -> Vec<u64> {
            let mut rng = Rng::new(seed);
            (0..8).map(|_| rng.next_u64()).collect()
        }

        let a = words(42);
        assert_eq!(a, words(42));
        assert_ne!(a[0], a[1]);
        assert_ne!(a, words(43));
    }

    #[test]
    fn the_draws_stay_inside_their_ranges() {
        let mut rng = Rng::new(9);
        for _ in 0..1000 {
            let i = rng.below(7);
            let u = rng.unit();
            assert!(i < 7);
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn a_sample_is_distinct_sorted_and_avoids_the_excluded_indices() {
        let mut rng = Rng::new(5);
        let sample = rng.sample(20, 6, &[3, 4, 5]);
        assert_eq!(sample.len(), 6);
        assert!(sample.windows(2).all(|w| w[0] < w[1]));
        assert!(sample.iter().all(|&i| !(3..=5).contains(&i)));
        assert_eq!(rng.sample(3, 10, &[0, 1, 2]), Vec::<usize>::new());
    }
}
