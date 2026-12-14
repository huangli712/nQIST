// Project : nQIST
// File    : tests/units/xca/testdata.rs
// Purpose : reader of the TRIQS/xca reference data (tests only)

//! Reader for the text arrays of the TRIQS/xca reference data in
//! `data/triqs_xca`: one row per line, entries separated by blanks. A
//! complex array is stored as its real part in `<name>.txt` and, when it
//! is not negligible, its imaginary part in `<name>.im.txt`.

use kadanoffbaym::complex::Complex;
use std::fs;
use std::path::{Path, PathBuf};

/// Directory of the reference case `case` of the group `group`.
pub fn dir(group: &str, case: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("data/triqs_xca")
        .join(group)
        .join(case);
    assert!(dir.is_dir(), "missing reference case {}", dir.display());
    dir
}

/// Real array `<name>.txt` of the reference case directory `dir`, as rows.
pub fn read_real(dir: &Path, name: &str) -> Vec<Vec<f64>> {
    parse(&read(dir, name))
}

/// Complex array `<name>.txt` (and `<name>.im.txt` if present), as rows.
pub fn read_complex(dir: &Path, name: &str) -> Vec<Vec<Complex>> {
    let re = parse(&read(dir, name));
    let width = re.first().map_or(0, |row| row.len());
    let base = name.strip_suffix(".txt").unwrap_or(name);
    let im = match fs::read_to_string(dir.join(format!("{base}.im.txt"))) {
        Ok(text) => parse(&text),
        Err(_) => vec![vec![0.0; width]; re.len()],
    };
    re.iter()
        .zip(&im)
        .map(|(r, i)| r.iter().zip(i).map(|(&x, &y)| Complex::new(x, y)).collect())
        .collect()
}

/// Value of `key` in the `summary.txt` of the reference case directory
/// `dir` (lines `key value`), or `None` if the key is absent.
pub fn summary_value(dir: &Path, key: &str) -> Option<f64> {
    let path = dir.join("summary.txt");
    let text =
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.lines().find_map(|line| {
        let mut tokens = line.split_whitespace();
        (tokens.next() == Some(key)).then(|| {
            tokens
                .next()
                .unwrap_or_else(|| panic!("{key} without a value in {}", path.display()))
                .parse()
                .expect("malformed number in summary.txt")
        })
    })
}

/// The hybridization of a reference case: the physical poles and the
/// coefficient matrices `c_l` (`n x n`, row-major), one per pole.
pub fn read_hybridization(dir: &Path, n: usize) -> (Vec<f64>, Vec<Vec<Complex>>) {
    let poles: Vec<f64> = read_real(dir, "hyb_poles.txt")
        .iter()
        .map(|row| row[0])
        .collect();
    let coeffs: Vec<Vec<Complex>> = read_complex(dir, "hyb_coefs.txt")
        .iter()
        .map(|row| {
            assert_eq!(row.len(), n * n, "hyb_coefs.txt must have n x n columns");
            row.clone()
        })
        .collect();
    (poles, coeffs)
}

fn read(dir: &Path, name: &str) -> String {
    fs::read_to_string(dir.join(name))
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.join(name).display()))
}

fn parse(text: &str) -> Vec<Vec<f64>> {
    text.lines()
        .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .map(|line| {
            line.split_whitespace()
                .map(|token| {
                    token
                        .parse::<f64>()
                        .expect("malformed number in reference data")
                })
                .collect()
        })
        .collect()
}
