// Project : nQIST
// File    : tests/units/xca/compress_tests.rs
// Purpose : the `tests` module of `src/xca/compress.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;
use crate::xca::testdata;
use std::path::Path;

/// The baths of `data/triqs_xca/compress`: (name, flavours).
const BATHS: [(&str, usize); 20] = [
    ("dimer16", 2),
    ("single_conv_m2", 2),
    ("single_conv_m3", 2),
    ("single_free", 2),
    ("single_traj01", 2),
    ("single_traj02", 2),
    ("single_traj04", 2),
    ("single_traj08", 2),
    ("single_traj19", 2),
    ("single_traj37", 2),
    ("two_conv_m2", 4),
    ("two_conv_m2_tight", 4),
    ("two_conv_m3", 4),
    ("two_free", 4),
    ("two_traj01", 4),
    ("two_traj02", 4),
    ("two_traj04", 4),
    ("two_traj08", 4),
    ("two_traj16", 4),
    ("two_traj32", 4),
];

/// One bath with everything adapol exported for it.
struct Bath {
    name: &'static str,
    beta: f64,
    tol: f64,
    max_upwind_steps: usize,
    /// Whether adapol compressed the bath.
    ok: bool,
    error: f64,
    n: usize,
    sop: SumOfPoles,
    z: Vec<Complex>,
    f: Vec<Vec<Complex>>,
    quadrature: (Vec<f64>, Vec<f64>),
    /// Number of step counts in the AAA trace.
    steps: usize,
    support: Vec<Vec<usize>>,
    weights: Vec<Vec<Complex>>,
    residual: Vec<f64>,
    fitting: Vec<Vec<bool>>,
    raw_poles: Vec<Vec<Complex>>,
    support_final: Vec<Vec<usize>>,
    weights_final: Vec<Vec<Complex>>,
    residual_final: Vec<f64>,
    poles_final: Vec<Vec<Complex>>,
    pass_steps: Vec<usize>,
    pass_poles: Vec<Vec<f64>>,
    pass_error: Vec<f64>,
    pass_aaa_error: Vec<f64>,
    /// Whether each pass meets the tolerance.
    pass_ok: Vec<bool>,
    poles: Vec<f64>,
    residues: Vec<Vec<Complex>>,
}

fn column(dir: &Path, name: &str) -> Vec<f64> {
    testdata::read_real(dir, name)
        .iter()
        .map(|row| row[0])
        .collect()
}

fn first<T: Copy>(row: &[T], count: usize) -> Vec<T> {
    assert!(count <= row.len(), "padded reference row too short");
    row[..count].to_vec()
}

fn load(name: &'static str, n: usize) -> Bath {
    let dir = testdata::dir("compress", name);
    let number = |key: &str| {
        testdata::summary_value(&dir, key)
            .unwrap_or_else(|| panic!("{name}: {key} missing from summary.txt"))
    };
    let rf = column(&dir, "dlr_rf.txt");
    let beta = number("beta");
    let ok = number("outcome") == 1.0;
    // (steps, support before the cleanup, after it, poles before, after)
    let counts: Vec<[usize; 5]> = testdata::read_real(&dir, "aaa_counts.txt")
        .iter()
        .map(|row| {
            [
                row[0] as usize,
                row[1] as usize,
                row[2] as usize,
                row[3] as usize,
                row[4] as usize,
            ]
        })
        .collect();
    let steps = counts.len();
    let support: Vec<Vec<usize>> = testdata::read_real(&dir, "aaa_support.txt")
        .iter()
        .enumerate()
        .map(|(s, row)| {
            first(row, counts[s][1])
                .iter()
                .map(|&x| x as usize)
                .collect()
        })
        .collect();
    let support_final: Vec<Vec<usize>> = testdata::read_real(&dir, "aaa_support_final.txt")
        .iter()
        .enumerate()
        .map(|(s, row)| {
            first(row, counts[s][2])
                .iter()
                .map(|&x| x as usize)
                .collect()
        })
        .collect();
    let fitting: Vec<Vec<bool>> = testdata::read_real(&dir, "aaa_fitting.txt")
        .iter()
        .map(|row| row.iter().map(|&x| x != 0.0).collect())
        .collect();
    let weights: Vec<Vec<Complex>> = testdata::read_complex(&dir, "aaa_weights.txt")
        .iter()
        .enumerate()
        .map(|(s, row)| first(row, counts[s][1]))
        .collect();
    let weights_final: Vec<Vec<Complex>> = testdata::read_complex(&dir, "aaa_weights_final.txt")
        .iter()
        .enumerate()
        .map(|(s, row)| first(row, counts[s][2]))
        .collect();
    let raw_poles: Vec<Vec<Complex>> = testdata::read_complex(&dir, "aaa_raw_poles.txt")
        .iter()
        .enumerate()
        .map(|(s, row)| first(row, counts[s][3]))
        .collect();
    let poles_final: Vec<Vec<Complex>> = testdata::read_complex(&dir, "aaa_poles.txt")
        .iter()
        .enumerate()
        .map(|(s, row)| first(row, counts[s][4]))
        .collect();
    let pass_counts: Vec<[usize; 3]> = testdata::read_real(&dir, "pass_counts.txt")
        .iter()
        .map(|row| [row[0] as usize, row[1] as usize, row[2] as usize])
        .collect();
    let pass_poles: Vec<Vec<f64>> = testdata::read_real(&dir, "pass_poles.txt")
        .iter()
        .enumerate()
        .map(|(p, row)| first(row, pass_counts[p][1]))
        .collect();
    let z: Vec<Complex> = testdata::read_complex(&dir, "Z.txt")
        .iter()
        .map(|row| row[0])
        .collect();
    let poles: Vec<f64> = if ok {
        column(&dir, "poles.txt")
    } else {
        vec![]
    };
    let residues = if ok {
        testdata::read_complex(&dir, "residues.txt")
    } else {
        vec![]
    };
    Bath {
        name,
        beta,
        tol: number("tol"),
        max_upwind_steps: number("max_upwind_steps") as usize,
        ok,
        error: number("error"),
        n,
        sop: SumOfPoles {
            poles: rf.iter().map(|w| w / beta).collect(),
            residues: testdata::read_complex(&dir, "coefs.txt"),
            n,
        },
        z,
        f: testdata::read_complex(&dir, "F.txt"),
        quadrature: (column(&dir, "quad_t.txt"), column(&dir, "quad_w.txt")),
        steps,
        support,
        weights,
        residual: column(&dir, "aaa_residual.txt"),
        fitting,
        raw_poles,
        support_final,
        weights_final,
        residual_final: column(&dir, "aaa_residual_final.txt"),
        poles_final,
        pass_steps: column(&dir, "pass_steps.txt")
            .iter()
            .map(|&x| x as usize)
            .collect(),
        pass_poles,
        pass_error: column(&dir, "pass_error.txt"),
        pass_aaa_error: column(&dir, "pass_aaa_error.txt"),
        pass_ok: pass_counts.iter().map(|row| row[2] == 1).collect(),
        poles,
        residues,
    }
}

/// Deviation of two complex vectors, and the scale of `want`.
fn deviation(got: &[Complex], want: &[Complex]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "different numbers of entries");
    let dev = got
        .iter()
        .zip(want)
        .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
    let scale = want.iter().fold(0.0f64, |m, &a| m.max(a.abs()));
    (dev, scale)
}

/// Sort by real part, then imaginary part.
fn sort_poles(poles: &mut [Complex]) {
    poles.sort_by(|x, y| {
        x.re.partial_cmp(&y.re)
            .unwrap()
            .then(x.im.partial_cmp(&y.im).unwrap())
    });
}

/// Deviation of `w` from `want` up to a real sign, relative to the
/// largest weight (a singular vector is defined up to its sign).
fn weight_deviation(w: &[Complex], want: &[Complex]) -> f64 {
    let overlap = want
        .iter()
        .zip(w)
        .fold(Complex::ZERO, |s, (&a, &b)| s + a.conj() * b);
    let sign = if overlap.re >= 0.0 { 1.0 } else { -1.0 };
    let scale = want.iter().fold(0.0f64, |m, &a| m.max(a.abs()));
    w.iter()
        .zip(want)
        .map(|(&a, &b)| (a - b * sign).abs())
        .fold(0.0f64, f64::max)
        / scale.max(1e-300)
}

/// Sort poles ascending and carry the residues along.
fn sorted(sop: &SumOfPoles) -> (Vec<f64>, Vec<Vec<Complex>>) {
    let mut order: Vec<usize> = (0..sop.poles.len()).collect();
    order.sort_by(|&a, &b| sop.poles[a].partial_cmp(&sop.poles[b]).unwrap());
    let poles = order.iter().map(|&i| sop.poles[i]).collect();
    let residues = order.iter().map(|&i| sop.residues[i].clone()).collect();
    (poles, residues)
}

/// Largest deviation of residue matrices, relative to the largest entry of `want`.
fn residue_deviation(got: &[Vec<Complex>], want: &[Vec<Complex>]) -> f64 {
    let scale = max_abs(want).max(1e-300);
    got.iter().zip(want).fold(0.0f64, |m, (a, b)| {
        m.max(
            a.iter()
                .zip(b)
                .fold(0.0f64, |m, (&x, &y)| m.max((x - y).abs())),
        )
    }) / scale
}

fn all_baths() -> Vec<Bath> {
    BATHS.iter().map(|&(name, n)| load(name, n)).collect()
}

#[test]
fn inputs_and_quadrature_match_adapol() {
    let mut worst = (0.0f64, 0.0f64);
    for bath in all_baths() {
        assert_eq!(bath.sop.residues.len(), bath.sop.poles.len());
        assert_eq!(bath.f.len(), bath.z.len());
        // the exported sample values are s(Z)
        for (&zp, f_ref) in bath.z.iter().zip(&bath.f) {
            let (dev, scale) = deviation(&bath.sop.value(zp), f_ref);
            worst.0 = worst.0.max(dev / scale);
        }
        let (t, w) = quadrature_of(&bath.sop, bath.beta);
        assert_eq!(
            (t.len(), w.len()),
            (bath.quadrature.0.len(), bath.quadrature.1.len()),
            "{}",
            bath.name
        );
        for ((&a, &b), (&c, &d)) in t
            .iter()
            .zip(&w)
            .zip(bath.quadrature.0.iter().zip(bath.quadrature.1.iter()))
        {
            worst.1 = worst.1.max((a - c).abs()).max((b - d).abs());
        }
    }
    println!(
        "20 baths: max |s(Z) - exported| relative = {:.3e}, max |quadrature - adapol| = {:.3e}",
        worst.0, worst.1
    );
    assert!(worst.0 < 1e-13 && worst.1 < 1e-15);
}

#[test]
fn residue_fit_matches_adapol() {
    let (mut worst_residues, mut worst_error) = (0.0f64, 0.0f64);
    for bath in all_baths() {
        if !bath.ok {
            continue;
        }
        let (residues, error) = fit_residues(&bath.sop, &bath.poles, bath.beta).unwrap();
        let dev = residue_deviation(&residues, &bath.residues);
        let dev_error = (error - bath.error).abs() / bath.error;
        println!(
            "{:<18} {} poles: residues deviate by {dev:.3e}, error {error:.6e} vs adapol {:.6e}",
            bath.name,
            bath.poles.len(),
            bath.error
        );
        worst_residues = worst_residues.max(dev);
        worst_error = worst_error.max(dev_error);
    }
    println!(
        "19 compressed baths: worst residue deviation {worst_residues:.3e}, worst relative deviation of the error {worst_error:.3e}"
    );
    // the residues are a well-conditioned result and must agree to round-off; the
    // error is a small difference of nearly cancelling terms, six digits of it suffice
    assert!(worst_residues < 1e-11 && worst_error < 1e-6);
}

#[test]
fn aaa_trace_matches_adapol() {
    let mut worst = (0.0f64, 0.0f64, 0.0f64);
    let mut regular_steps = 0;
    let mut irregular_steps = 0;
    for bath in all_baths() {
        for s in 0..bath.steps {
            // AAA with s + 1 steps from scratch, then the cleanup
            let (mut zf, mut ff) = (bath.z.clone(), bath.f.clone());
            let mut res = ff.clone();
            let mut rat = Rational::new(bath.n);
            for _ in 0..=s {
                rat.step(&mut zf, &mut ff, &mut res).unwrap();
            }
            // the same support points in the same order, and the same fitting points
            let want: Vec<Complex> = bath.support[s].iter().map(|&k| bath.z[k]).collect();
            let (dev_support, _) = deviation(&rat.z, &want);
            let fitting: Vec<bool> = bath.z.iter().map(|zp| zf.contains(zp)).collect();
            assert_eq!(
                fitting,
                bath.fitting[s],
                "{} step {}: other fitting points",
                bath.name,
                s + 1
            );
            let dev_w = weight_deviation(&rat.w, &bath.weights[s]);
            let dev_res_pre = (rat.residual - bath.residual[s]).abs();
            let (mut raw, _) = rat.poles_and_residues().unwrap();
            let mut raw_ref = bath.raw_poles[s].clone();
            sort_poles(&mut raw);
            sort_poles(&mut raw_ref);
            let (dev_raw, _) = deviation(&raw, &raw_ref);
            // the cleanup
            while rat.remove_doublets(&mut zf, &mut ff).unwrap() > 0 {}
            let want: Vec<Complex> = bath.support_final[s].iter().map(|&k| bath.z[k]).collect();
            let (dev_support_final, _) = deviation(&rat.z, &want);
            let dev_w_final = weight_deviation(&rat.w, &bath.weights_final[s]);
            let (mut fin, _) = rat.poles_and_residues().unwrap();
            let mut fin_ref = bath.poles_final[s].clone();
            sort_poles(&mut fin);
            sort_poles(&mut fin_ref);
            let (dev_fin, _) = deviation(&fin, &fin_ref);
            // The size of the poles is the frequency scale of the support points: a
            // pole at the origin, or a spurious one, has no meaningful size of its own.
            let scale = bath.support[s]
                .iter()
                .fold(0.0f64, |m, &k| m.max(bath.z[k].abs()));
            let dev_res_final = (rat.residual - bath.residual_final[s]).abs();
            let dev_raw = dev_raw / scale;
            let dev_fin = dev_fin / scale;
            // the tail of the weights: the pole problem is degenerate when it vanishes
            let ww: Vec<Complex> = bath.weights[s]
                .iter()
                .flat_map(|w| [*w, w.conj()])
                .collect();
            let tail = ww.iter().fold(Complex::ZERO, |s, &w| s + w).abs()
                / ww.iter()
                    .fold(0.0f64, |m, &w| m + w.abs_sqr())
                    .sqrt()
                    .max(1e-300);
            let imag = raw_ref.iter().fold(0.0f64, |m, p| m.max(p.im.abs())) / scale;
            // regular: adapol's own poles are real to better than 1e-8, and the pole
            // problem is not degenerate
            if raw_ref.iter().all(|p| p.im.abs() <= 1e-8 * scale) && tail > 1e-6 {
                regular_steps += 1;
                worst.0 = worst.0.max(dev_w).max(dev_w_final);
                worst.1 = worst.1.max(dev_res_pre).max(dev_res_final);
                worst.2 = worst.2.max(dev_raw).max(dev_fin);
            } else {
                irregular_steps += 1;
                println!(
                    "  irregular: {} step {}, tail {tail:.1e}, reference poles with relative imaginary part up to {imag:.1e}: weights {dev_w:.1e} (cleaned {dev_w_final:.1e}), residual deviation {dev_res_pre:.1e} (cleaned {dev_res_final:.1e}), poles {dev_raw:.1e} (cleaned {dev_fin:.1e}), support {} -> {}",
                    bath.name,
                    s + 1,
                    bath.support[s].len(),
                    bath.support_final[s].len()
                );
            }
            assert_eq!(
                dev_support,
                0.0,
                "{} step {}: other support points",
                bath.name,
                s + 1
            );
            assert_eq!(
                dev_support_final,
                0.0,
                "{} step {}: other support points after the cleanup",
                bath.name,
                s + 1
            );
        }
    }
    println!(
        "{regular_steps} regular AAA steps: weights up to sign {:.3e} (relative to the largest weight), residual deviations {:.3e} (absolute), pole deviations {:.3e} (relative to the largest support point)",
        worst.0, worst.1, worst.2
    );
    // The weights are determined only to about eps sigma_max / (sigma_2 - sigma_min),
    // 1e-6 at the most ill-conditioned steps; the poles and the residuals follow.
    println!(
        "{irregular_steps} irregular steps (degenerate, or with complex reference poles) are listed above and not asserted"
    );
    assert!(worst.0 < 1e-6 && worst.1 < 1e-9 && worst.2 < 1e-6);
}

#[test]
fn compression_matches_adapol() {
    let mut worst = (0.0f64, 0.0f64, 0.0f64);
    let mut compressed = 0;
    for bath in all_baths() {
        let (passes, best) = search(
            &bath.sop,
            &bath.z,
            bath.beta,
            bath.tol,
            bath.max_upwind_steps,
        )
        .unwrap();
        // the passes, compared by step count
        let mut by_steps: Vec<(usize, usize, f64, f64, bool)> = passes
            .iter()
            .map(|p| {
                (
                    p.steps,
                    p.poles.len(),
                    p.error,
                    p.aaa_error,
                    p.error < bath.tol,
                )
            })
            .collect();
        by_steps.sort_by_key(|p| p.0);
        let mut mine = by_steps.clone();
        mine.sort_by_key(|p| p.0);
        assert_eq!(
            mine.iter().map(|p| p.0).collect::<Vec<_>>(),
            bath.pass_steps,
            "{}: pass step counts",
            bath.name
        );
        assert_eq!(
            mine.iter().map(|p| p.1).collect::<Vec<_>>(),
            bath.pass_poles.iter().map(|p| p.len()).collect::<Vec<_>>(),
            "{}: poles per pass",
            bath.name
        );
        assert_eq!(
            mine.iter().map(|p| p.4).collect::<Vec<_>>(),
            bath.pass_ok,
            "{}: which passes meet the tolerance",
            bath.name
        );
        let mut dev_pass = 0.0f64;
        for ((p, &q), &r) in mine.iter().zip(&bath.pass_error).zip(&bath.pass_aaa_error) {
            dev_pass = dev_pass
                .max((p.2 - q).abs() / q.max(1e-300))
                .max((p.3 - r).abs() / r.max(1e-300));
        }
        match (best, bath.ok) {
            (Some(best), true) => {
                compressed += 1;
                let (poles, residues) = sorted(&SumOfPoles::new(
                    best.poles.clone(),
                    best.residues.clone(),
                    bath.n,
                ));
                let (poles_ref, residues_ref) = sorted(&SumOfPoles::new(
                    bath.poles.clone(),
                    bath.residues.clone(),
                    bath.n,
                ));
                assert_eq!(
                    (poles.len(), best.steps),
                    (
                        poles_ref.len(),
                        testdata::summary_value(&testdata::dir("compress", bath.name), "aaa_steps")
                            .unwrap() as usize
                    ),
                    "{}: poles or AAA steps",
                    bath.name
                );
                let scale = poles_ref.iter().fold(0.0f64, |m, &p| m.max(p.abs()));
                let dev_poles = poles
                    .iter()
                    .zip(&poles_ref)
                    .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()))
                    / scale;
                let dev_res = residue_deviation(&residues, &residues_ref);
                assert!(
                    best.error < bath.tol,
                    "{}: error {} above the tolerance {}",
                    bath.name,
                    best.error,
                    bath.tol
                );
                let dev_error = (best.error - bath.error).abs() / bath.error;
                println!(
                    "{:<18} {} poles, {} AAA steps: poles deviate by {dev_poles:.3e}, residues by {dev_res:.3e}, error {:.6e} vs adapol {:.6e}, passes deviate by {dev_pass:.3e}",
                    bath.name,
                    poles.len(),
                    best.steps,
                    best.error,
                    bath.error
                );
                worst.0 = worst.0.max(dev_poles);
                worst.1 = worst.1.max(dev_res);
                worst.2 = worst.2.max(dev_error.max(dev_pass));
            }
            (None, false) => println!(
                "{:<18} fails like the reference: {} passes at step counts {:?}, largest pass error {:.3e}",
                bath.name,
                passes.len(),
                bath.pass_steps,
                passes.iter().fold(0.0f64, |m, p| m.max(p.error))
            ),
            _ => panic!("{}: outcome differs from adapol", bath.name),
        }
    }
    assert_eq!(compressed, 19);
    println!(
        "19 compressed baths: worst pole deviation {:.3e}, residue deviation {:.3e}, error or pass deviation {:.3e}",
        worst.0, worst.1, worst.2
    );
    // Regression bounds an order of magnitude above what the reference data gives
    // (4.7e-6, 1.1e-8 and 1.8e-4): they separate "the same compression" from a
    // different one, which would differ by O(1).
    assert!(worst.0 < 1e-5 && worst.1 < 1e-7 && worst.2 < 1e-3);
}
