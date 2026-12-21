// Project : nQIST
// File    : tests/units/io/tests.rs
// Purpose : the `tests` module of `src/io.rs`, included there through
//           `#[path]` (a child of the module it tests, so that it reads
//           its private items); the large tests live under tests/.

use super::*;

// -- parser: values ------------------------------------------------

#[test]
fn values_scalars() {
    let doc = parse_toml(
        "# leading comment\n\
         i = 42\n\
         n = -7\n\
         p = +5\n\
         f = 5.0\n\
         e = 1e-8\n\
         E = 1.5E+2\n\
         s = -0.25\n\
         b1 = true\n\
         b2 = false\n\
         str = \"a string\"\n",
    )
    .expect("parse");
    let t = doc.root();
    assert_eq!(t.get_i64("i"), Ok(42));
    assert_eq!(t.get_i64("n"), Ok(-7));
    assert_eq!(t.get_i64("p"), Ok(5));
    assert_eq!(t.get_f64("f"), Ok(5.0));
    assert_eq!(t.get_f64("e"), Ok(1e-8));
    assert_eq!(t.get_f64("E"), Ok(150.0));
    assert_eq!(t.get_f64("s"), Ok(-0.25));
    assert_eq!(t.get_bool("b1"), Ok(true));
    assert_eq!(t.get_bool("b2"), Ok(false));
    assert_eq!(t.get_str("str"), Ok("a string"));
}

#[test]
fn values_arrays_and_int_coercion() {
    let doc = parse_toml("arr = [1, -2.5, 3e-2]\nempty = []\nsingle = [7]\nint_float = 5\n")
        .expect("parse");
    let t = doc.root();
    assert_eq!(t.get_f64_vec("arr"), Ok(vec![1.0, -2.5, 0.03]));
    assert_eq!(t.get_f64_vec("empty"), Ok(vec![]));
    assert_eq!(t.get_f64_vec("single"), Ok(vec![7.0]));
    // integers coerce to floats
    assert_eq!(t.get_f64("int_float"), Ok(5.0));
    // scalars broadcast to one-element vectors
    assert_eq!(t.get_f64_vec("int_float"), Ok(vec![5.0]));
}

#[test]
fn comments_and_strings_with_hash() {
    let doc = parse_toml(
        "# full-line comment\n\
         x = 1 # trailing comment\n\
         \n\
         s = \"keep # inside\"\n\
         esc = \"a\\\"b # c\"\n",
    )
    .expect("parse");
    let t = doc.root();
    assert_eq!(t.get_i64("x"), Ok(1));
    assert_eq!(t.get_str("s"), Ok("keep # inside"));
    assert_eq!(t.get_str("esc"), Ok("a\"b # c"));
}

#[test]
fn sections() {
    let doc = parse_toml("k = 1\n[case]\nk = 2.5\nname = \"quench\"\n[other]\nflag = true\n")
        .expect("parse");
    assert_eq!(doc.root().get_i64("k"), Ok(1));
    let case = doc.section("case").expect("section");
    assert_eq!(case.get_f64("k"), Ok(2.5));
    assert_eq!(case.get_str("name"), Ok("quench"));
    assert_eq!(doc.section("other").unwrap().get_bool("flag"), Ok(true));
    assert_eq!(doc.section_names(), vec!["case", "other"]);
    assert!(doc.section("nope").is_err());
}

// -- parser: errors ------------------------------------------------

#[test]
fn parse_errors() {
    let cases: &[(&str, usize, &str)] = &[
        ("nt = 300\nnt = 5\n", 2, "duplicate key 'nt'"),
        ("beta = x\n", 1, "cannot parse number 'x'"),
        ("[a.b]\n", 1, "nested sections"),
        ("justkey\n", 1, "expected 'key = value'"),
        ("= 5\n", 1, "invalid key"),
        ("str = \"abc\n", 1, "unterminated string"),
        ("a = [1, 2\n", 1, "unterminated array"),
        ("a = [1, 2,]\n", 1, "empty array entry"),
        ("[s]\nk = 1\n[s]\n", 3, "duplicate section '[s]'"),
        ("x = 99999999999999999999\n", 1, "out of range"),
        ("s = \"a\\nb\"\n", 1, "unsupported escape"),
    ];
    for (src, line, msg) in cases {
        let e = parse_toml(src).expect_err(src);
        assert_eq!(e.line, *line, "line of {src:?}");
        assert!(e.msg.contains(msg), "msg of {src:?}: {}", e.msg);
    }
}

#[test]
fn getter_type_errors() {
    let doc = parse_toml("a = 1\nb = 2.0\nc = true\nd = \"s\"\ne = [1.0]\n").expect("parse");
    let t = doc.root();
    assert!(t.get_f64("a").is_ok());
    assert!(t.get_f64("c").unwrap_err().contains("expected a float"));
    assert!(t.get_i64("b").unwrap_err().contains("expected an integer"));
    assert!(t.get_bool("d").unwrap_err().contains("expected a bool"));
    assert!(t.get_str("e").unwrap_err().contains("expected a string"));
    assert!(
        t.get_f64_vec("d")
            .unwrap_err()
            .contains("expected a float or a numeric array")
    );
    assert!(t.get_i64("missing").unwrap_err().contains("got nothing"));
    let doc2 = parse_toml("neg = -3\n").expect("parse");
    assert!(
        doc2.root()
            .get_usize("neg")
            .unwrap_err()
            .contains("non-negative")
    );
}

// -- case configuration ---------------------------------------------

/// The P0-N benchmark case: single-band Hubbard, Bethe lattice,
/// interaction quench U0 = 3.0 -> U = 3.5 (PLAN.md section 3.1),
/// mirroring all fields of the PPSC probe `case.inp`.
const BENCH_CASE: &str = "\
# nQIST benchmark case: single-band Hubbard on the Bethe lattice,
# interaction quench 3.0 -> 3.5
nt = 300
ntau = 250
beta = 5.0
h = 0.02
itermax = 300
errmax = 1e-8
iter_rtime = 4
kt = 5
order = 1
nomp = 1
store_pp = false
linear_mixing = 0.5
read_eq_sym = false
read_rt_sym = false
read_state_from_file = false
mu = 0.0
U0 = 3.0
U = 3.5
eps = 0.0
";

#[test]
fn benchmark_case_all_fields() {
    let cfg = CaseConfig::from_str(BENCH_CASE).expect("config");
    assert_eq!(cfg.nt, 300);
    assert_eq!(cfg.ntau, 250);
    assert_eq!(cfg.beta, 5.0);
    assert_eq!(cfg.h, 0.02);
    assert_eq!(cfg.itermax, 300);
    assert_eq!(cfg.errmax, 1e-8);
    assert_eq!(cfg.iter_rtime, 4);
    assert_eq!(cfg.kt, 5);
    assert_eq!(cfg.solver, Solver::Ppsc);
    assert_eq!(cfg.xca, XcaSettings::DEFAULT);
    assert_eq!(cfg.order, 1);
    assert_eq!(cfg.nomp, 1);
    assert!(!cfg.store_pp);
    assert_eq!(cfg.linear_mixing, 0.5);
    assert!(!cfg.read_eq_sym);
    assert!(!cfg.read_rt_sym);
    assert!(!cfg.read_state_from_file);
    assert_eq!(cfg.mu, 0.0);
    assert_eq!(cfg.u0, 3.0);
    assert_eq!(cfg.u, vec![3.5]);
    assert_eq!(cfg.eps, vec![0.0]);
}

#[test]
fn case_config_series_and_defaults() {
    let cfg = CaseConfig::from_str(
        "nt = 10\nntau = 10\nbeta = 5\nh = 0.02\nitermax = 3\n\
         errmax = 1e-8\niter_rtime = 4\nkt = 5\norder = 2\n\
         linear_mixing = 0.5\nmu = 0\nU0 = 3.0\n\
         U = [3.0, 3.5]\neps = 0\n",
    )
    .expect("config");
    assert_eq!(cfg.u, vec![3.0, 3.5]);
    assert_eq!(cfg.eps, vec![0.0]);
    // defaults: nomp = 1, flags = false
    assert_eq!(cfg.nomp, 1);
    assert!(!cfg.store_pp);
    assert!(!cfg.read_state_from_file);
    // integer literals coerce into float fields
    assert_eq!(cfg.beta, 5.0);
    assert_eq!(cfg.mu, 0.0);
}

#[test]
fn case_config_solver_and_xca_settings() {
    let base = BENCH_CASE.replace("order = 1", "order = 3");
    let cfg = CaseConfig::from_str(&format!(
        "{base}solver = \"xca\"\n\
         xca_w_max = 8\nxca_eps = 1e-12\nxca_compress = false\n\
         xca_hyb_tol = 1e-9\nxca_tol = 1e-11\nxca_maxiter = 50\n\
         xca_auto_w_max = true\n"
    ))
    .expect("config");
    assert_eq!(cfg.solver, Solver::Xca);
    assert_eq!(cfg.order, 3);
    assert_eq!(
        cfg.xca,
        XcaSettings {
            w_max: 8.0,
            eps: 1e-12,
            compress: false,
            hyb_tol: 1e-9,
            tol: 1e-11,
            maxiter: 50,
            normalization: Normalization::Classic,
            auto_w_max: true,
        }
    );
    // TCI is selected the same way (the options of its integrals stay the
    // defaults of the solver)
    let cfg = CaseConfig::from_str(&format!("{BENCH_CASE}solver = \"tci\"\n")).expect("config");
    assert_eq!(cfg.solver, Solver::Tci);
    assert_eq!(cfg.order, 1);
    // strict: an unknown solver or a non-string is an error
    let e = CaseConfig::from_str(&format!("{BENCH_CASE}solver = \"ipt\"\n")).unwrap_err();
    assert!(e.contains("ppsc") && e.contains("ipt"), "{e}");
    assert!(e.contains("tci"), "the error names the new family: {e}");
    let e = CaseConfig::from_str(&format!("{BENCH_CASE}solver = 1\n")).unwrap_err();
    assert!(e.contains("solver"), "{e}");
    // the normalization scheme: named values, strict otherwise
    let cfg = CaseConfig::from_str(&format!(
        "{base}solver = \"xca\"\nxca_normalization = \"ode+root\"\n"
    ))
    .expect("config");
    assert_eq!(cfg.xca.normalization, Normalization::OdeRoot);
    assert!(!cfg.xca.auto_w_max, "an absent key keeps its default");
    for (name, want) in [
        ("classic", Normalization::Classic),
        ("root", Normalization::Root),
        ("ode+classic", Normalization::OdeClassic),
        ("odeG+root", Normalization::OdeGRoot),
        ("odeG+classic", Normalization::OdeGClassic),
    ] {
        let cfg = CaseConfig::from_str(&format!(
            "{base}solver = \"xca\"\nxca_normalization = \"{name}\"\n"
        ))
        .expect("config");
        assert_eq!(cfg.xca.normalization, want, "{name}");
    }
    let e = CaseConfig::from_str(&format!(
        "{base}solver = \"xca\"\nxca_normalization = \"halley\"\n"
    ))
    .unwrap_err();
    assert!(
        e.contains("xca_normalization") && e.contains("ode+root"),
        "{e}"
    );
}

#[test]
fn case_config_tci_settings() {
    let base = BENCH_CASE.replace("order = 1", "order = 3");
    let cfg = CaseConfig::from_str(&format!(
        "{base}solver = \"tci\"\n\
         tci_sites = 16\ntci_checks = 50\ntci_tolerance = 1e-5\n\
         tci_max_rank = 64\ntci_max_sweeps = 7\ntci_search = \"full\"\n\
         tci_rook_sweeps = 5\ntci_seed = 123\ntci_window = 2\ntci_degree = 4\n\
         rt_twotime_tol = 1e-7\nrt_twotime_max_rank = 99\n"
    ))
    .expect("config");
    assert_eq!(cfg.solver, Solver::Tci);
    assert_eq!(cfg.order, 3);
    assert_eq!(
        cfg.tci_options,
        FormOptions {
            sites: 16,
            checks: 50,
        }
    );
    assert_eq!(
        cfg.tci_fit,
        TciOptions {
            tolerance: 1e-5,
            max_rank: 64,
            max_sweeps: 7,
            search: PivotSearch::Full,
            rook_sweeps: 5,
            seed: 123,
        }
    );
    assert_eq!(
        cfg.tci_realtime,
        TciRealtimeOptions {
            window: Some(2),
            degree: Some(4),
        }
    );
    assert_eq!(cfg.rt_twotime_tol, 1e-7);
    assert_eq!(cfg.rt_twotime_max_rank, 99);
    // absent keys keep the solver defaults
    let defaults = CaseConfig::from_str(&format!("{BENCH_CASE}solver = \"tci\"\n")).expect("config");
    assert_eq!(defaults.tci_options, FormOptions::DEFAULT);
    assert_eq!(defaults.tci_fit, TciOptions::SOLVER_DEFAULT);
    assert_eq!(defaults.tci_realtime, TciRealtimeOptions::default());
    assert_eq!(defaults.rt_twotime_tol, 1e-9);
    assert_eq!(defaults.rt_twotime_max_rank, usize::MAX);
    // named search, strict otherwise
    let e = CaseConfig::from_str(&format!(
        "{BENCH_CASE}solver = \"tci\"\ntci_search = \"rook\"\n"
    ))
    .unwrap_err();
    assert!(e.contains("tci_search") && e.contains("block_rook"), "{e}");
    // the fit validation reaches the parser
    let e = CaseConfig::from_str(&format!(
        "{BENCH_CASE}solver = \"tci\"\ntci_max_rank = 0\n"
    ))
    .unwrap_err();
    assert!(e.contains("the tci_* keys") && e.contains("rank"), "{e}");
    // the general normalization key reaches the solver settings
    let cfg = CaseConfig::from_str(&format!(
        "{BENCH_CASE}solver = \"tci\"\nnormalization = \"odeG+classic\"\n"
    ))
    .expect("config");
    assert_eq!(cfg.normalization, Normalization::OdeGClassic);
}

#[test]
fn case_config_missing_field() {
    let e = CaseConfig::from_str("nt = 300\n").unwrap_err();
    assert!(e.contains("ntau"), "unexpected error: {e}");
    let e = CaseConfig::from_str(
        "nt = 300\nntau = 250\nbeta = 5.0\nh = 0.02\nitermax = 3\n\
         errmax = 1e-8\niter_rtime = 4\nkt = 5\norder = 1\n\
         linear_mixing = 0.5\nmu = 0.0\nU0 = 3.0\neps = 0.0\n",
    )
    .unwrap_err();
    assert!(e.contains("U"), "unexpected error: {e}");
}

// -- C++-aligned formatting ------------------------------------------

#[test]
fn fmt_g6_matches_cpp_cout() {
    // samples taken from the PPSC run.log references
    assert_eq!(fmt_g6(16.8995), "16.8995");
    assert_eq!(fmt_g6(10.0125), "10.0125");
    assert_eq!(fmt_g6(2.00111), "2.00111");
    assert_eq!(fmt_g6(-1.63874), "-1.63874");
    assert_eq!(fmt_g6(1e-8), "1e-08");
    assert_eq!(fmt_g6(1e-5), "1e-05");
    // branch boundaries and rounding
    assert_eq!(fmt_g6(0.0), "0");
    assert_eq!(fmt_g6(0.0001), "0.0001");
    assert_eq!(fmt_g6(0.02), "0.02");
    assert_eq!(fmt_g6(6.04), "6.04");
    assert_eq!(fmt_g6(123456.7), "123457");
    assert_eq!(fmt_g6(999999.6), "1e+06");
    assert_eq!(fmt_g6(1000000.0), "1e+06");
    assert_eq!(fmt_g6(0.9999996), "1");
    assert_eq!(fmt_g6(-1234567.0), "-1.23457e+06");
    assert_eq!(fmt_g6(f64::NAN), "nan");
    assert_eq!(fmt_g6(f64::INFINITY), "inf");
    assert_eq!(fmt_g6(f64::NEG_INFINITY), "-inf");
}

#[test]
fn log_lines_match_cpp_source() {
    // spacing taken verbatim from ppsc.cpp / single_band_hubbard_bethe.cpp
    assert_eq!(iter_line(1, 16.8995), "iter:  1 err: 16.8995");
    assert_eq!(start_iter_line(3, 5.98087), "START: iter:  3 err: 5.98087");
    assert_eq!(tstp_line(6), "tstp:  6");
    assert_eq!(
        dens_pp_mu_line(2.00111, -1.63874),
        "dens, pp_mu = 2.00111, -1.63874"
    );
    assert_eq!(
        pp_dens_pp_mu_line(2.00111, -1.63874),
        "pp_dens, pp_mu = 2.00111, -1.63874"
    );
    assert_eq!(
        obs_line(0, 0.0, 0.5, 0.5, 0.123456789),
        "obs: 0 0 0.5 0.5 0.123457"
    );
    assert_eq!(
        obs_line(6, 0.12, 0.499999, 0.499999, 0.1),
        "obs: 6 0.12 0.499999 0.499999 0.1"
    );
}

#[test]
fn case_config_boson_modes_reach_the_solver() {
    let cfg = CaseConfig::from_str(&format!(
        "{BENCH_CASE}solver = \"ppsc\"\nboson_omega = [0.7, 1.2]\n\
         boson_lambda_sq = [0.09, 0.04]\n"
    ))
    .expect("config");
    assert_eq!(cfg.boson_omega, vec![0.7, 1.2]);
    assert_eq!(cfg.boson_lambda_sq, vec![0.09, 0.04]);
    let hs = crate::hilbert::build(1, crate::hilbert::SectorClass::SpinResolved);
    let ham = crate::hamilton::LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: vec![2.0; 6],
        eps_up: vec![0.0; 6],
        eps_do: vec![0.0; 6],
    };
    let mut solver = crate::solver::ImpuritySolver::with_solver(
        4,
        16,
        5.0,
        0.02,
        3,
        crate::solver::Solver::Ppsc,
        1,
        hs,
        ham,
    );
    cfg.try_apply_to(&mut solver).expect("boson modes apply");
    assert!(solver.boson.is_some());
    let lines = solver.xca_boson_lines.as_ref().expect("explicit XCA lines");
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0].poles.len(), 4);

    let bad = CaseConfig::from_str(&format!(
        "{BENCH_CASE}solver = \"ppsc\"\nboson_omega = [0.7, 1.2]\n\
         boson_lambda_sq = [0.09]\n"
    ))
    .expect("the lengths are checked when applying");
    let err = bad.try_apply_to(&mut solver).unwrap_err();
    assert!(err.contains("boson_omega") && err.contains("boson_lambda_sq"), "{err}");
}
