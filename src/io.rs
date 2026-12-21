// Project : nQIST
// File    : src/io.rs
// Purpose : TOML-subset configuration parser and C++-aligned text
//           output helpers

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

use crate::solver::{ImpuritySolver, Solver};
use crate::tci::forms::FormOptions;
use crate::tci::options::{PivotSearch, TciOptions, TciRealtimeOptions};
use crate::xca::XcaSettings;
use crate::xca::solver::Normalization;

// ------------------------------------------------------------------
// parse error
// ------------------------------------------------------------------

/// Parse error carrying the 1-based source line number.
#[derive(Clone, Debug, PartialEq)]
pub struct IoError {
    /// 1-based line number of the offending line.
    pub line: usize,
    pub msg: String,
}

impl Display for IoError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "io: line {}: {}", self.line, self.msg)
    }
}

impl Error for IoError {}

fn err(line: usize, msg: &str) -> IoError {
    IoError {
        line,
        msg: msg.to_string(),
    }
}

// ------------------------------------------------------------------
// document model
// ------------------------------------------------------------------

/// A parsed value of the TOML subset: integers, floats, booleans,
/// strings, and flat numeric arrays.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// Flat numeric array (all entries stored as `f64`).
    Array(Vec<f64>),
}

impl Value {
    /// Human-readable type name, for error messages.
    fn type_name(&self) -> &'static str {
        match self {
            Value::Int(_) => "an integer",
            Value::Float(_) => "a float",
            Value::Bool(_) => "a bool",
            Value::Str(_) => "a string",
            Value::Array(_) => "an array",
        }
    }
}

/// One level of `key -> value` bindings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TomlTable {
    entries: BTreeMap<String, Value>,
}

impl TomlTable {
    /// Raw lookup of a key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.get(key)
    }

    /// Type-mismatch message for `key`.
    fn want(&self, key: &str, want: &str) -> String {
        let got = self.get(key).map(|v| v.type_name()).unwrap_or("nothing");
        format!("key '{key}': expected {want}, got {got}")
    }

    /// Read an integer.
    pub fn get_i64(&self, key: &str) -> Result<i64, String> {
        match self.get(key) {
            Some(Value::Int(v)) => Ok(*v),
            _ => Err(self.want(key, "an integer")),
        }
    }

    /// Read a non-negative integer.
    pub fn get_usize(&self, key: &str) -> Result<usize, String> {
        match self.get_i64(key) {
            Ok(v) if v >= 0 => Ok(v as usize),
            Ok(v) => Err(format!(
                "key '{key}': expected a non-negative integer, got {v}"
            )),
            Err(e) => Err(e),
        }
    }

    /// Read an optional non-negative integer.
    pub fn get_opt_usize(&self, key: &str) -> Result<Option<usize>, String> {
        if self.get(key).is_none() {
            Ok(None)
        } else {
            self.get_usize(key).map(Some)
        }
    }

    /// Read a float (integers coerce).
    pub fn get_f64(&self, key: &str) -> Result<f64, String> {
        match self.get(key) {
            Some(Value::Int(v)) => Ok(*v as f64),
            Some(Value::Float(v)) => Ok(*v),
            _ => Err(self.want(key, "a float")),
        }
    }

    /// Read an optional float.
    pub fn get_opt_f64(&self, key: &str) -> Result<Option<f64>, String> {
        if self.get(key).is_none() {
            Ok(None)
        } else {
            self.get_f64(key).map(Some)
        }
    }

    /// Read a boolean.
    pub fn get_bool(&self, key: &str) -> Result<bool, String> {
        match self.get(key) {
            Some(Value::Bool(v)) => Ok(*v),
            _ => Err(self.want(key, "a bool")),
        }
    }

    /// Read the solver family of a case: `solver = "ppsc"`,
    /// `solver = "xca"` or `solver = "tci"`; an absent key is `"ppsc"`.
    pub fn get_solver(&self, key: &str) -> Result<Solver, String> {
        match self.get(key) {
            None => Ok(Solver::Ppsc),
            Some(Value::Str(s)) if s == "ppsc" => Ok(Solver::Ppsc),
            Some(Value::Str(s)) if s == "xca" => Ok(Solver::Xca),
            Some(Value::Str(s)) if s == "tci" => Ok(Solver::Tci),
            Some(Value::Str(s)) => Err(format!(
                "key '{key}': expected \"ppsc\", \"xca\" or \"tci\", got \"{s}\""
            )),
            Some(_) => Err(self.want(key, "a string")),
        }
    }

    /// Read the normalization scheme of `Solver::Xca`: one of `classic`,
    /// `root`, `ode+root`, `ode+classic`, `odeG+root`, `odeG+classic`
    /// (absent: `classic`).
    pub fn get_normalization(&self, key: &str) -> Result<Normalization, String> {
        let known = "\"classic\", \"root\", \"ode+root\", \"ode+classic\", \"odeG+root\" or \"odeG+classic\"";
        match self.get(key) {
            None => Ok(Normalization::Classic),
            Some(Value::Str(s)) => match s.as_str() {
                "classic" => Ok(Normalization::Classic),
                "root" => Ok(Normalization::Root),
                "ode+root" => Ok(Normalization::OdeRoot),
                "ode+classic" => Ok(Normalization::OdeClassic),
                "odeG+root" => Ok(Normalization::OdeGRoot),
                "odeG+classic" => Ok(Normalization::OdeGClassic),
                _ => Err(format!("key '{key}': expected {known}, got \"{s}\"")),
            },
            Some(_) => Err(self.want(key, "a string")),
        }
    }

    /// Read a pivot search: `"full"` or `"block_rook"`.
    pub fn get_pivot_search(&self, key: &str) -> Result<PivotSearch, String> {
        match self.get(key) {
            Some(Value::Str(s)) if s == "full" => Ok(PivotSearch::Full),
            Some(Value::Str(s)) if s == "block_rook" => Ok(PivotSearch::BlockRook),
            Some(Value::Str(s)) => Err(format!(
                "key '{key}': expected \"full\" or \"block_rook\", got \"{s}\""
            )),
            Some(_) => Err(self.want(key, "a string")),
            None => Err(format!("key '{key}': the key is missing")),
        }
    }

    /// Read a string.
    pub fn get_str(&self, key: &str) -> Result<&str, String> {
        match self.get(key) {
            Some(Value::Str(v)) => Ok(v),
            _ => Err(self.want(key, "a string")),
        }
    }

    /// Read a numeric scalar or array: a scalar broadcasts to a
    /// one-element vector (time-dependent parameters written as
    /// constants in the PPSC `case.inp` style).
    pub fn get_f64_vec(&self, key: &str) -> Result<Vec<f64>, String> {
        match self.get(key) {
            Some(Value::Int(v)) => Ok(vec![*v as f64]),
            Some(Value::Float(v)) => Ok(vec![*v]),
            Some(Value::Array(v)) => Ok(v.clone()),
            _ => Err(self.want(key, "a float or a numeric array")),
        }
    }
}

/// A parsed TOML-subset document: a root table plus one-level
/// sections (`[name]`); nested tables are rejected.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TomlDoc {
    root: TomlTable,
    sections: BTreeMap<String, TomlTable>,
}

impl TomlDoc {
    /// The root table (keys before any `[section]` header).
    pub fn root(&self) -> &TomlTable {
        &self.root
    }

    /// Look up a section by name.
    pub fn section(&self, name: &str) -> Result<&TomlTable, String> {
        self.sections
            .get(name)
            .ok_or_else(|| format!("no section '[{name}]'"))
    }

    /// Section names in declaration-independent (sorted) order.
    pub fn section_names(&self) -> Vec<&str> {
        self.sections.keys().map(|k| k.as_str()).collect()
    }
}

// ------------------------------------------------------------------
// parser
// ------------------------------------------------------------------

/// Parse TOML-subset source into a document. The subset covers
/// comments, blank lines, `key = value` pairs with integers, floats,
/// booleans, quoted strings, and flat numeric arrays, plus one-level
/// `[section]` tables.
pub fn parse_toml(src: &str) -> Result<TomlDoc, IoError> {
    let mut doc = TomlDoc::default();
    let mut current: Option<String> = None;

    for (idx, raw) in src.lines().enumerate() {
        let lineno = idx + 1;
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(rest) = line.strip_prefix('[') {
            let name = rest
                .strip_suffix(']')
                .ok_or_else(|| err(lineno, "unterminated section header"))?;
            if name.contains('.') {
                return Err(err(lineno, "nested sections are not supported"));
            }
            if name.is_empty() || !is_bare_key(name) {
                return Err(err(lineno, &format!("invalid section name '{name}'")));
            }
            if doc.sections.contains_key(name) {
                return Err(err(lineno, &format!("duplicate section '[{name}]'")));
            }
            doc.sections.insert(name.to_string(), TomlTable::default());
            current = Some(name.to_string());
            continue;
        }

        let (key, val) = line
            .split_once('=')
            .ok_or_else(|| err(lineno, "expected 'key = value'"))?;
        let key = key.trim();
        if !is_bare_key(key) {
            return Err(err(lineno, &format!("invalid key '{key}'")));
        }
        let value = parse_value(val.trim(), lineno)?;

        let table = match &current {
            None => &mut doc.root,
            Some(s) => doc.sections.get_mut(s).expect("section exists"),
        };
        if table.entries.insert(key.to_string(), value).is_some() {
            return Err(err(lineno, &format!("duplicate key '{key}'")));
        }
    }
    Ok(doc)
}

/// True for a non-empty bare key (`A-Z`, `a-z`, `0-9`, `_`, `-`).
fn is_bare_key(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Cut a `#` comment, ignoring `#` inside quoted strings.
fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            // inside a string: skip the escaped character
            b'\\' if in_str => i += 1,
            b'"' => in_str = !in_str,
            b'#' if !in_str => return &line[..i],
            _ => {}
        }
        i += 1;
    }
    line
}

/// Parse a scalar or array value.
fn parse_value(text: &str, lineno: usize) -> Result<Value, IoError> {
    if text.is_empty() {
        return Err(err(lineno, "missing value"));
    }

    if text.starts_with('"') {
        let inner = text
            .strip_prefix('"')
            .and_then(|t| t.strip_suffix('"'))
            .ok_or_else(|| err(lineno, "unterminated string"))?;
        let mut out = String::new();
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(_) => return Err(err(lineno, "unsupported escape sequence")),
                    None => return Err(err(lineno, "dangling escape sequence")),
                }
            } else {
                out.push(c);
            }
        }
        return Ok(Value::Str(out));
    }

    if text.starts_with('[') {
        let inner = text
            .strip_prefix('[')
            .and_then(|t| t.strip_suffix(']'))
            .ok_or_else(|| err(lineno, "unterminated array"))?;
        let inner = inner.trim();
        if inner.is_empty() {
            return Ok(Value::Array(Vec::new()));
        }
        let mut out = Vec::new();
        for part in inner.split(',') {
            let part = part.trim();
            if part.is_empty() {
                return Err(err(lineno, "empty array entry"));
            }
            out.push(parse_number(part, lineno)?);
        }
        return Ok(Value::Array(out));
    }

    if text == "true" {
        return Ok(Value::Bool(true));
    }
    if text == "false" {
        return Ok(Value::Bool(false));
    }

    if is_int_literal(text) {
        return text
            .parse::<i64>()
            .map(Value::Int)
            .map_err(|_| err(lineno, "integer literal out of range"));
    }
    Ok(Value::Float(parse_number(text, lineno)?))
}

/// True for an optionally signed digit string.
fn is_int_literal(text: &str) -> bool {
    let t = text.strip_prefix(['+', '-']).unwrap_or(text);
    !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit())
}

/// Parse a float literal (also used for array entries).
fn parse_number(text: &str, lineno: usize) -> Result<f64, IoError> {
    text.parse::<f64>()
        .map_err(|_| err(lineno, &format!("cannot parse number '{text}'")))
}

// ------------------------------------------------------------------
// benchmark case configuration
// ------------------------------------------------------------------

/// Input parameters of a single-band PPSC case, mirroring all fields
/// of the PPSC `case.inp` probe input.
#[derive(Clone, Debug, PartialEq)]
pub struct CaseConfig {
    pub nt: usize,
    pub ntau: usize,
    pub beta: f64,
    pub h: f64,
    pub itermax: usize,
    pub errmax: f64,
    pub iter_rtime: usize,
    pub kt: usize,
    /// Solver family of the case (`solver = "ppsc"`, the default,
    /// `solver = "xca"` or `solver = "tci"`) with its settings (`xca_*`,
    /// see [`XcaSettings::from_doc`]; `tci_*` and `rt_twotime_*`, see
    /// [`TciOptions::from_doc`], [`FormOptions::from_doc`] and
    /// [`TciRealtimeOptions::from_doc`]).
    pub solver: Solver,
    pub xca: XcaSettings,
    pub normalization: Normalization,
    pub tci_options: FormOptions,
    pub tci_fit: TciOptions,
    pub tci_realtime: TciRealtimeOptions,
    /// Optional bosonic modes `(omega_k, lambda_k^2)` attached through
    /// [`ImpuritySolver::set_boson_modes`]; both arrays must have the
    /// same length (`boson_omega` and `boson_lambda_sq`).
    pub boson_omega: Vec<f64>,
    pub boson_lambda_sq: Vec<f64>,
    /// Tolerance and rank cap of the two-time lines of the real-time
    /// steps (`rt_twotime_tol` default 1e-9, `rt_twotime_max_rank`
    /// default uncapped).
    pub rt_twotime_tol: f64,
    pub rt_twotime_max_rank: usize,
    /// Expansion order of the solver family: `Ppsc` 1 = NCA, 2 = OCA;
    /// `Xca` any order >= 1; `Tci` 1, 2 and 3.
    pub order: usize,
    /// OpenMP thread count of the C++ code; kept for input fidelity,
    /// the Rust solver is sequential.
    pub nomp: usize,
    pub store_pp: bool,
    pub linear_mixing: f64,
    pub read_eq_sym: bool,
    pub read_rt_sym: bool,
    pub read_state_from_file: bool,
    pub mu: f64,
    pub u0: f64,
    /// Onsite interaction `U(t)`: a constant (one element, broadcast
    /// downstream) or an explicit series.
    pub u: Vec<f64>,
    /// Onsite level `eps(t)`; same constant/series convention as `u`.
    pub eps: Vec<f64>,
}

impl CaseConfig {
    /// Parse a case configuration from TOML-subset source (the case
    /// file is flat: root-level keys).
    pub fn from_str(src: &str) -> Result<Self, String> {
        let doc = parse_toml(src).map_err(|e| e.to_string())?;
        Self::from_doc(doc.root())
    }

    /// Build the configuration from a parsed table.
    pub fn from_doc(t: &TomlTable) -> Result<Self, String> {
        Ok(Self {
            nt: t.get_usize("nt")?,
            ntau: t.get_usize("ntau")?,
            beta: t.get_f64("beta")?,
            h: t.get_f64("h")?,
            itermax: t.get_usize("itermax")?,
            errmax: t.get_f64("errmax")?,
            iter_rtime: t.get_usize("iter_rtime")?,
            kt: t.get_usize("kt")?,
            solver: t.get_solver("solver")?,
            xca: XcaSettings::from_doc(t)?,
            normalization: t.get_normalization("normalization")?,
            tci_options: FormOptions::from_doc(t)?,
            tci_fit: TciOptions::from_doc(t)?,
            tci_realtime: TciRealtimeOptions::from_doc(t)?,
            boson_omega: match t.get("boson_omega") {
                Some(_) => t.get_f64_vec("boson_omega")?,
                None => Vec::new(),
            },
            boson_lambda_sq: match t.get("boson_lambda_sq") {
                Some(_) => t.get_f64_vec("boson_lambda_sq")?,
                None => Vec::new(),
            },
            rt_twotime_tol: t.get_opt_f64("rt_twotime_tol")?.unwrap_or(1e-9),
            rt_twotime_max_rank: t
                .get_opt_usize("rt_twotime_max_rank")?
                .unwrap_or(usize::MAX),
            order: t.get_usize("order")?,
            nomp: t.get_usize("nomp").unwrap_or(1),
            store_pp: t.get_bool("store_pp").unwrap_or(false),
            linear_mixing: t.get_f64("linear_mixing")?,
            read_eq_sym: t.get_bool("read_eq_sym").unwrap_or(false),
            read_rt_sym: t.get_bool("read_rt_sym").unwrap_or(false),
            read_state_from_file: t.get_bool("read_state_from_file").unwrap_or(false),
            mu: t.get_f64("mu")?,
            u0: t.get_f64("U0")?,
            u: t.get_f64_vec("U")?,
            eps: t.get_f64_vec("eps")?,
        })
    }

    /// Apply the solver settings of the case to `solver`: the XCA
    /// settings, the TCI options and the two-time-line settings.
    pub fn apply_to(&self, solver: &mut ImpuritySolver) {
        if let Err(error) = self.try_apply_to(solver) {
            panic!("{error}");
        }
    }

    /// [`Self::apply_to`] as a `Result`: the bosonic modes are validated
    /// and installed through [`ImpuritySolver::set_boson_modes`].
    pub fn try_apply_to(&self, solver: &mut ImpuritySolver) -> Result<(), String> {
        solver.set_xca_settings(self.xca);
        solver.normalization = self.normalization;
        solver.tci_options = self.tci_options;
        solver.tci_fit = self.tci_fit;
        solver.tci_realtime = self.tci_realtime;
        solver.rt_twotime_tol = self.rt_twotime_tol;
        solver.rt_twotime_max_rank = self.rt_twotime_max_rank;
        if self.boson_omega.len() != self.boson_lambda_sq.len() {
            return Err(format!(
                "the boson_omega and boson_lambda_sq keys have {} and {} entries",
                self.boson_omega.len(),
                self.boson_lambda_sq.len()
            ));
        }
        if !self.boson_omega.is_empty() {
            let modes: Vec<(f64, f64)> = self
                .boson_omega
                .iter()
                .copied()
                .zip(self.boson_lambda_sq.iter().copied())
                .collect();
            solver.set_boson_modes(&modes)?;
        }
        Ok(())
    }
}

impl XcaSettings {
    /// Read the `xca_*` keys of a case (`xca_w_max`, `xca_eps`,
    /// `xca_compress`, `xca_hyb_tol`, `xca_tol`, `xca_maxiter`,
    /// `xca_normalization`, `xca_auto_w_max`); an absent key keeps its value
    /// of [`Self::DEFAULT`].
    pub fn from_doc(t: &TomlTable) -> Result<Self, String> {
        let d = Self::DEFAULT;
        Ok(Self {
            w_max: t.get_f64("xca_w_max").unwrap_or(d.w_max),
            eps: t.get_f64("xca_eps").unwrap_or(d.eps),
            compress: t.get_bool("xca_compress").unwrap_or(d.compress),
            hyb_tol: t.get_f64("xca_hyb_tol").unwrap_or(d.hyb_tol),
            tol: t.get_f64("xca_tol").unwrap_or(d.tol),
            maxiter: t.get_usize("xca_maxiter").unwrap_or(d.maxiter),
            normalization: t.get_normalization("xca_normalization")?,
            auto_w_max: t.get_bool("xca_auto_w_max").unwrap_or(d.auto_w_max),
        })
    }
}

impl FormOptions {
    /// Read the `tci_sites` and `tci_checks` keys of a case; an absent
    /// key keeps its value of [`FormOptions::DEFAULT`].
    pub fn from_doc(t: &TomlTable) -> Result<Self, String> {
        let d = Self::DEFAULT;
        Ok(Self {
            sites: t.get_opt_usize("tci_sites")?.unwrap_or(d.sites),
            checks: t.get_opt_usize("tci_checks")?.unwrap_or(d.checks),
        })
    }
}

impl TciOptions {
    /// Read the `tci_*` keys of a case (`tci_tolerance`, `tci_max_rank`,
    /// `tci_max_sweeps`, `tci_search`, `tci_rook_sweeps`, `tci_seed`);
    /// an absent key keeps its value of [`TciOptions::SOLVER_DEFAULT`].
    pub fn from_doc(t: &TomlTable) -> Result<Self, String> {
        let d = Self::SOLVER_DEFAULT;
        let out = Self {
            tolerance: t.get_opt_f64("tci_tolerance")?.unwrap_or(d.tolerance),
            max_rank: t.get_opt_usize("tci_max_rank")?.unwrap_or(d.max_rank),
            max_sweeps: t.get_opt_usize("tci_max_sweeps")?.unwrap_or(d.max_sweeps),
            search: match t.get("tci_search") {
                Some(_) => t.get_pivot_search("tci_search")?,
                None => d.search,
            },
            rook_sweeps: t
                .get_opt_usize("tci_rook_sweeps")?
                .unwrap_or(d.rook_sweeps),
            seed: t.get_opt_usize("tci_seed")?.unwrap_or(d.seed as usize) as u64,
        };
        out.validate()
            .map_err(|e| format!("the tci_* keys: {e}"))?;
        Ok(out)
    }
}

impl TciRealtimeOptions {
    /// Read the `tci_window` and `tci_degree` keys of a case; an absent
    /// key keeps the solver default (`None`).
    pub fn from_doc(t: &TomlTable) -> Result<Self, String> {
        Ok(Self {
            window: t.get_opt_usize("tci_window")?,
            degree: t.get_opt_usize("tci_degree")?,
        })
    }
}

// ------------------------------------------------------------------
// C++-aligned output formatting
// ------------------------------------------------------------------

/// C `%g` with 6 significant digits: the default formatting of a
/// `double` by C++ `std::ostream`, matched digit for digit (including
/// the two-digit exponent of the scientific branch), so that log
/// output can be diffed against the PPSC `run.log` references.
pub fn fmt_g6(x: f64) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    if x.is_nan() {
        return "nan".to_string();
    }
    if !x.is_finite() {
        return if x < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    // round to 6 significant digits first: the rounded exponent
    // decides the branch (e.g. 999999.6 -> "1e+06", like printf %g)
    let raw = format!("{x:.5e}");
    let (mant, e) = raw.split_once('e').expect("scientific format");
    let ev: i32 = e.parse().expect("exponent");
    if (-4..6).contains(&ev) {
        let prec = (5 - ev) as usize;
        let s = format!("{x:.prec$}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        let mant = mant.trim_end_matches('0').trim_end_matches('.');
        let (sign, ea) = if ev < 0 { ('-', -ev) } else { ('+', ev) };
        format!("{mant}e{sign}{ea:02}")
    }
}

/// `iter:  N err: X` convergence line (Matsubara iterations).
pub fn iter_line(iter: usize, err: f64) -> String {
    format!("iter:  {iter} err: {}", fmt_g6(err))
}

/// `START: iter:  N err: X` convergence line (start-window iterations).
pub fn start_iter_line(iter: usize, err: f64) -> String {
    format!("START: iter:  {iter} err: {}", fmt_g6(err))
}

/// `tstp:  N` progress line (real-time steps).
pub fn tstp_line(tstp: usize) -> String {
    format!("tstp:  {tstp}")
}

/// `dens, pp_mu = D, M` line printed by `normalize_ppgf`.
pub fn dens_pp_mu_line(dens: f64, pp_mu: f64) -> String {
    format!("dens, pp_mu = {}, {}", fmt_g6(dens), fmt_g6(pp_mu))
}

/// `pp_dens, pp_mu = D, M` line printed by `solve_atomic`.
pub fn pp_dens_pp_mu_line(dens: f64, pp_mu: f64) -> String {
    format!("pp_dens, pp_mu = {}, {}", fmt_g6(dens), fmt_g6(pp_mu))
}

/// `obs: tstp t n_up n_dn docc` local-observable line.
pub fn obs_line(tstp: usize, t: f64, n_up: f64, n_dn: f64, docc: f64) -> String {
    format!(
        "obs: {tstp} {} {} {} {}",
        fmt_g6(t),
        fmt_g6(n_up),
        fmt_g6(n_dn),
        fmt_g6(docc)
    )
}

// ------------------------------------------------------------------
// tests
// ------------------------------------------------------------------

#[cfg(test)]
#[path = "../tests/units/io/tests.rs"]
mod tests;
