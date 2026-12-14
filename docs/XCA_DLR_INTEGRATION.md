# 把 `xca_dlr` 接进 `solver.rs`：架构、约定与验证

本文记录 2026-12-01 这一期把 `src/xca_dlr` 接入 `ImpuritySolver` 的工作：`solver = "xca"`
走 DLR 引擎、`solver = "ppsc"` 走原生 NCA/OCA，两条路径的差别、验证数字、门禁处置和
还没做的部分；M1 是平衡态费米浴的接入，之后加了玻色线（WP6）与关联函数（WP7）。
实时 XCA 的讨论见 `docs/REALTIME_XCA_BATH.md`。

> 2026-12-13 路径更新：本文说的 `xca_dlr` 是平衡态 DLR 引擎，现在在 `src/xca/` 里
> （`src/xca_dlr/X` → `src/xca/X`，`xca_dlr::X` → `xca::X`；`linalg.rs` 提到了顶层的
> `src/linalg.rs`，参照数据的读取器与测试一起在 `tests/units/xca/`）；
> 桥接层 `src/xca_bridge.rs` → `src/xca/bridge.rs`；`src/solver.rs` 里的 XCA 接线
> （`XcaSettings`、`xca_matsubara`、G 与关联函数的入口）搬到了 `src/xca/impurity.rs`，
> `src/dmft.rs` 的 `run_equilibrium_xca_native` 搬到了 `src/xca/dmft.rs`；
> 实时部分 `src/xca_rt` 并入了同一个目录；库内重型门脚本改名为
> `scripts/xca_heavy_gates.sh`。指路引用已更新；标题、第 1 节和带日期的段落保留当时的名
> 字（第 1 节的 `src/xca` 指 2026-12-02 删除的旧模块）。新增内容见第 9 节。

> 2026-12-14 路径更新：弦图枚举提到了顶层，供 XCA 与新的 TCI 求解器共用：
> `src/xca/topology.rs` → `src/topology.rs`（公开模块，`xca::topology::X` →
> `topology::X`）；`src/xca/skeleton.rs` 的枚举部分 → `src/skeleton.rs`
> （库内可见：`Vertex`、`Line`、`lines`、`sigma1`、`sigma2`、`sigma_m`、`green1`、
> `green2`、`green_k`、`External`、`loops`，`xca::skeleton::X` → `skeleton::X`），
> 它的测试 → `tests/units/skeleton/tests.rs`；`src/xca/skeleton.rs` 只留 XCA 专属的
> 部分（`GreenK::chain`、`CorrelatorVertex`、`correlator_vertex`、`correlator_k`）。
> 带日期的段落里的旧路径保留当时的名字。

## 1. 结论

- `Solver::Xca` 的平衡态现在全部走 `xca_dlr`（1 阶是 NCA 等价、2 阶是 OCA 等价、3 阶
  起是 XCA 级数），不再调用旧的等距网格实现 `src/xca`；`src/solver.rs`、`src/dmft.rs`、
  `src/xca_bridge.rs` 里没有对 `crate::xca` 的引用。`src/xca` 已删除（2026-12-02）：`xca_rt` 用到的
  6 个拟合辅助函数搬到 `src/xca_rt/soe.rs`，拓扑枚举改用 `xca_dlr::topology`。
- `Solver::Ppsc` 的代码路径一行没改；它的一般测试与重型门的计数、数值都不变。
- 在 NCA/OCA 的层级上，新路径与原生核在单带、两带（含复厄米 `H_loc`）上一致到原生核
  的网格离散误差（单带 G 5e-9，两带 5e-8，网格加密后按 h² 下降）；在 TRIQS/xca 的参考
  算例上，经 `Solver::Xca` 得到的解与 `xca_dlr` 直接用参考输入算的解一致到 4e-11。
- 代价：平衡态每次 DMFT 迭代都把杂质求解到自洽（原来每次只做一步赝粒子迭代），所以
  对 C++ PPSC 参考的逐迭代轨迹不再逐位一致，只有收敛解一致（实测 1e-8 到 1e-7）。
  `tests/ppsc_ref` 的 XCA 门因此改成"收敛量在 1e-6 内一致、轨迹只报告"。
- 三带是例外：参考所在的 Matsubara 网格（ntau = 64）本身带 3.5e-5 的网格误差（双占据），
  所以三带门改成"在这个误差之内断言 + 断言 DLR 解是原生核的网格收敛极限"，另加一道 Xca 对
  原生核同在 ntau = 256 上的重型门。两带、三带的 OCA 级孪生门同理：参考是粗网格上的原生
  OCA，按实测偏差定绝对带（两带带自校准；三带的自校准太贵，用实测行核对带），见第 5、6 节。
- 玻色线（Holstein）：`set_boson_bath` 之后 `Solver::Xca` 的 1、2 阶与原生
  NCA/OCA + Holstein 一致到网格离散误差（G 5.7e-9 / 6.2e-9，Σ 2.1e-9 / 2.4e-9），
  `tests/holstein_dimer` 的 5 个 Xca 测试对 ED 通过，XCA(2) + Holstein 的误差与原生
  OCA + Holstein 相同（4.573e-3）。2026-12-10 起玻色线进入任意阶（此前引擎从 3 阶起拒绝
  玻色浴），并修正了关联函数路径里含玻色线骨架的两处缺陷：跨越左右两半的玻色线，负极点
  的核少了周期性因子 exp(omega beta)；配对符号应当只数费米线（与自能路径同一条规则）。
  此前所有的门只看 1、2 阶的 G，而 G 在这两阶没有带玻色内部线的骨架，所以都碰不到它们。
  两道门：`holstein_atom_density_correlator_is_constant`（默认层，约 2 秒：原子极限 `V = 0`
  的 `<T n(tau) n(0)>` 必须与 tau 无关，`g = 0.05` 时网格上的起伏逐阶为
  9.7e-5 → 6.1e-7 → 3.1e-9）与 `holstein_dimer_xca3_xca4_vs_ed`（重型门，约 11 秒：
  二聚体上 G 的 3、4 阶对含声子 ED，最大偏差 3.832509e-4、8.070901e-5；连同 1、2 阶是
  4.020649e-2 → 4.573012e-3 → 3.832509e-4 → 8.070901e-5）。实时路径的 3 阶及以上自 2026-12-11
  起也接受玻色浴（链式求值器；此前拒绝）：门是 `tests/units/xca/tests.rs` 里参照递归与链式求值器
  对本引擎的 `recursion_holstein_matches_xca_dlr_on_the_matsubara_axis`、
  `green_loop_holstein_matches_xca_dlr_on_the_matsubara_axis`、
  `chain_loops_with_phonons_match_the_reference`，以及对含声子 ED 的实时孪生
  `holstein_dimer_realtime_xca3_vs_ed`（重型门，约 25 分钟；淬火误差 1.588e-3，1、2 阶是
  4.380e-2、8.651e-3）。详见 `docs/REALTIME_XCA_BATH.md` 第 13 节。
  2026-12-12 补：实时 2 阶两时核对玻色 G 闭环的符号规则已修正（在偶数扇区闭合的闭环此前
  反号，由含声子 ED 判定），门是 `two_band_atom_realtime_xca2_density_phonon_vs_ed`
  （重型门，约 4 分钟），见第 6 节与 `docs/REALTIME_XCA_BATH.md` 13.4 节的更新。
  2026-12-13 补：原生 OCA 路径（`Solver::Ppsc`，`src/ppsc/oca.rs`）的 G 单线顶点图在
  玻色线上的两处因子已按含声子 ED 修正。门：
  `two_band_atom_equilibrium_native_oca_density_phonon_vs_ed`（默认层）与
  `two_band_atom_realtime_native_oca_density_phonon_vs_ed`（重型门，约 3 分钟）。
  见第 6 节与 `docs/REALTIME_XCA_BATH.md` 13.4 节的更新。
  2026-12-13 补：`Solver::Xca` 平衡态解的 Matsubara 轴接口（`get_gf_iw`、
  `get_sigma_iw`、极点形式 `get_gf_poles`）由 `tests/units/xca/impurity_tests.rs` 的四
  条默认层测试验证：原子极限 1–3 阶对闭式，二聚体上对 ED 的 Lehmann 和逐阶收敛。
  极点形式不能当谱函数用，谱函数入口没有加（第 9.2 节）。
- 一般算符的单时间关联函数 ⟨T A(τ)B(0)⟩：算符用算符串给出（与 `LocalHamiltonian::Terms`
  同一种表示），缺省集合 S_z–S_z、S_+–S_−、n–n（多带加 n_a–n_b）；对 TRIQS/xca 的
  Hubbard 原子参考 1.3e-10 / 6.5e-10（1、2 阶），对 ED 的误差 9.08e-2 → 3.98e-2（与
  `xca_dlr` 自己的数字相同）。2026-12-11 更正：偶算符（`n`、`S_z`、`S_+`…）的关联函数，配对符号
  只数内部费米线，外部那一对不算（上游把外部顶点标成玻色）；此前一律按奇算符（`c`、`c†`）的规则
  把外部线也计入，带杂化线时 `<T n(τ)n(0)>` 在 τ≠0 处丢掉常数 ⟨n↑⟩⟨n↓⟩（Hubbard 二聚体上 n–n
  对 ED 的偏差在 2、3 阶是 2.7e-1、2.6e-1，修正后 4.7e-2、5.9e-3，4 阶 3.8e-4）。V = 0 时两条
  规则相同，G 是奇算符的关联函数，所以原有的门都没碰到它。门：`hubbard_dimer_correlators_vs_ed`
  （默认层）、`holstein_dimer_correlators_vs_ed` 与 `density_coupled_dimer_xca1_to_xca4_vs_ed`
  （重型门），见第 6 节。
- 求解器之间的独立性（规则）：NCA/OCA 与 XCA 互不依赖，也不能互相等同。`nca.rs`/`oca.rs`
  是独立的原生实现，`xca_dlr` 不调用它们（反之亦然），各阶由 `xca_dlr` 自己的求值器独立
  求值。XCA(1)/XCA(2) 的结果与 NCA/OCA 一致到网格误差，这是对标结论，不表示它们就是
  NCA/OCA。引用 `nca.rs` 里定义的数据类型（`Hybridization`、`GfVertex`、`BosonBath`）
  不算依赖。
- 主流路径只有经过 `pp_step` 的适配器路径：对所有求解器、所有带数都适用，并给实时部分
  提供状态。DLR 原生 DMFT 驱动（`run_equilibrium_xca_native`）不是生产路线，只保留作
  单带验证用（见第 2 节）。

## 2. 架构

三层，接口与驱动不变：

1. **选择器与驱动**（`src/solver.rs`、`src/dmft.rs`、`src/io.rs`）：`ImpuritySolver::with_solver`
   选家族；`pp_step(MATSUBARA)`、`run_equilibrium*`、`run_start_window*`、`run_realtime*`
   的用法不变。
2. **桥接层** `src/xca/bridge.rs`（新）：
   - `Model`：把 `HilbertSpace` 与 `LocalHamiltonian` 散布成 `xca_dlr` 要的整块
     `H_loc` 与基本算符矩阵（`H_loc` 复用 `ed::hamiltonian_at`，`c_a` 由 `hs.ops`
     按态位掩码拼装）；
   - `evaluate`：`xca_dlr` 的函数在任意时刻求值；
   - `hybridization_on_grid` / `hybridization_on_basis`：nQIST 的杂化通道
     （每条一个标量 Δ）拼成 n×n 的 Δ(τ)，再用最小二乘拟合到 DLR 基
     （`ImTimeOps::fit_coefs`，`src/xca/imtime.rs` 新增）；
   - `Engine`：构造时就是原子态；`solve` 走"通道 → 基 → 可选压缩 → `xca_dlr` 自洽
      求解"；`write_back` 把 𝒢、Σ 求值回 ntau 网格；`pp_mu = e₀ + η₀ − η`；
   - `boson_on_basis`：nQIST 的 `BosonBath`（`d0`、`d0_cc`、顶点块）到 `xca_dlr` 的
      玻色浴：每条传播子在 ntau 网格上拟合成单个 Einstein 模式（`BosonLine::fit_einstein`，
      精确数据到舍入水平；其它形状报错），顶点块按扇区放到 Fock 块上；
   - `Operator`：一般算符，算符串的和编译成"每个扇区映到哪个扇区、矩阵是什么"；
      `default_correlators` 是缺省集合；`Engine::correlator_on_grid` 求值到 ntau 网格，并把
      `xca_dlr` 的约定（−⟨T A B⟩，与 G 同号）翻成物理的 ⟨T A(τ)B(0)⟩。
3. **`xca_dlr`** 只加了通用能力：任意采样点拟合 DLR 系数；带横线算符在不杂化的
   flavor 上是零算符时按算符自身的块结构跳过路径（原来报错）；自洽不收敛时的报错
   带最后五步的差值；玻色线（`src/xca/boson.rs`）：每条线是一个额外的"flavor"
   `n + j`、自成一类、只走前向（nQIST 的 `d0` 与 `d0_cc` 是两条通道，各带 ½），核函数
   表没有费米函数（`K_B(τ, ω) = e^{−ωτ}`，`K_B(0) = 1`），所以 TRIQS/xca 的分离规则
   原样适用；符号：1 阶与费米线相同，2 阶的交叉因子 (−1)^m 只在两条线都是费米线时
   出现（对应原生两线图的前置因子 i²(−1) 对 i²(−1)(−1)），关联函数那边不需要额外符号。

`pp_step` 在 Matsubara 步、`Solver::Xca` 下走 `xca_matsubara`：引擎解到自洽，写回
`pp_g`、`pp_sigma`、`pp_mu`、密度矩阵，返回与原生相同格式的 `dens, pp_mu = ...` 日志行。
`update_sigma(MATSUBARA)` 在 Xca 下报错（没有单独的 Matsubara 更新）；`get_spgf_mat`
用上一次 Matsubara 步的浴求值。

### DLR 原生 DMFT 驱动

`run_equilibrium_xca_native`（`src/dmft.rs`）把格子 Dyson 步 `Δ_c = t² G_loc[bath_map[c]]`
与线性混合都放在 DLR 系数空间里做（`G(τ) = Σ g_k K(τ, ω_k)` 的系数也是
`G(iν) = Σ g_k/(iν − ω_k)` 的系数），不需要网格上的 Δ、也不需要拟合；收敛解写回求解器，
并返回与 `run_equilibrium_multi` 相同结构的 `(EquilibriumLog, Gloc, Delta, Delta_cc)`，
可以直接进 `run_start_window_multi`。`bath_map = [0, 1]` 是顺磁 Bethe，`[1, 0]` 是双浴
AFM 交叉映射。

这条路径**不是生产路线**（2026-12-01 决定）：它只对 XCA 单带有效，全仓库只有它自己的
两个测试调用它，也不推广到多带。保留它的唯一目的是给适配器路径里"网格中转 + 拟合 Δ"
这一步提供一个不经过拟合的单带参照（`native_dmft_matches_the_adapter`、
`native_dmft_matches_the_xca_dlr_driver`）。

## 3. 用法

配置（TOML）：

```toml
solver = "xca"      # 或 "ppsc"（缺省）；其它值报错
order = 2
xca_w_max = 10.0    # DLR 截止，缺省 10
xca_eps = 1e-10
xca_compress = true # 仅 2 阶及以上：把杂化压到 xca_hyb_tol 个极点（adapol），失败则退回完整基
xca_hyb_tol = 1e-10 # DMFT 驱动会把它设成 0.1 × errmax
xca_tol = 1e-10     # 杂质自洽的收敛判据
xca_maxiter = 200
xca_normalization = "classic"  # 每次自洽迭代的归一化方案，见下
```

程序接口：`ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Solver::Xca, order, hs, ham)`，
然后 `solver.set_xca_settings(XcaSettings { ..XcaSettings::DEFAULT })`。任意厄米 `H_loc`
经 `LocalHamiltonian::from_fock_matrix(hs, &matrix, nt)`（或 `from_terms`）进入。

Holstein：与原生一样 `solver.set_boson_bath(Some(bath))`，之后任意阶的 `pp_step(MATSUBARA)`
与 `get_spgf_mat` 自动带上玻色线；3、4 阶的验证是 `tests/holstein_dimer` 的
`holstein_dimer_xca3_xca4_vs_ed`。玻色浴必须是单个 Einstein 模式。

关联函数（`Solver::Xca`，上一次 Matsubara 步的解）：

```rust
// 物理的 <T A(tau_m) B(0)>：一行一个 tau_m（m = 0..=ntau），一列一对 (A, B)
let corr = solver.get_correlator(&[&a_tau, &b_tau], &[&a_0, &b_0])?;
// 缺省集合：(名字, 一行一个 tau_m)
for (name, values) in solver.get_default_correlators()? { /* ... */ }
// 算符：算符串的和，(系数, [(模式, 是否产生), ...])，从右向左作用
let op = Operator::from_terms(&hs, &[(Complex::ONE, vec![(mode, true), (mode, false)])])?;
```

现成的有 `Operator::number`、`density`、`density_of`、`spin_z`、`spin_flip(down)`；示例
`examples/xca_equilibrium_correlators.rs`。

统计性质：一组关联函数里的算符必须同为奇（`c`、`c†`）或同为偶（`n`、`S_z`、`S_+`…），由块的
粒子数变化判定（`Evaluator::correlator_is_fermionic`），混用报错。配对符号只数费米线：奇算符的
关联函数把外部那一对算作一条费米线，偶算符的不算。

实时的双时关联函数（`ImpuritySolver::get_correlator_tstp`、`get_default_correlators_tstp`，1 阶到求解器的阶数
都走实时链式求值器）：第 0 步的左混合分量与这里 `get_correlator` 的值一致（门实测至多 3.6e-7）；入口、分量
约定与门见 `REALTIME_XCA_BATH.md` 第 14 节。

两条要求：

- **网格分辨基**：`ntau ≥ β · xca_w_max`。比率 1.0 时 Δ 的拟合误差约 1e-11，0.625 时
  3e-8，放宽 SVD 截断无济于事。检查在 `Engine::solve`（不在构造函数里），所以可以
  先 `set_xca_settings` 调低 `w_max` 再走 Matsubara 步。
- **截止覆盖传播子的能级差**：赝粒子传播子含 `e^{−(E−E₀−η₀)τ}`，最大的能级差
  `R = max(E − E₀ − η₀)`（单带半满约 U/2，两带密度型约 2U）超出 `w_max` 时基表示不了它。
  引擎自检：`Engine::level_hint` 在 1 阶 `R > 1.2 w_max`、2 阶起 `R > 0.95 w_max` 时给出警告
  （`Engine::solve` 每个引擎只打印一次，`run_equilibrium_xca_native` 也打印），内容含 `R`、`w_max` 与
  建议值（1 阶 `xca_w_max ≥ R`，2 阶起 `≥ 1.05 R`，`ntau` 随之）。1 阶的阈值来自实测（两带 U = 15、
  J = 0.6，R = 30.03，β = 1；解的偏差相对 `w_max = 40` 的解）：

  | R / w_max | ≤ 1.0 | 1.11 | 1.2 | 1.25 | 1.31 | 1.37 | 1.43 | ≥ 1.5 |
  |---|---|---|---|---|---|---|---|---|
  | 自洽迭代 | 5 次收敛 | 5 次 | 5 次 | 5 次 | 5 次 | 113 次 | 78 次 | 不收敛（残差 6e-10 到 8e-5） |
  | 解的偏差 | 2.1e-10 | 1.2e-9 | 3.7e-9 | 1.2e-8 | 3.7e-7 | 4.8e-7 | 1.5e-7 | — |

  β = 5（R = 28.95）：1.38 以内 7 次收敛（偏差到 2.3e-8），1.45 起不收敛。单带 U = 15（R = 8.19）收敛到
  比值 1.64（偏差 3.5e-7），2.05 起不收敛。prb96（U = 15、β = 1）在默认 `w_max = 10`（比值 3.0）下不收敛，
  `w_max = 30`（比值 1.001）5 次迭代收敛、偏差 2.1e-10，不触发警告。默认的 10 覆盖单带半满的 U = 15；
  多带大 U 按警告调高 `xca_w_max`。三带密度型 U = 3、J = 0.4（`tests/ppsc_ref` 的算例，R = 11.25）在默认
  `w_max = 10` 下比值 1.125，是原生核的网格收敛极限（原生 ntau 512 时离它 6e-10），不触发警告；阈值因此
  定在 1.2（扫描里偏差到 1e-8 的地方），而不是 1.1。

  2 阶的阈值来自同一个三带算例在 Bethe 浴上的平衡态 DMFT（`tests/ppsc_ref` 的 OCA 算例，容差 1e-10）：
  `R = 1.125 w_max`（默认 `w_max = 10`）、`1.07`、`1.0` 时自洽从第 3、4 次 DMFT 迭代起停在 `3e-10` 的
  平台——前几次迭代 9–10 次收敛，出问题的那次先每步一个多数量级地降到 1e-9，再在 2–5e-10 上停住
  （η 每步动 1e-9、不收敛）；与 ntau 无关（64 与 128 相同）；把容差放到 1e-9 只是让平台过线
  （末差 1.7e-10 到 6.2e-10）；eps = 1e-12 更糟（第 3 次迭代停在 5e-6）。`R = 0.94 w_max`
  （`w_max = 12`，ntau 64）、`0.87`、`0.75` 时每次 9–11 次迭代收敛、末差 1e-12 到 6e-11。所以 2 阶起
  要求 `w_max ≥ 1.05 R`；默认的 10 对这个三带算例只够 1 阶，2 阶的孪生门用 `w_max = 12`。
- **截止覆盖浴的结构**：`Engine::cutoff_hints` 比较 Δ 在网格上的最小二乘拟合与基的重构
  （`hybridization_fit_residual`，相对 Δ 最大幅度的残差），超过 `100 xca_eps` 时警告。实测
  （β = 5、`w_max = 10`、ntau = 50）：浴极点在 0.8 / 1.0 / 1.1 / 1.2 / 1.5 / 2 / 3 倍 `w_max` 处的相对残差
  为 1.0e-11 / 8.0e-13 / 2.2e-9 / 2.0e-8 / 6.9e-7 / 9.9e-6 / 6.8e-5，比值约 1.17 以上的浴极点会被报出来。

可选的自动选取（默认关闭）：`XcaSettings { auto_w_max: true, .. }`（配置键
`xca_auto_w_max`）让截止自己盖住模型的最大能级差：取 `max(w_max, 1.2 R)`，只抬不降，
并以网格能分辨的上限 `ntau / β` 为界；实际采用的截止记在 `ImpuritySolver::xca_w_max`。
余量取 1.2 而不是警告里建议的 1.05：`R / (1.05 R) = 0.952` 仍超过 2 阶起的警告线
0.95，而 1.2 给出 0.83，落在上面实测能收敛的区间（0.94 以内）。网格不够时截止停在
`ntau / β`，原有的警告照旧给出。新建求解器时用
`ImpuritySolver::xca_grid_for(&hs, &ham, order, beta, w_max)` 直接得到配套的
`(w_max, ntau)`（`ntau = ceil(β w_max)`），交给 `with_solver` 与
`XcaSettings { w_max, .. }`。三带密度型 U = 3、J = 0.4（R = 11.25，β = 5，2 阶）：
ntau 128 时取 13.5，ntau 64 时以网格为界取 12.8（比值 0.879，不再警告），ntau 50 时
保持 10 与警告；`xca_grid_for` 给出 `(13.5, 68)`。默认关闭：不设置时就是上面的行为，
截止、警告与数字同前。
在 prb96 的模型上（两个轨道，U = 15、J = 0.6，β = 1，R = 30.03）：默认截止下平衡态
DMFT 循环因赝粒子自洽 200 次迭代不收敛而失败，`tests/ppsc_ref` 的那道门因此手工设
`w_max = 30`；打开开关后在同一网格（ntau = 200）上截止升到 36.04，循环 32 次迭代收敛，
与手工设 30 的结果一致（迭代数相同，末差 8.931e-9）。门：
`auto_w_max_converges_where_the_default_cutoff_fails`。

归一化方案 `xca_normalization`（TRIQS/xca 的 `normalization`）：每次自洽迭代里怎样把 η 调到
`−Tr 𝒢(β) = 1`。

| 值 | 做法 |
|---|---|
| `classic`（缺省） | 在当前 η 处解 Dyson 方程，再按 `ln Z / β` 缩放传播子并更新 η |
| `root` | 固定本次迭代的自能，用 Halley 法解 `Z(η) = 1`，再在那里解 Dyson 方程 |
| `ode+root` | 先沿自能的绝热开关 `αΣ`、`α: 0 → 1` 用 RK23 对 η 积分跟踪根，再 `root` |
| `ode+classic` | 同上，末端改成 `classic` |
| `odeG+root` | 延拓时对传播子积分（而不是对 η），再 `root` |
| `odeG+classic` | 同上，末端改成 `classic` |

低温时（βη ≫ 1）根离原子值 η = 0 很远，Dyson 方程的解在那里按 `e^{βη}` 增长、`Z` 病态：
`root` 从 η = 0 起步不收敛，Matsubara 步报错；四个 `ode*` 方案稳健。不做末步求根的两个
`ode*+classic` 方案里，η 保留延拓积分的相对误差（RK23 的 `rtol = 1e-3`，实测 1e-5）。

程序接口里对应 `XcaSettings::normalization`。

## 4. 约定

- **flavor 与 Fock 态**：nQIST 的 Fock 态是位掩码 `bit = spin·norb + orb`，`xca_dlr`
  的 Fock 态下标就是它，`xca_dlr` 的 flavor `a` 就是 nQIST 的模式 `a`；`xca_dlr` 的
  块就是 nQIST 的扇区。杂化线"产生 flavor a、湮灭 flavor b"对应 Δ 的 (a, b) 元。
- **η 的符号**：两边自洽都收敛，但 nQIST 的 `pp_mu = e₀ + η₀ − η`（`η` 是 `xca_dlr`
  自洽解出的偏移）。用 KadanoffBaym 自己的 `pseudo_dyson_mat` 做判定实验：`e₀ + η₀ + η`
  差 3.97，`e₀ + η₀ − η` 差 5.5e-9。
- **flavor 重排要带 Jordan–Wigner 符号**：把模式从一种顺序换成另一种顺序时，H_loc 与
  基本算符都要用对角符号 `(−1)^(占据模式对的逆序数)` 共轭；只置换态的下标会改掉跃迁
  矩阵元的符号（e_g 金属涡从"轨道优先"换到 nQIST 的"自旋优先"时，不带符号 η 差
  6.4e-3，带了以后一致到 1e-11）。
- **零杂化**：某个 flavor 完全不杂化时 `f̄` 是零算符，求值器按算符自身的块结构跳过
  这些路径（单 flavor 弱杂化 eps = 1e-7 的极限：差 2.4e-8 / 1.0e-7）。

## 5. 验证

全部是 debug 构建、默认层，除注明外。

| 检验 | 结果 |
|---|---|
| 散布模型：10 个算例（5 模型 × 2 扇区类别）的块与扇区逐一相同；算符逐元素等于 Jordan–Wigner | 通过 |
| 原子极限：`e₀ + η₀` 对 `pp_mu` 1.8e-15；闭式重构对 nQIST 4.1e-15；DLR 插值 4.1e-10 | 通过 |
| 通道 → Δ 适配 | 逐元素相等 |
| Δ(τ) → DLR 系数拟合 | 张成空间内的函数 2.1e-15；采样的杂化 1.0e-11 到 8.7e-10 |
| 引擎对原生 NCA / OCA（单带，ntau 256） | G 4.97e-9 / 5.19e-9，ρ 3.6e-10 / 5.7e-10，pp_mu 5.9e-10 / 6.7e-10 |
| 写回后用 KB 的 Dyson 方程重现 𝒢 | 5.5e-9 |
| 经 `ImpuritySolver::pp_step`（单带） | G 4.9e-9 / 5.1e-9 |
| 两带，1 阶 | G 4.7e-8（ntau 256）、1.07e-9（512）；ρ 2.0e-9 |
| 两带，2 阶（重型门，release） | ntau 128：2.2e-6 / 1.3e-7 / 1.9e-7；ntau 256：6.0e-8 / 2.8e-9 / 3.8e-9 |
| 复厄米 `H_loc`（轨道间带相位的跃迁），Ppsc(1) 对 Xca(1) | G 4.7e-8，ρ 2.0e-9，pp_mu 3.6e-9 |
| 参考算例 Hubbard 原子 β=50（1、2 阶）对 `xca_dlr` 直接解 | G 9.2e-12 / 2.1e-11，pp_mu ≤ 1.0e-11 |
| 参考算例 e_g 金属涡 β=8（4 flavor，轨道间非对角杂化，flavor 置换）1 阶 | G 2.2e-11，pp_mu 1.2e-11 |
| 原生 DMFT 驱动对适配器（半满 U=5，β=5；1、2 阶；AFM 交叉映射） | Gloc/Δ ≤ 2.4e-10，ρ ≤ 4.7e-11，pp_mu ≤ 1.2e-10；AFM 磁化 −0.387 |
| 原生 DMFT 驱动对 `xca::dmft::BetheDmft`（参考算例 U=6，β=10，Λ=200） | G 1.2e-10（release 0.6 秒，重型门） |
| `xca_dlr` 默认组 | 54 通过 / 0 失败 / 10 忽略（原 49 个全不变；拟合 5 个、玻色线 1 个） |
| lib 套件（分派后的代码） | 288 通过 / 0 失败 / 29 忽略；M1 回归 291 通过 / 0 失败 / 31 忽略 |
| Holstein：引擎对原生 NCA / OCA + Holstein（单带，ω₀ = 0.7，g = 0.5，ntau 256） | G 5.7e-9 / 6.2e-9，Σ 2.1e-9 / 2.4e-9，ρ 2.0e-9 / 3.0e-9，pp_mu 1.4e-9 / 1.9e-9 |
| `tests/holstein_dimer`（5 个 Xca 测试对 ED，含实时、V 标度、耦合归一化扫描） | 12 通过 / 0 失败；XCA(2) + Holstein 对 ED 4.573e-3（原生 OCA 4.5728e-3） |
| `tests/ppsc_ref` 的两个 Holstein Xca 门（DLR 模式） | 通过：平衡态迭代 18 对参考 15；OCA 细网格 27 对 20（只报告） |
| 关联函数：(c, c†) 的关联函数对 −G | 0（逐位）；缺省集合对显式请求 0 |
| 关联函数：S_z–S_z、S_+–S_−，Hubbard 原子 β=50（Λ = 1000，ntau 1024）经 `Solver::Xca` | 对 TRIQS/xca 1.3e-10 / 6.5e-10（1、2 阶）；对 ED 9.08e-2 → 3.98e-2 |
| 三带 Bethe 基本算例（U = 3，J = 0.4，β = 5，1 阶）的平衡态双占据：原生核在各 Matsubara 网格上离 DLR 值的距离 | ntau 64：3.46e-5（即参考值自身的误差），96：3.0e-5，128：1.03e-6，256：4.8e-8，512：6e-10；DLR 值不随网格（64 对 256：1e-10）与截止（w_max 20 对 50：2e-8）变 |
| Xca 对原生核同在 ntau 256（平衡态、START、实时；重型门，release 53 秒） | 平衡态 d 4.8e-8、n 6.3e-10；START n 8.9e-7、d 1.6e-8、Q 3.0e-7；实时行在 `obs` 行的打印分辨率 |
| 归一化方案经 `ImpuritySolver`（TRIQS/xca 的 hubbard/beta50：Hubbard 原子 U = 4 半满，浴能级 ±1、V = 1，β = 50，`βη = 35`；ntau 512、w_max = 10，1 阶；release 4.6 秒） | classic 13 次迭代（TRIQS 13），pp_mu 对 TRIQS/xca 的 classic 解 1.6e-10；ode+root / odeG+root 18 次（TRIQS 17）1.85e-10，G 对 classic 解 5.7e-12；ode+classic 1.1e-5、G 7.2e-6；odeG+classic 3.5e-10、G 1.1e-10；root 从 η = 0 起步报 Halley 不收敛。延拓方案的迭代数至少比 classic 多 2（方案静默跑成 classic 时失败） |
| w_max 自检（`level_differences_beyond_the_cutoff_are_reported`、`bath_structure_beyond_the_cutoff_is_reported`） | 两带 U = 15（R = 30.03）：w_max 10 / 20 / 25 警告，27 / 30 不警告，经 `ImpuritySolver` 相同；三带 U = 3（R = 11.25，比值 1.125）在默认截止不警告；浴极点 20 在 w_max 10 下残差 9.85e-6、报告，极点 5（1.4e-11）与 w_max 30（3.1e-11）不报告；现有算例 0 条警告；同一三带算例在 2 阶：w_max 10（1.125）、11.25（1.0）警告，12（0.94）、15（0.75）不警告，经 `ImpuritySolver` 相同（2 阶的阈值改回 1.2 时失败）；把两个阈值各放宽一到七个数量级后两道测试都失败 |

`tests/ppsc_ref` 的 XCA 门在 DLR 模式下的实测：收敛迭代的分量 2.0e-8（第 1、2 次迭代
的分量 1.4e-2，只报告）、`pp_mu` 1.5e-8、实时观测量 1.0e-7、实时分量 1.0e-8；界限
统一 1e-6。prb96 光抽运门在机器精度下通过（`w_max = 30`）。

三道门对着粗 Matsubara 网格上的 C++ 参考，偏差就是参考自身的网格误差，所以只在
这个误差之内断言（`Tol::REF_GRID.scaled(s)`：s × 1e-6，只用绝对带——相对分支会让
n、Q 这类量级为 1 到 4 的观测量比标称带松 30 倍），轨迹只报告；前两道各带一条“DLR 值是
原生核的网格收敛极限”的自校准，第三道的自校准太贵，用实测行核对带：

| 门 | s | 对参考的实测偏差 | 自校准（断言） |
|---|---|---|---|
| `three_band_xca_matches_reference`（1 阶；参考在 ntau 64） | 2000 | START 窗口与实时行的 n 1.16e-3，实时 Q 3.9e-4，平衡态 d 3.46e-5 | 原生核从 ntau 64 加密到 128 后离 DLR 值从 3.46e-5 降到 1.03e-6（至少近 20 倍且在 5e-6 内） |
| `two_band_xca_oca_matches_reference`（2 阶；参考在 ntau 64；重型门） | 500 | 实时行 2.3e-4，平衡态 E_int 2.04e-4，Q/n/m/n1/n2 ≤ 2e-12，迭代数 35 对 34 | 原生 OCA 的平衡态 E_int 离 DLR 值：ntau 64 上 2.01e-4，ntau 128 上 6.5e-6（至少近 16 倍且 128 上 ≤ 2e-5） |
| `three_band_xca_oca_matches_reference`（2 阶；参考在 ntau 40，门在 ntau 64、`w_max = 12`；重型门，5.7 小时，几乎全是原生核的实时段） | 轨迹 5000，平衡态行 300（`ThreeBandCase::eq_scale`） | 实时行 n 3.08e-3、Q 1.02e-3，START 行 n 1.36e-3，平衡态 d 1.70e-4、n 6e-11，m ≤ 2e-12，迭代数 39 对 33 | 无：原生 OCA 在 ntau 128 上一次自洽要 2852 秒，整个平衡态要一天。默认层的 `three_band_xca_oca_bands_cover_the_measured_rows` 用实测行核对带——门自己的带全部接受，1 阶门的带（2000）拒绝实时 n，150 的平衡态带拒绝 d，带相对分支时 n 在任何带下都通过 |

有牙：两带门按 DLR 容差（s = 1）断言时在平衡态 E_int 处失败；自校准改拿 1 阶的 DLR
值时失败（NCA 的 E_int 离原生 OCA 0.178，不随网格靠近）；三带门的自校准在杂质自洽
容差放宽到 1e-3 时失败。三带 OCA 门的三处扰动（`REF_GRID` 的相对分支打开、轨迹带改成
2000、平衡态带改成 150）各让核对带的那道测试在对应的行上失败。

### 平衡态耗时：`Solver::Xca`（DLR 引擎）对 `Solver::Ppsc`（原生核）

同一机器、release、单线程，一次自洽的平衡态杂质解（β = 5，半满 Bethe 浴、半带宽 1；两条路线用同一个
虚时网格和同一个收敛判据：相邻两次迭代 G 的最大变化小于 1e-10）。单带 U = 5，两带、三带 Kanamori
U = 3、J = 0.4。时间取 5 次重复里最好的一次（单次超过 3 秒的只跑一次）。测量时机器同时在跑重型门队列
（ntau 64 段负载约 7/18，128 段 6.5 → 2，256 段约 2）；两条路线在同一个算例里前后紧挨着计时，相对比较
公平，绝对值可能偏慢百分之几。程序在仓库之外（`/tmp/opencode/nqist_ckpt/xca_int/timing_eq`，对仓库
路径依赖，不改生产代码）。

同一个网格（C++ 参考网格 ntau = 64）：

| 带数 | 阶 | Xca | Ppsc | 迭代数 | max\|G_xca − G_ppsc\| |
|---|---|---|---|---|---|
| 1 | 1 | 2.9 ms | 3.2 ms | 8 | 8.3e-6 |
| 1 | 2 | 13.7 ms | 121 ms | 8 | 8.5e-6 |
| 2 | 1 | 21 ms | 14 ms | 10 | 1.6e-5 |
| 2 | 2 | 0.93 s | 9.3 s | 10 | 2.0e-5 |
| 3 | 1 | 0.22 s | 0.086 s | 10 | 2.1e-5 |
| 3 | 2 | 54.5 s | 566 s | 10 | 3.6e-5 |

同一个精度（原生核要加密网格才逼近 DLR 解；括号里是 max\|G_xca − G_ppsc\|）：

| 带数 | 阶 | ntau 128：Xca / Ppsc | ntau 256：Xca / Ppsc |
|---|---|---|---|
| 1 | 1 | 4.4 ms / 13 ms（1.9e-7） | 4.8 ms / 31 ms（4.3e-9） |
| 1 | 2 | 15.8 ms / 724 ms（2.0e-7） | 13.8 ms / 4.1 s（4.5e-9） |
| 2 | 1 | 28 ms / 54 ms（4.8e-7） | 23 ms / 124 ms（1.1e-8） |
| 2 | 2 | 1.52 s / 72 s（6.1e-7） | 0.84 s / 460 s（1.6e-8） |
| 3 | 1 | 0.22 s / 0.31 s（1.3e-6） | 未测 |
| 3 | 2 | 56.4 s / 2852 s（1.7e-6） | 未测 |

3 阶只有 Xca 有（ntau 64，一次自洽解）：单带 0.74 s（8 次迭代），两带 311 s（10 次），
三带 29906 s（8.3 小时；10 次迭代，每次 2991 秒；单线程，CPU 时间与实际耗时一致，负载没有拖慢它）。

读法：

- Xca 的耗时与 ntau 无关（它在 DLR 节点上算，网格只进入杂化的拟合）：单带 2 阶在 ntau 64 / 128 / 256
  上是 13.7 / 15.8 / 13.8 ms。原生核随网格增长：两带 2 阶 9.3 s → 72 s → 460 s（每翻倍约 7 倍），
  三带 2 阶 566 s → 2852 s（5 倍）。
- 在 C++ 参考网格（ntau 64）上两者相当：1 阶单带 2.9 对 3.2 ms，多带原生核快 1.5–2.6 倍；2 阶 Xca
  快 9–10 倍。但原生核在那里只有 1e-5 的精度。要让它的偏差降到 1e-8 需要 ntau 256，那时 Xca 快
  6.5 倍（单带 1 阶）、300 倍（单带 2 阶）、5.5 倍（两带 1 阶）、550 倍（两带 2 阶）。三带原生核在
  ntau 128 仍差 1.7e-6、一次解 47.5 分钟，ntau 256 没有测。
- 表里是一次完整的自洽解（两条路线都迭代到判据）；DMFT 循环的每一步就是一次这样的解。
- 3 阶的代价按带数增长得比 2 阶快得多：2→3 阶单带 ×54、两带 ×334、三带 ×549；两带→三带在 1 阶
  是 ×11、2 阶 ×59、3 阶 ×96。三带 3 阶一次解 8.3 小时，一次 DMFT 循环（约 35 次解）要 12 天，
  现在的求值器做不了。
- 上面的三带是半满 Bethe 浴、全通道杂化的算例。在二聚体 `tests/threeband_dimer` 上（只
  有自旋向上三个通道杂化），3 阶的一次自洽解是 1520 s（密度型）和 1813 s（完整
  Kanamori），各 7 次迭代；机器负载 8 时各约 32 分钟。同一次运行里，3 阶的一个
  Matsubara 步是 932 s，2 阶是 9.6 s。两道门（第 6 节）：
  `threeband_dimer_xca_series_vs_ed`、`threeband_kanamori_bz_xca_series_vs_ed`。

## 6. 门禁分流

| 测试 | 处置 |
|---|---|
| `tests/xca_dimer`、`singleband_dimer`、`spectral_dimer`、`threeband_dimer` 的平衡态 Xca 测试 | 留在 Xca，走引擎，通过 |
| `threeband_dimer::threeband_atomic_limit_crosscheck_xca` | DLR 误差（9.1e-11）不随网格变：断言改为 ≤ 1e-9，不要求网格收窄 |
| `tests/xca_twoband_dimer` 三处 `|Ppsc − Xca| < 1e-7` | 改为 1e-6：含义变成原生核的网格离散误差（实测 3.5e-7 / 3.7e-7 / 4.1e-7，两条路线对 ED 的误差相同） |
| `tests/multi_driver` 三个 Xca 孪生（ntau 24） | `w_max = NTAU/BETA`，通过 |
| `tests/holstein_dimer` 五个 Xca 测试 | 玻色线接通后取消 `#[ignore]`，全部通过 |
| `tests/holstein_dimer::holstein_atom_density_correlator_is_constant`（默认层，约 2 秒） | 原子极限 `V = 0`、`g = 0.05` 的 `<T n(tau) n(0)>`：网格上的起伏逐阶至少降 10 倍（实测 159 倍、196 倍），`tau = 0` 处对精确常数的偏差逐阶减小。这是玻色线的核与配对符号的门：只缺周期性因子时 2 阶的起伏是 1.47e-4（不降），只有符号错时是 5.0e-5（只降一半） |
| `tests/holstein_dimer::holstein_dimer_xca3_xca4_vs_ed`（默认忽略，登记在 `scripts/heavy_gates.list`，约 11 秒） | 二聚体上 G 的 3、4 阶对含声子 ED：最大偏差 < 1.5e-3、3e-4（实测 3.832509e-4、8.070901e-5），4 阶比 3 阶至少好 2 倍（实测 4.7 倍）。两处缺陷都在时是 8.5e-4、7.5e-4，几乎不降 |
| `tests/holstein_dimer::hubbard_dimer_correlators_vs_ed`（默认层，约 1 秒） | Hubbard 二聚体（无声子）的缺省关联函数对 ED，1–4 阶逐阶至少好 2 倍，4 阶 Sz–Sz < 5e-5、S₊S₋ < 1e-4、n–n < 1.5e-3（实测 1.1e-5、2.2e-5、3.8e-4）。这是偶算符关联函数配对符号的门：外部线被当成费米线时 n–n 在 2 阶是 2.7e-1（比 1 阶的 1.4e-1 还大） |
| `tests/holstein_dimer::holstein_dimer_correlators_vs_ed`（默认忽略，登记在 `scripts/heavy_gates.list`，约 10 秒） | Holstein 二聚体（带声子）的缺省关联函数对含声子 ED，1–4 阶逐阶至少好 2 倍，4 阶 < 3e-5、6e-5、6e-3（实测 6.9e-6、1.4e-5、1.5e-3）。修正前 n–n 在 2 阶是 3.3e-1 |
| `tests/holstein_dimer::density_coupled_atom_density_correlator_is_constant`（默认层，约 4 秒） | 声子耦合总密度的原子极限 `V = 0`、`g = 0.05`：`<T n(τ)n(0)>` 的起伏逐阶至少降 10 倍（实测 70 倍、64 倍：4.3e-3、6.1e-5、9.6e-7），`τ = 0` 处等于位移振子的闭式。与 `holstein_atom_density_correlator_is_constant` 对应，顶点换成 `n_up + n_dn` |
| `tests/holstein_dimer::density_coupled_dimer_xca1_to_xca4_vs_ed`（默认忽略，登记在 `scripts/heavy_gates.list`，约 85 秒） | 上游“单个玻色子”教程的算例在 nQIST 里最接近的对应：自旋简并的能级，声子耦合总密度（β = 10、ε = 0.15、浴能级 0.1、V = 0.25、g = 0.5、ω₀ = 1、U = 0、20 个声子能级），对含声子 ED：G 的最大偏差逐阶下降、4 阶 < 5e-2（实测 7.5e-2 → 1.7e-2 → 1.5e-2 → 1.3e-2），三个关联函数同样逐阶下降。强耦合点，级数收敛慢，不是符号缺陷的探测器（修正前也通过） |
| `tests/holstein_dimer::two_band_atom_realtime_xca2_density_phonon_vs_ed`（默认忽略，登记在 `scripts/heavy_gates.list`，约 4 分钟） | 两带原子（U = 2、μ = −U/2、J = δ = Bz = 0，β = 5；声子耦合总密度，ω = 0.7、12 个声子能级；h = 0.025、(nt, ntau) = (24, 128)；g = 0.15 与 0.30），实时 2 阶。同一个 2 阶求解器的两条生产路线（`get_spgf` 的两时核、`get_correlator_tstp` 取 (c, c†) 的链式求值器）之差 < 1e-7（实测 5.6e-10、3.8e-10）；2 阶对含声子 ED 的最大偏差不到 1 阶的一半（8.044e-2 → 1.055e-2、3.109e-1 → 1.267e-1）。这是 2 阶两时核对玻色 G 闭环符号规则的门：修正前两时核为 1.457e-1，比 1 阶还差，离链式路线 1.357e-1；单带模型的物理顶点在 2 阶碰不到它。 |
| `tests/holstein_dimer::two_band_atom_realtime_native_oca_density_phonon_vs_ed`（默认忽略，登记在 `scripts/heavy_gates.list`，release 约 3 分钟）；同文件的 `two_band_atom_equilibrium_native_oca_density_phonon_vs_ed`（默认层，release 约 1 秒，debug 约 13 秒） | 同一个两带原子与声子，原生 OCA（`Solver::Ppsc` 的 2 阶）。重型门（g = 0.15 与 0.30，(nt, ntau) = (24, 128)）：平衡态 2 阶对严格平衡态解 3.775e-3 / 3.825e-2（1 阶 2.803e-2 / 7.587e-2），与 XCA 2 阶只差 1.5e-7 / 7.3e-7；实时 2 阶对含声子 ED 1.055e-2 / 1.267e-1（1 阶 8.044e-2 / 3.109e-1），与 XCA 2 阶逐位相同。默认层门（g = 0.02，ntau = 64）：2 阶对严格平衡态解的偏差除以 g² 不到 1 阶的 2%（实测 0.31%：5.5e-3 对 1.756），与 XCA 2 阶之差不到 1 阶偏差的 1%（实测 0.37%）。修正前（玻色线的前因子 +1、实时因子 +1）：平衡态 6.196e-2 / 1.223e-1、实时 1.457e-1 / 5.420e-1，比 1 阶还差 |
| `tests/threeband_dimer::threeband_dimer_xca_series_vs_ed`（默认忽略，登记在 `scripts/heavy_gates.list`，release 25–32 分钟，视负载而定） | 密度型三带二聚体的 XCA 1→3 阶对 512 态 ED：各阶最大偏差 < 2.0e-2、2.0e-3、3.0e-4，且逐阶至少好 5 倍（实测 9.57e-3 / 1.10e-2 / 1.20e-2，4.33e-4 / 6.33e-4 / 8.60e-4，5.88e-5 / 7.13e-5 / 8.55e-5；3 阶比 2 阶好 7–10 倍）。这个二聚体的 3 阶此前没有跑过：一个 Matsubara 步约 12–16 分钟（自洽 7 次迭代，每次约 104–133 秒；2 阶是 1.4 秒），外循环两步。模型在默认截止内（R = 7.16，比值 0.72） |
| `tests/threeband_dimer::threeband_kanamori_bz_xca_series_vs_ed`（默认忽略，登记在 `scripts/heavy_gates.list`，release 30–32 分钟，视负载而定） | 完整 Kanamori 三带二聚体（Bz = 0.2）的 XCA 1→3 阶对 ED：各阶 < 2.5e-2、1.5e-3、1.5e-4，逐阶至少好 5 倍（实测 1.23e-2 / 4.91e-3 / 1.77e-2，2.48e-4 / 3.20e-4 / 6.55e-4，2.04e-5 / 2.45e-5 / 4.19e-5；3 阶比 2 阶好 12–16 倍）。一个 Matsubara 步约 14–17 分钟（R = 7.63，比值 0.76） |
| `tests/threeband_dimer::threeband_dimer_realtime_xca3_vs_ed`（默认忽略，登记在 `scripts/heavy_gates.list`，release 约 170 分钟） | 实时 3 阶：密度型三带二聚体、J 淬火、链式求值器能接受的最小网格 (nt, ntau) = (6, 64)，不带定常性腿；同一道门里先跑 2 阶再跑 3 阶，要求 3 阶的淬火误差至少比 2 阶小 10 倍（实测 3.529e-4 → 1.455e-5，24 倍），3 阶自身的预算 1e-4。耗时构成：2 阶 11 分钟，3 阶的平衡态 31 分钟、实时传播 101 分钟、与 ED 的比较 29 分钟。 |
| `ppsc_ref` 两个 Holstein Xca 门 | `Tol::DLR`：收敛量 1e-6 内一致，迭代次数与轨迹只报告 |
| `solver.rs` 的 `realtime_gf_closure_of_order3_is_built_on_order2`（原名 `realtime_gf_closure_same_for_order2_and_order3`） | `#[ignore]`：release 35–68 秒（两次实测），debug 约 6.5 分钟（在 128 个虚时点上算一个实时步的 1、2、3 阶 G）。2026-12-12 修订：原断言“3 阶与 2 阶的 G 逐位相等”来自一套实时核通用于各阶的时期，求解器显式分流后不再成立——3 阶是截至 3 阶的 XCA 级数，比 2 阶多出三线图。现断言 3 阶建在 2 阶的闭包之上：3 阶自己的部分存在，且不到 2 阶部分的十分之一（实测 2.052e-3 对 3.907e-2，比值 5.25e-2）。夹具的虚时网格由 12 点提到 128 点：链式求值器的预检要求至少 65 点。同一组传播子上，原生 NCA 与 XCA 1 阶的 G 逐位相同，原生 OCA 与 XCA 2 阶只差 1.1e-16。 |
| `solver.rs` 的 `equilibrium_xca_m3_holstein_gf_smoke` | `#[ignore]`：夹具只有 8 个虚时点，早于 DLR 引擎（要求 `ntau >= beta xca_w_max`，这里至少 50 个）；忽略理由已于 2026-12-10 更正；2026-12-13 删除，同样的内容由 `holstein_dimer_xca3_xca4_vs_ed` 对含声子 ED 覆盖 |
| `tests/ppsc_ref` 的 XCA 门（除 prb96 与三带） | `Tol::DLR`：收敛量 1e-6 内一致，迭代次数、err 序列、前两次迭代的分量只报告 |
| `tests/ppsc_ref::three_band_xca_matches_reference` | `Tol::REF_GRID.scaled(2000.0)`：对参考在 2e-3 内断言（绝对带；实测最大 1.16e-3），轨迹只报告；另断言 DLR 值是原生核的网格收敛极限——原生核从 ntau 64 加密到 128 后离 DLR 值至少近 20 倍且在 5e-6 内（实测 3.46e-5 → 1.03e-6）。把杂质自洽容差放宽到 1e-3 时该断言失败 |
| `tests/ppsc_ref::two_band_xca_oca_matches_reference`（新重型门，`scripts/heavy_gates.sh`；参考在 ntau 64） | 自校准：原生 OCA 的平衡态 E_int 从 ntau 64 到 128 离 DLR 值至少近 16 倍且 128 上 ≤ 2e-5（实测 2.01e-4 → 6.5e-6）；全轨迹对参考在 5e-4 内断言（`Tol::REF_GRID.scaled(500.0)`，绝对带，实测最大 2.3e-4），轨迹只报告。按 DLR 容差断言时在 E_int 处失败；自校准拿 1 阶的 DLR 值时失败（release 21 分钟，有负载） |
| `tests/ppsc_ref::three_band_xca_oca_matches_reference`（重型门，登记在 `scripts/heavy_gates.list`；参考在 ntau 40，门在 ntau 64） | 轨迹对参考在 5e-3 内、平衡态行在 3e-4 内断言（`Tol::REF_GRID.scaled(5000.0)` 与 `eq_scale = Some(300.0)`；实测实时 n 3.08e-3、平衡态 d 1.70e-4），轨迹只报告；无自校准（原生 OCA 在更细的三带网格上要一天）。带由默认层的 `three_band_xca_oca_bands_cover_the_measured_rows` 对着实测行核对（三处扰动各失败一次）。必须 `xca_w_max = 12`：默认截止下 2 阶自洽停在 3e-10。release 5.7 小时（20460 秒，有负载）；实测是只报告模式下的运行，断言形式下尚未整跑 |
| `tests/ppsc_ref::three_band_xca_refined_grid_matches_native`（新重型门，`scripts/heavy_gates.sh`） | Xca 与原生核同在 ntau 256：平衡态 d ≤ 2e-7，START n ≤ 5e-6、Q ≤ 3e-6，实时行在打印分辨率内（release 53 秒） |
| `tests/ppsc_ref::prb96_xca_photodoping_matches_reference` | 保持机器精度（`w_max = 30`），通过 |
| `tests/units/xca/impurity_tests.rs` 的四条 Matsubara 轴测试（默认层，release 合计约 1.5 秒，debug 最慢 16.7 秒） | 极点形式在虚时网格上逐位复现 G；原子极限（U = 1、`eps_d = -1`、β = 5，无浴）1–3 阶的 `G(i nu)` 对闭式 Lehmann 和 2.5e-10、`Sigma(i nu)` 对闭式 1.2e-8，高频极限是 Hartree 项 `U n_d`；单带二聚体（U = 1，浴能级 0.5，V = 0.4，`ntau = 128`）上对 ED 的 Lehmann 和：`G(i nu)` 8.1e-2 → 4.1e-3 → 8.4e-4，`Sigma(i nu)` 1.6e-1 → 1.8e-2 → 2.4e-3（1、2、3 阶），逐阶至少好 3 倍，3 阶的预算 2e-3 与 6e-3；非 Xca 求解器返回错误（第 9.2 节） |
| `tests/xca_dmft::xca_order3_equilibrium_dmft_converges`（重型门，登记在 `scripts/heavy_gates.list`，release 约 1 分钟） | 自 `65c3384`（2026-12-01）起它在第一步 `pp_step` 就 panic：夹具的虚时点数是 48，而引擎要求 `ntau >= beta xca_w_max`（默认截止下至少 50）。夹具改成 50 后，DMFT 循环 19 步收敛到 3.72e-3（预算 5e-3）。此前它既被忽略又没有登记，所以没有被发现（第 9.3 节） |
| `tests/xca_twoband_dimer::kanamori_dimer_realtime_oca_stationarity_converges_with_ntau`（重型门，登记在 `scripts/heavy_gates.list`，release 约 35 秒） | 定常态漂移随虚时网格收敛，取代两条写着"超出容差"的诊断（`kanamori_dimer_realtime_oca_short_grid_vs_ed`、`kanamori_dimer_realtime_oca_stationarity_fine_grid`）：24 点上 < 1e-4 且大于 48 点漂移的 10 倍，48 点上 < 1e-6。实测（OCA 2 阶，`nt = 6`，6 步内的最大漂移，密度型 / Kanamori）24 点 5.15e-6 / 6.04e-6，48 点 1.28e-7 / 1.93e-7，96 点 5.69e-8 / 6.64e-8：网格翻倍漂移降到约 1/31–1/40，是离散误差（第 9.3 节） |

重型门的跑法：`scripts/heavy_gates_par.sh` 用 4 个并行进程跑
`scripts/heavy_gates.list` 里的重型门（清单与 `heavy_gates.sh` 共用；2026-12-13 起为
39 道。下面的耗时是清单为 22 道时的实测：并行约 4–6 小时，顺序约 15 小时）。
`--dry-run` 看队列与测试二进制的
sha256，`--status [目录]` 看结果、在跑与排队的门，`--background` 脱离运行，`--jobs N` 限进程数，
位置参数是 `target::test` 的子串（逗号分隔多个，例如 `xca_oca,three_band_xca_refined` 选出 5 道 Xca 门）；
机器上已有测试进程、总数会超过 4 时拒绝启动（`--allow-busy` 覆盖）。运行目录
`<target>/heavy_gates_par/<时间戳>/`（`results.tsv`、`events.log`、`binaries.txt`、每门一个日志）。
`scripts/xca_heavy_gates.sh` 仍是顺序脚本（13 道，约 5 小时）。
2026-12-12 更正：该脚本现在列出 31 道库内重型门（`src/xca_dlr` 的 10 道，加上
`xca_bridge` 2 道、`dmft` 1 道、`xca_rt` 18 道）；“13 道、约 5 小时”已过时，
全部跑完的耗时没有重测。

## 7. 暂停与未做

- 实时 3 阶及以上：`Solver::Xca` 默认报错，`rt_xca_m3` 路线保留但不再由构造函数启用。
  2026-12-12 更正：已不成立。实时路径的 3 阶及以上走链式求值器
  （`src/xca/chain.rs`），`Solver::Xca` 不再报错；源码里已无 `rt_xca_m3`。
  对 ED 的门：单带 `singleband_dimer_realtime_xca3_vs_ed` 与
  `singleband_dimer_realtime_xca4_vs_ed`、两带 `kanamori_dimer_realtime_xca3_vs_ed`、
  含声子的 `holstein_dimer_realtime_xca3_vs_ed`；三带 3 阶的实时算例见
  `docs/FEASIBILITY.md`。
- 实时工作整体暂停（2026-12-01 决定：先把平衡态做好）。已知并搁置的一处依赖：
  `Solver::Xca` 的实时 1、2 阶默认调用原生 NCA/OCA 的实时核（`update_sigma` 的实时分支，
  开关全关时），待做实时时再处理。
  2026-12-12 更正：已不成立。实时工作已续做；`Solver::Xca` 的实时自能走
  `set_sigma_tstp_xca`，G 走 `get_spgf_xca`：1、2 阶用 `src/xca` 自己的两时间线核，
  3 阶及以上用链式求值器；原生 NCA/OCA 的实时核只在 `Solver::Ppsc` 下使用。
- 玻色线的未做项：非 Einstein 的玻色浴、DLR 原生驱动（`run_equilibrium_xca_native`）
  带玻色浴都没有做；偶算符关联函数里“费米线越过外部线并同时带玻色线”的符号没有单独
  验证（规则取自上游）。3 阶及以上的玻色图自 2026-12-10 起已接通。
- 关联函数（WP7）只有虚时轴上的；实时没有。
  2026-12-12 更正：已不成立。实时的双时关联函数经链式求值器给出：
  `ImpuritySolver::get_correlator_tstp` 与 `get_default_correlators_tstp`
  （`src/solver.rs`）；门是 `singleband_dimer_realtime_correlators_vs_ed`（默认层）与
  `singleband_dimer_realtime_xca3_correlators_vs_ed`（重型门）；
  说明见 `docs/REALTIME_XCA_BATH.md` 第 14 节。
- w_max 自检的阈值（1 阶 `1.2 w_max`、2 阶起 `0.95 w_max`、`100 xca_eps`）来自实测：1 阶的三个扫描模型、
  2 阶的一个模型（三带密度型 U = 3 在 Bethe 浴上，比值 0.75–1.125）、一条合成浴极点扫描；3 阶及以上、
  2 阶的其它模型与分立浴没有扫描。
- 三角环参考算例（3 个无自旋轨道）不能经 `Solver::Xca`：nQIST 的 `HilbertSpace`
  每个轨道带两个自旋；复厄米 `H_loc` 由"复厄米 Terms 模型"的对照覆盖。

## 8. 位置

- 代码：`src/xca/bridge.rs`、`src/xca/impurity.rs`（`XcaSettings`、`xca_matsubara`、`get_correlator`）、
  `src/xca/dmft.rs`（`run_equilibrium_xca_native`）、`src/io.rs`、`src/xca/{boson,imtime,evaluator,solver}.rs`；
  示例 `examples/xca_equilibrium_correlators.rs`。
- 回退点（命名快照）：`pre-xca-dlr-integration`、`pre-hamiltonian-*`、`pre-observable-terms`、
  `pre-xca-bridge-scatter`、`pre-xca-bridge-hyb`、`pre-xca-engine`、`pre-solver-xca-engine`、
  `pre-xca-dispatch`、`pre-xca-config`、`pre-xca-gate-triage`、`pre-xca-dlr-partial-hyb`、
  `pre-xca-gate-triage-tests`、`pre-xca-lazy-resolution-check`、`pre-xca-gate-triage-threeband`、
  `pre-xca-native-driver`、`pre-ppsc-ref-dlr-mode`、`pre-xca-boson-bath`、`pre-xca-correlators`、
  `pre-xca-examples-docs`、`pre-ppsc-ref-three-band-grid`、`pre-xca-normalization-setting`、`xca-normalization-green`、`pre-heavy-gates-par`、`pre-xca-wmax-check`、`xca-wmax-check-green`（快照栈上限 20，更早的被挤掉）。
- 本轮后台日志：`/tmp/opencode/nqist_ckpt/xca_int/`（`m1_regression/`、`m2_regression/`、`heavy_C/`）；
  三带网格误差的诊断程序在 `scratch_diag/`（不改仓库，对仓库做路径依赖）。

## 9. 2026-12-13：目录重组、Matsubara 轴接口与补充的门

### 9.1 目录重组

XCA 的三个部分合并为平铺的 `src/xca/`（只有一层）：`src/xca_rt` 的实时核
（`twotime.rs`、`eval1.rs`、`eval2.rs`、`eval2m.rs`、`arc.rs`、`chain.rs`、
`skeleton.rs`、`green.rs`、`recursion.rs`、`quad.rs`）、`src/xca_dlr` 的平衡态引擎（各
文件同名）和桥接层（`src/xca_bridge.rs` → `src/xca/bridge.rs`）。
`solver.rs` 里的 XCA 接线（`XcaSettings`、引擎的建立与截止、平衡态步、实时自能步、网格
预检、G 与关联函数的入口）搬到了 `src/xca/impurity.rs`，`run_equilibrium_xca_native` 搬
到了 `src/xca/dmft.rs`。原生 NCA/OCA 进了 `src/ppsc/`（`nca.rs`、`oca.rs`），
`src/ipt.rs`、`src/ed.rs` 各自成目录（`src/ipt/mod.rs`、`src/ed/mod.rs`）。
两家共用的代码提到了顶层：参照族的求积原语与块读取共 16 个函数在 `src/quad.rs`（库内可
见），矩阵运算、`lu_solve` 与矩阵求逆 `invert` 在 `src/linalg.rs`（`lu_solve` 公
开）。26 个大型测试文件搬到了 `tests/units/`，仍作为所测模块的单元测试编译，测试名不
变。库内重型门脚本改名为 `scripts/xca_heavy_gates.sh`。

公开路径的变化：`nqist::nca` → `nqist::ppsc::nca`，`nqist::oca` → `nqist::ppsc::oca`，
`nqist::xca_dlr::*` → `nqist::xca::*`（`lu_solve` 例外，现在是
`nqist::linalg::lu_solve`），`nqist::xca_bridge` → `nqist::xca::bridge`，
`nqist::solver::XcaSettings` → `nqist::xca::XcaSettings`；`nqist::ed`、`nqist::ipt` 不
变。旧的公开路径不再保留再导出。

### 9.2 Matsubara 轴接口

`Solver::Xca` 的平衡态解现在有四个入口（`src/xca/impurity.rs`），都只对 `Solver::Xca`
成立，其余求解器返回错误：

- `ImpuritySolver::matsubara_frequencies(beta, count)`：
  `nu_n = (2n + 1) pi / beta`，升序。
- `get_gf_poles()`：G 的极点形式 `G(i nu) = sum_k c_k / (i nu - om_k)`，每个极点一个
  `n x n` 的留数矩阵（行湮灭、列产生，模式 `spin * norb + orb`）。
  留数是 G 在 DLR 节点上的值经 `vals2coefs` 得到的系数，极点是 DLR 频率
  （`Engine::green_poles`）；`SumOfPoles::value(z)`
  是解析延拓，`imtime` 回到 `G(tau)`。
- `get_gf_iw(&nu)`：给定的 Matsubara 频率上的 `G(i nu)`，每个模式一行。
- `get_sigma_iw(&nu)`：`Sigma(i nu) = i nu - h - Delta(i nu) - G(i nu)^(-1)`，其中 `h`
  是 `H_loc` 在单粒子态上的块（含 `-mu` 和固定模型自带的 Hartree 平移，例如单带的
  `eps_d - U / 2`），`Delta` 是引擎拟合好的杂化极点形式
  （`Engine::hybridization_poles`）。它是按 Dyson 方程
  定义的自能，原子极限的高频极限是 Hartree 项 `U n_d`。
参照一侧 `EdReference::greens_iw(mode, &nu)` 给出精确解的 Lehmann 和，与
`spectral_function`、`greens_tau` 共用同一组权重。
验证在 `tests/units/xca/impurity_tests.rs`（默认层，四条测试，release 合计 1.5 秒，
debug 最慢的一条 16.7 秒）：

- `pole_form_reproduces_the_green_function_on_the_grid`：
  极点形式在虚时网格上复现 G，最大差 0。
- `sigma_iw_of_the_atom_is_the_closed_form_at_every_order`：原子极限（U = 1、
  `eps_d = -1`、β = 5，无浴）在 1、2、3 阶完全相同；`G(i nu)` 对闭式的 Lehmann
  和 2.5e-10，`Sigma(i nu)` 对闭式 `n U (i nu - h) / (i nu - h - (1 - n) U)` 1.2e-8；
  `nu = 49.6` 处 `Sigma` 是 0.08155 − 0.0015i，Hartree 项 `U n_d` 是 0.08154。
- `gf_iw_and_sigma_iw_approach_the_lehmann_reference_with_the_order`：
  单带二聚体（U = 1，`eps_d = -1`，浴能级 0.5，V = 0.4，只耦合自旋向上，
  `ntau = 128`，40 个 Matsubara 频率）上对 ED 的 Lehmann 和：`G(i nu)` 的最大偏
  差 8.1e-2 → 4.1e-3 → 8.4e-4，`Sigma(i nu)` 1.6e-1 → 1.8e-2 → 2.4e-3（1、2、3 阶），逐
  阶至少好 3 倍；3 阶的预算是 2e-3 与 6e-3。
- `frequency_axis_entries_need_the_xca_solver`：Matsubara 频率本身；
  原生求解器的 1、2 阶在三个入口上都返回"needs Solver::Xca"。

**极点形式不是谱函数**（实测；谱函数入口没有加）。把极点形式直接延拓到实轴、取
`-Im G(omega + i eta) / pi`，总权重是对的（二聚体上 0.996798，精确解 0.996802），但有负
权重：在 `eta = 0.1` 处与精确谱的 L1 距离是 0.97 / 1.00 / 0.98（1、2、3 阶），
`eta = 0.5` 处 0.18 / 0.11 / 0.09，要到 `eta >= 0.75`（β = 5）才没有负值，而那样已分辨
不开间距为 1 的能级。DLR 极点是表示用的节点，不是物理极点。换用对 `G(tau)` 的非负最小二
乘拟合也没有做成：原型在 0.0005 步长的极点网格上不收敛。自检里 4 根 stick 恰在格点上
（精确解的残差 4.9e-16），Lawson–Hanson 停在 1.65e-7（梯度容
差 1e-12）、1.84e-8（1e-14）、3.58e-9（1e-16，400 次迭代、19 秒），输出的是 8 根被抹开
的 stick；此时拟合谱与真解在格点上的 G 值最大只差 4.8e-8，即正定谱在 1e-7 的拟合水平上
仍不唯一（`eta = 0.1` 处的 L1 差别估计在 0.01–0.2）。谱函数走哪条路线（对极点位置做非线
性精修、Padé、最大熵，或实时传播后做傅里叶变换）待定。

### 9.3 补充与修复的门

- 新登记 7 道，各经门脚本跑过一次。库内 4 道（`scripts/xca_heavy_gates.sh`）：
  `realtime_gf_closure_of_order3_is_built_on_order2`（72 秒）、
  `chain_loops_with_phonons_converge_to_the_reference`（73 秒）、
  `even_pair_loops_with_phonons_converge_to_the_reference`（13 秒）、
  `chain_correlator_loops_with_phonons_converge_to_the_reference`（399 秒）。
  集成 3 道（`scripts/heavy_gates.list`）：`ipt_quench_gates`（59 秒）、
  `two_band_xca_is_the_grid_converged_native_oca_limit`（890 秒）、
  `xca_order3_equilibrium_dmft_converges`（47 秒）。`scripts/xca_heavy_gates.sh` 现
  列 35 道，`scripts/heavy_gates.list` 现列 39 道。
- 修复 `tests/xca_dmft::xca_order3_equilibrium_dmft_converges`：
  它自 `65c3384`（2026-12-01，把平衡态 Xca 路由到 DLR 引擎）起就在第一步 `pp_step`
  panic：夹具的虚时点数是 48，而引擎要求 `ntau >= beta xca_w_max`（默认截止下至
  少 50）。夹具改成 50 后 DMFT 循环 19 步收敛到 3.72e-3（预算 5e-3）。
  它此前既被忽略又没有登记，所以一直没有被发现。
- `tests/xca_twoband_dimer` 里两条写着"超出容差"的诊断
  （`kanamori_dimer_realtime_oca_short_grid_vs_ed`、
  `kanamori_dimer_realtime_oca_stationarity_fine_grid`）换成了收敛门
  `kanamori_dimer_realtime_oca_stationarity_converges_with_ntau`。24 个虚时点上的定常态
  漂移是虚时离散误差，不是缺陷：同一模型、同为 OCA 2 阶、`nt = 6`、6 步内的最大漂移，密
  度型 / Kanamori 在 24 点
  是 5.15e-6 / 6.04e-6，48 点 1.28e-7 / 1.93e-7，96 点 5.69e-8 / 6.64e-8，网格翻倍漂移
  降到约 1/31–1/40；48、96 点上是 `h = 0.05` 的实时离散底噪。门要求 24 点 < 1e-4 且大
  于 48 点漂移的 10 倍，48 点 < 1e-6。
- 删除 `equilibrium_xca_m3_holstein_gf_smoke`：夹具只有 8 个虚时点，早于 DLR 引擎的网格
  要求；同样的内容由 `holstein_dimer_xca3_xca4_vs_ed` 对含声子 ED 覆盖。
- `NQIST_SKIP_OCA_SIGMA`、`NQIST_SKIP_OCA_GF` 只在 debug 构建里生效，release 构建里若存
  在会报告"已忽略"；实时 DMFT 循环在打开
  `NQIST_PROGRESS` 时每一步的进度行带上自洽残差 `err=`。
