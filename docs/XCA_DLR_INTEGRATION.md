# 把 `xca_dlr` 接进 `solver.rs`：架构、约定与验证

本文记录 2026-12-01 这一期把 `src/xca_dlr` 接入 `ImpuritySolver` 的工作：`solver = "xca"`
走 DLR 引擎、`solver = "ppsc"` 走原生 NCA/OCA，两条路径的差别、验证数字、门禁处置和
还没做的部分；M1 是平衡态费米浴的接入，之后加了玻色线（WP6）与关联函数（WP7）。
实时 XCA 的讨论见 `docs/REALTIME_XCA_BATH.md`。

## 1. 结论

- `Solver::Xca` 的平衡态现在全部走 `xca_dlr`（1 阶是 NCA 等价、2 阶是 OCA 等价、3 阶
  起是 XCA 级数），不再调用旧的等距网格实现 `src/xca`；`src/solver.rs`、`src/dmft.rs`、
  `src/xca_bridge.rs` 里没有对 `crate::xca` 的引用。`src/xca` 本身保留（`xca_rt` 仍用
  它的拓扑枚举与拟合辅助），但 nQIST 的库代码不再调用它。
- `Solver::Ppsc` 的代码路径一行没改；它的一般测试与重型门的计数、数值都不变。
- 在 NCA/OCA 的层级上，新路径与原生核在单带、两带（含复厄米 `H_loc`）上一致到原生核
  的网格离散误差（单带 G 5e-9，两带 5e-8，网格加密后按 h² 下降）；在 TRIQS/xca 的参考
  算例上，经 `Solver::Xca` 得到的解与 `xca_dlr` 直接用参考输入算的解一致到 4e-11。
- 代价：平衡态每次 DMFT 迭代都把杂质求解到自洽（原来每次只做一步赝粒子迭代），所以
  对 C++ PPSC 参考的逐迭代轨迹不再逐位一致，只有收敛解一致（实测 1e-8 到 1e-7）。
  `tests/ppsc_ref` 的 XCA 门因此改成"收敛量在 1e-6 内一致、轨迹只报告"。
- 三带是例外：参考所在的 Matsubara 网格（ntau = 64）本身带 3.5e-5 的网格误差（双占据），
  所以三带门改成"对参考只报告 + 断言 DLR 解是原生核的网格收敛极限"，另加一道 Xca 对原生核
  同在 ntau = 256 上的重型门（见第 5、6 节）。
- 玻色线（Holstein）接到 2 阶：`set_boson_bath` 之后 `Solver::Xca` 的 1、2 阶与原生
  NCA/OCA + Holstein 一致到网格离散误差（G 5.7e-9 / 6.2e-9，Σ 2.1e-9 / 2.4e-9），
  `tests/holstein_dimer` 的 5 个 Xca 测试对 ED 通过，XCA(2) + Holstein 的误差与原生
  OCA + Holstein 相同（4.573e-3）。3 阶及以上的玻色图没有做，报错。
- 一般算符的单时间关联函数 ⟨T A(τ)B(0)⟩：算符用算符串给出（与 `LocalHamiltonian::Terms`
  同一种表示），缺省集合 S_z–S_z、S_+–S_−、n–n（多带加 n_a–n_b）；对 TRIQS/xca 的
  Hubbard 原子参考 1.3e-10 / 6.5e-10（1、2 阶），对 ED 的误差 9.08e-2 → 3.98e-2（与
  `xca_dlr` 自己的数字相同）。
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
2. **桥接层** `src/xca_bridge.rs`（新）：
   - `Model`：把 `HilbertSpace` 与 `LocalHamiltonian` 散布成 `xca_dlr` 要的整块
     `H_loc` 与基本算符矩阵（`H_loc` 复用 `ed::hamiltonian_at`，`c_a` 由 `hs.ops`
     按态位掩码拼装）；
   - `evaluate`：`xca_dlr` 的函数在任意时刻求值；
   - `hybridization_on_grid` / `hybridization_on_basis`：nQIST 的杂化通道
     （每条一个标量 Δ）拼成 n×n 的 Δ(τ)，再用最小二乘拟合到 DLR 基
     （`ImTimeOps::fit_coefs`，`src/xca_dlr/imtime.rs` 新增）；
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
   带最后五步的差值；玻色线（`src/xca_dlr/boson.rs`）：每条线是一个额外的"flavor"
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
```

程序接口：`ImpuritySolver::with_solver(nt, ntau, beta, h, kt, Solver::Xca, order, hs, ham)`，
然后 `solver.set_xca_settings(XcaSettings { ..XcaSettings::DEFAULT })`。任意厄米 `H_loc`
经 `LocalHamiltonian::from_fock_matrix(hs, &matrix, nt)`（或 `from_terms`）进入。

Holstein：与原生一样 `solver.set_boson_bath(Some(bath))`，之后 1、2 阶的 `pp_step(MATSUBARA)`
与 `get_spgf_mat` 自动带上玻色线；3 阶及以上报错。玻色浴必须是单个 Einstein 模式。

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

两条要求：

- **网格分辨基**：`ntau ≥ β · xca_w_max`。比率 1.0 时 Δ 的拟合误差约 1e-11，0.625 时
  3e-8，放宽 SVD 截断无济于事。检查在 `Engine::solve`（不在构造函数里），所以可以
  先 `set_xca_settings` 调低 `w_max` 再走 Matsubara 步。
- **截止覆盖传播子的能级差**：赝粒子传播子含 `e^{−(E−E₀)τ}`，`E − E₀` 最大的分量
  （大约 U + J）超出 `w_max` 时表示误差超过 `xca_eps`，自洽迭代在 1e-9 左右抖动而不
  收敛（prb96：U = 15、β = 1，`w_max = 10` 时 diff 在 1e-9 到 7e-9 之间跳动；改成 30
  后 5 次迭代收敛到 1e-10）。默认的 10 适合 U ≲ 5–8；大 U 的算例要自己调。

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
| 原生 DMFT 驱动对 `xca_dlr::dmft::BetheDmft`（参考算例 U=6，β=10，Λ=200） | G 1.2e-10（release 0.6 秒，重型门） |
| `xca_dlr` 默认组 | 54 通过 / 0 失败 / 10 忽略（原 49 个全不变；拟合 5 个、玻色线 1 个） |
| lib 套件（分派后的代码） | 288 通过 / 0 失败 / 29 忽略；M1 回归 291 通过 / 0 失败 / 31 忽略 |
| Holstein：引擎对原生 NCA / OCA + Holstein（单带，ω₀ = 0.7，g = 0.5，ntau 256） | G 5.7e-9 / 6.2e-9，Σ 2.1e-9 / 2.4e-9，ρ 2.0e-9 / 3.0e-9，pp_mu 1.4e-9 / 1.9e-9 |
| `tests/holstein_dimer`（5 个 Xca 测试对 ED，含实时、V 标度、耦合归一化扫描） | 12 通过 / 0 失败；XCA(2) + Holstein 对 ED 4.573e-3（原生 OCA 4.5728e-3） |
| `tests/ppsc_ref` 的两个 Holstein Xca 门（DLR 模式） | 通过：平衡态迭代 18 对参考 15；OCA 细网格 27 对 20（只报告） |
| 关联函数：(c, c†) 的关联函数对 −G | 0（逐位）；缺省集合对显式请求 0 |
| 关联函数：S_z–S_z、S_+–S_−，Hubbard 原子 β=50（Λ = 1000，ntau 1024）经 `Solver::Xca` | 对 TRIQS/xca 1.3e-10 / 6.5e-10（1、2 阶）；对 ED 9.08e-2 → 3.98e-2 |
| 三带 Bethe 基本算例（U = 3，J = 0.4，β = 5，1 阶）的平衡态双占据：原生核在各 Matsubara 网格上离 DLR 值的距离 | ntau 64：3.46e-5（即参考值自身的误差），96：3.0e-5，128：1.03e-6，256：4.8e-8，512：6e-10；DLR 值不随网格（64 对 256：1e-10）与截止（w_max 20 对 50：2e-8）变 |
| Xca 对原生核同在 ntau 256（平衡态、START、实时；重型门，release 53 秒） | 平衡态 d 4.8e-8、n 6.3e-10；START n 8.9e-7、d 1.6e-8、Q 3.0e-7；实时行在 `obs` 行的打印分辨率 |

`tests/ppsc_ref` 的 XCA 门在 DLR 模式下的实测：收敛迭代的分量 2.0e-8（第 1、2 次迭代
的分量 1.4e-2，只报告）、`pp_mu` 1.5e-8、实时观测量 1.0e-7、实时分量 1.0e-8；界限
统一 1e-6。prb96 光抽运门在机器精度下通过（`w_max = 30`）。三带门 `three_band_xca_matches_reference`
是例外：它对参考的偏差（平衡态 d1 −3.463e-5，实时 n +1.16e-3、Q +3.9e-4）就是参考网格
自身的误差，在 ntau = 256 上两条路线一致，所以对参考只报告。

## 6. 门禁分流

| 测试 | 处置 |
|---|---|
| `tests/xca_dimer`、`singleband_dimer`、`spectral_dimer`、`threeband_dimer` 的平衡态 Xca 测试 | 留在 Xca，走引擎，通过 |
| `threeband_dimer::threeband_atomic_limit_crosscheck_xca` | DLR 误差（9.1e-11）不随网格变：断言改为 ≤ 1e-9，不要求网格收窄 |
| `tests/xca_twoband_dimer` 三处 `|Ppsc − Xca| < 1e-7` | 改为 1e-6：含义变成原生核的网格离散误差（实测 3.5e-7 / 3.7e-7 / 4.1e-7，两条路线对 ED 的误差相同） |
| `tests/multi_driver` 三个 Xca 孪生（ntau 24） | `w_max = NTAU/BETA`，通过 |
| `tests/holstein_dimer` 五个 Xca 测试 | 玻色线接通后取消 `#[ignore]`，全部通过 |
| `ppsc_ref` 两个 Holstein Xca 门 | `Tol::DLR`：收敛量 1e-6 内一致，迭代次数与轨迹只报告 |
| `solver.rs` 的 `realtime_gf_closure_same_for_order2_and_order3` | `#[ignore]`：实时 ≥3 阶路线暂停 |
| `solver.rs` 的 `equilibrium_xca_m3_holstein_gf_smoke` | `#[ignore]`：3 阶的玻色图没有做 |
| `tests/ppsc_ref` 的 XCA 门（除 prb96 与三带） | `Tol::DLR`：收敛量 1e-6 内一致，迭代次数、err 序列、前两次迭代的分量只报告 |
| `tests/ppsc_ref::three_band_xca_matches_reference` | `Tol::REF_OCA`：对参考只报告；另断言 DLR 值是原生核的网格收敛极限——原生核从 ntau 64 加密到 128 后离 DLR 值至少近 20 倍且在 5e-6 内（实测 3.46e-5 → 1.03e-6）。把杂质自洽容差放宽到 1e-3 时该断言失败 |
| `tests/ppsc_ref::three_band_xca_refined_grid_matches_native`（新重型门，`scripts/heavy_gates.sh`） | Xca 与原生核同在 ntau 256：平衡态 d ≤ 2e-7，START n ≤ 5e-6、Q ≤ 3e-6，实时行在打印分辨率内（release 53 秒） |
| `tests/ppsc_ref::prb96_xca_photodoping_matches_reference` | 保持机器精度（`w_max = 30`），通过 |

## 7. 暂停与未做

- 实时 3 阶及以上：`Solver::Xca` 默认报错，`rt_xca_m3` 路线保留但不再由构造函数启用。
- 实时工作整体暂停（2026-12-01 决定：先把平衡态做好）。已知并搁置的一处依赖：
  `Solver::Xca` 的实时 1、2 阶默认调用原生 NCA/OCA 的实时核（`update_sigma` 的实时分支，
  开关全关时），待做实时时再处理。
- 玻色线只到 2 阶（WP6）；3 阶及以上的玻色图、非 Einstein 的玻色浴、DLR 原生驱动
  （`run_equilibrium_xca_native`）带玻色浴都没有做。
- 关联函数（WP7）只有虚时轴上的；实时没有。
- 三角环参考算例（3 个无自旋轨道）不能经 `Solver::Xca`：nQIST 的 `HilbertSpace`
  每个轨道带两个自旋；复厄米 `H_loc` 由"复厄米 Terms 模型"的对照覆盖。

## 8. 位置

- 代码：`src/xca_bridge.rs`、`src/solver.rs`（`XcaSettings`、`xca_matsubara`、`get_correlator`）、
  `src/dmft.rs`（`run_equilibrium_xca_native`）、`src/io.rs`、`src/xca_dlr/{boson,imtime,evaluator,solver}.rs`；
  示例 `examples/xca_equilibrium_correlators.rs`。
- 回退点（命名快照）：`pre-xca-dlr-integration`、`pre-hamiltonian-*`、`pre-observable-terms`、
  `pre-xca-bridge-scatter`、`pre-xca-bridge-hyb`、`pre-xca-engine`、`pre-solver-xca-engine`、
  `pre-xca-dispatch`、`pre-xca-config`、`pre-xca-gate-triage`、`pre-xca-dlr-partial-hyb`、
  `pre-xca-gate-triage-tests`、`pre-xca-lazy-resolution-check`、`pre-xca-gate-triage-threeband`、
  `pre-xca-native-driver`、`pre-ppsc-ref-dlr-mode`、`pre-xca-boson-bath`、`pre-xca-correlators`、
  `pre-xca-examples-docs`、`pre-ppsc-ref-three-band-grid`（快照栈上限 20，更早的被挤掉）。
- 本轮后台日志：`/tmp/opencode/nqist_ckpt/xca_int/`（`m1_regression/`、`m2_regression/`、`heavy_C/`）；
  三带网格误差的诊断程序在 `scratch_diag/`（不改仓库，对仓库做路径依赖）。
