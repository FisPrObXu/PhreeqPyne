# PhreeqcRM 3.8.6（项目内构建，正式发布目录）

## 来源与许可

- 上游源码：USGS `phreeqc-dev/phreeqcrm` tag `v3.8.6` 的 GitHub 发布 tarball
  `phreeqcrm-v3.8.6.tar.gz`，9,589,174 B，SHA-256
  `286470679d18deeae210ebf1a23336afd7cc941f45ad3b0b2fbcc8d93c32b233`。
  解压树与构建树为 B 类临时文件，阶段末已删除；正式交付只以本目录为准。
- 许可：`LICENSE` 为 PhreeqcRM 发布的 CC0 1.0（SHA-256
  `a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499`）；
  内嵌的 IPhreeqcPhast / PHREEQC 引擎为 USGS 公有领域。
- 构建日期：2026-12-19。

## 文件与校验

| 文件 | 字节 | SHA-256 | 配置 |
|------|------|---------|------|
| `bin/PhreeqcRM.dll` | 2,518,016 | `b8e018d4ce32b62cee386b7db308b51ef3387b4eedbd961a45c6776b6eb8eb9a` | 串行 + OpenMP（`PHREEQCRM_BUILD_MPI=OFF`、`PHREEQCRM_DISABLE_OPENMP=OFF`） |
| `bin_mpi/PhreeqcRM.dll` | 2,591,232 | `fa9ad76d673a0e84bfca15d27706637a7696c7acd298af6a69831ea00f2155af` | MPI + OpenMP（`PHREEQCRM_BUILD_MPI=ON`，MS-MPI SDK 10.1.12498.52） |
| `include/RM_interface_C.h` | 239,587 | `3ba552b2a45cf5d595f7f193ad94ae4a5ccb3bb279f93d6307c0db9f9e740a50` | PhreeqcRM C API 头文件（v3.8.6 原文） |
| `include/IPhreeqc.h` | 79,296 | `704c5eff6d8c247e4af022781dc46ba8fd1a6cb5e9dac4ccf8ff15fe8ab8d645` | IPhreeqc C API 头文件（v3.8.6 原文） |
| `LICENSE` | 7,048 | `a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499` | CC0 1.0 |

## 工具链与构建配置

- 编译器：MSVC 14.52.37025（Visual Studio 18 Insiders，
  `VsDevCmd.bat -arch=x64 -host_arch=x64`），CMake + Ninja 生成器，
  `-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DPHREEQCRM_BUILD_PYTHON=OFF
  -DPHREEQCRM_WITH_YAML_CPP=OFF -DPHREEQCRM_USE_ZLIB=OFF`，目标 `PhreeqcRM`。
- 串行构建：`-DPHREEQCRM_BUILD_MPI=OFF -DPHREEQCRM_DISABLE_OPENMP=OFF`。
- MPI 构建：`-DPHREEQCRM_BUILD_MPI=ON -DPHREEQCRM_DISABLE_OPENMP=OFF`；
  MS-MPI SDK 10.1.12498.52（NuGet 官方包 `msmpisdk`，与本机运行时同版本）仅解包到
  项目目录 `work/perf_upgrade/src_dl/msmpisdk/sdk/`，未安装到系统；CMake FindMPI 经
  `MSMPI_INC` / `MSMPI_LIB64` / `MSMPI_BIN` 找到 MPI 2.0。
- 构建日志（B 类，阶段末清理）：`work/perf_upgrade/logs/build_rm_serial.log`
  （96 步 0 error）、`work/perf_upgrade/logs/build_rm_mpi.log`。
- 运行时依赖：MSVC / UCRT 运行库（`VCRUNTIME140.dll`、`VCRUNTIME140_1.dll`、
  `MSVCP140.dll`、`api-ms-win-crt-*`）；`bin_mpi/PhreeqcRM.dll` 另需本机 MS-MPI
  运行时 `msmpi.dll`（10.1.12498.52）。两个 DLL 都同时导出 PhreeqcRM C API（`RM_*`）
  与 IPhreeqc C API（`CreateIPhreeqc` / `DestroyIPhreeqc` / `LoadDatabase` /
  `RunString` / `SetDumpStringOn` / `GetDumpString` / `GetSelectedOutput*` /
  `GetErrorString` 等）。

## 验证状态

| 产物 | 状态 | 证据 |
|------|------|------|
| `bin/PhreeqcRM.dll` | 已做 C0/C0i/C1 数值对照、计时与 persistent 模式对照（串行 + OpenMP 构建）；修订 A 后 7/7 PASS | `logs/test_stage10_rm_chemistry.log`（EXIT=0，7/7 PASS，SHA-256 `0fac21b2800a61cf94cdc0585051145a0430e37fefbf535f6b469923d20d9ab2`）；`VERIFICATION_LOG.md` V11i/V11k/V11l |
| `bin_mpi/PhreeqcRM.dll` | 仅 `mpiexec -n 2` smoke（`RM_Create` / `RM_LoadDatabase` / `RM_MpiWorker` / `RM_Destroy`，EXIT=0）；未做数值对照 | `work/perf_upgrade/logs/rm_mpi_smoke.log`（B 类） |

正式对照测试：`tests/test_stage10_rm_chemistry.py`（19,679 B，SHA-256
`98680901666056b8914a83620a92ab1cc4a692875837f0a9f25f4e77e8e86fd1`；cwd
`outputs/pyneral_stage10_v1`，命令
`/d/anaconda3/envs/research-analysis/python.exe -X utf8 -B tests/test_stage10_rm_chemistry.py`，
日志 `logs/test_stage10_rm_chemistry.log`，EXIT=0，7/7 PASS，耗时 7.4 s；日志 9,635 B
SHA-256 `0fac21b2800a61cf94cdc0585051145a0430e37fefbf535f6b469923d20d9ab2`）：

- PASS `output_text_identical`：SELECTED_OUTPUT/USER_PUNCH 文本 4949 字符逐字节相同。
- PASS `c0_initialize`：initialize 一步全部预注册判据满足（最大相对偏差 4.09e-13）。
- PASS `timing`：warm react bulk（5 次中位）IPhreeqc 19.73 ms（mean 19.84，min 19.66）
  vs PhreeqcRM 8.50 ms（mean 8.71，min 8.44），约 2.3×；比值随机器负载波动，
  同一日志内对比。
- PASS `c1_sequence`：连续 10 步全部判据满足；最大 amt_rel 2.42e-12@Au（步 7）、
  dPH ≤ 9.6e-14、dpe ≤ 6.0e-13、dSI ≤ 7.7e-13、sp_rel ≤ 1.12e-11、phase_rel 0.0；
  电荷残差 ≤ 2.94e-14（判据 1e-12）；C1 中位 ref 16.39 vs rm 7.87 ms/step。
- PASS `persistent_react`（P0，3 状态；persistent 模式每个 domain 的 worker cell 驻留，
  `SOLUTION_MODIFY` + `EQUILIBRIUM_PHASES` + `RUN_CELLS` 原位更新）：`bulk` amt_rel
  8.26e-15@Au、dpe 6.2e-15、dSI 5.3e-15、dla 1.4e-14、sp_rel 1.15e-13@sp_SO4-2、
  fails=0；`class0_shell0` / `class0_shell_last` 同下 `c0_react`（修订 A 通过）。
- PASS `persistent_sequence`（P1，10 步）：10/10 fails=0；最大 amt_rel 2.00e-12@Au、
  dPH ≤ 2.4e-14、dpe ≤ 9.6e-13、dSI ≤ 1.5e-12、dla ≤ 2.0e-12、
  sp_rel ≤ 1.74e-11@S6_mol_per_kgw；电荷残差 rm 最大 2.90e-16（判据 1e-12）；
  P1 warm 中位 ref 16.42 vs rm_persistent 3.77 ms/step（≈4.4×）。
- PASS `c0_react`：`bulk` 全部通过（amt_rel 8.26e-15@Au）；`class0_shell0` 与
  `class0_shell_last`（同一状态）在修订后判据下通过：`Au(element)` 相摩尔
  relative 2.256e-9 > 1e-9 但 absolute 2.961e-13 mol/kgw ≤ 1e-12（raw
  `0.00013126355699407` vs `0.00013126355729019002`，raw 与诊断各一条）；同状态
  其余通道按原判据满足（amt_rel 1.43e-12@S、water 9.8e-14、dPH 5.1e-14、
  dpe 3.4e-13、dSI 1.2e-12@SI_Bornite(alpha)、dla 1.2e-12、
  sp_rel 8.52e-12@sp_Cu(NH3)4+2、other 4.0e-12）。

**C0 门禁处置（2026-12-19，用户决定 A = accept_documented）。** 首轮正式对照
（`logs/test_stage10_rm_chemistry_pregate_v11i.log`，SHA-256
`dcbf0cac583f9b56171aa5f1bccbafc1ab213e0102e4f53117d1267c9a64d287`，EXIT=1，4/5 PASS）
唯一不达标项为上述 `Au(element)` 相摩尔（4 项 = 2 状态 × raw/诊断）。
根因（已定位，非口径/语义差异）：PhreeqcRM 内嵌的 IPhreeqcPhast 与基线
IPhreeqcCOM 3.8.6-17100 是同一上游版本，但分别以 MSVC 14.52 / UCRT 与
VS2005 / MSVCR80 编译，exp/log/log10/pow 最多差 1 ULP，使 Newton 轨迹不同——
RM worker 以 step_size 100 直接 150 次迭代收敛，途中第 11 步发生 Au(element)
相析出偏移 −2.21e6 scaled mol（第 12 步 +2.21e6）；PHREEQC `reset()` 中
MB 未知量与纯相量分别做 `+= coef·Δ` / `-= Δ` 的浮点更新，在 ULP(2.21e6)≈4.7e-10
scaled 处量化，留下 2.96e-10 scaled 的 Au(element) 总量亏损（≈0.6 ULP）；
参考引擎首轮 itmax=200 超限（"Maximum iterations exceeded, 200"）后按
`set_and_run_wrapper` 以 step_size 10 重试，77 次迭代收敛（最大 |Δ| 23.8，漂移
1.17e-18 scaled）。对照：RM 不发送 `-iterations 200`（默认 itmax=100）时同样首轮
失败并重试，与参考差异 6.1e-13。

按预注册流程记录的判据修订（`PERFORMANCE_UPGRADE_PLAN_CN.md` §5.5「判据修订记录」，
`VERIFICATION_LOG.md` V11k）：**相摩尔判据**由「relative ≤ 1e-9（零相绝对 ≤ 1e-15）」
改为「relative ≤ 1e-9 **或** absolute ≤ 1e-12 mol/kgw（零相绝对 ≤ 1e-15 不变）」，
同时适用于 raw 相量与 `phase_*_mol_per_reference_kg` 诊断；**其余判据严格不变**
（元素/H/O/charge ≤1e-10 或绝对 ≤1e-15、water ≤1e-12、pH/pe ≤1e-9、SI/la ≤1e-8、
物种 molality ≤1e-8、电荷残差 ≤1e-12、10 步无漂移放大）。理由与证据见 V11i
（`libm_probe` / `au_budget_probe` / `knobs_probe` / `trace_probe`）与 V11k
（修订后 5/5 PASS，EXIT=0）。默认后端仍为 IPhreeqc（`Stage10Chemistry`），
RM 适配器仅在显式选择时使用。

## 数值注意事项

- 两个引擎在解析 `SELECTED_OUTPUT ... -high_precision true` 时都会把
  `convergence_tolerance` 设为 1e-12（上游 `read.cpp:5146–5157`），所以 KNOBS 的
  `-convergence_tolerance 1e-14` 在每次 react 时被覆盖；KNOBS `-iterations 200`
  持久生效。
- `RM_LoadDatabase(Thermoddem)` 每次在 stderr 输出 3 行
  `WARNING: Unknown input, no keyword has been specified.`（每个内部 IPhreeqc 实例
  1 行：worker、initial-phreeqc、utility；`phreeqc.dat` / `wateq4f.dat` / `llnl.dat`
  为 0 行）。该警告在上游 `IPhreeqc::LoadDatabase` 读 Thermoddem 时产生，仅因
  PhreeqcRM 把 worker 错误流接到 `std::cerr`（`PhreeqcRM.cpp:307–309`）而可见；
  不是适配器发送的文本触发（KNOBS / 扩展 / seed / react 均 0 条），对结果无影响。
- 扩展注入：`ACETATE_EXTENSION` 通过 `RM_RunString(workers=1, initial=1, utility=1)`
  同时发送到 worker 与 initial-phreeqc / utility 实例（与 `KNOBS` 相同），逐域重复。

## 适配器用法

`stage10_rm_chemistry.py` 中的 `Stage10RmChemistry(database, dll, *, rm_dll, ...,
mode="replay"|"persistent")`；默认后端仍为 IPhreeqc，RM 仅在显式开关下启用：

```bash
# 03_moving_boundary_run.py（06/09/11/12 驱动同样透传）
python -X utf8 -B scripts/03_moving_boundary_run.py --template T.json     --out-dir OUT --work-dir WORK --chemistry-backend rm --rm-mode persistent
```

```python
from stage10_rm_chemistry import Stage10RmChemistry
rm = Stage10RmChemistry(ref._database, ref._dll,
                        rm_dll="release/phreeqcrm-3.8.6/bin/PhreeqcRM.dll",
                        mode="persistent")
rm.solution_extras = dict(ref.solution_extras)
rm.pH_charge_mode = ref.pH_charge_mode
state_out = rm.react(state)
rm.close()
```

绑定 API：`RM_Create` / `RM_Destroy` / `RM_LoadDatabase` / `RM_RunString` /
`RM_RunCells` / `RM_GetIPhreeqcId` / `RM_GetErrorStringLength` / `RM_GetErrorString` /
`RM_SetScreenOn` / `RM_SetSelectedOutputOn` / `RM_GetSelectedOutputColumnCount` /
`RM_GetSelectedOutputRowCount` / `RM_GetSelectedOutput` / `RM_GetThreadCount` /
`RM_GetGridCellCount`；以及 DLL 导出的 IPhreeqc C API：`RunString` /
`SetDumpStringOn` / `GetDumpString` / `GetSelectedOutputRowCount` /
`GetSelectedOutputColumnCount` / `GetSelectedOutputValue2` / `GetErrorString`。
