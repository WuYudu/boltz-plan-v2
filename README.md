# boltz-plan

借鉴 Boltz-Flow 的思路：动作序列的"好坏"不再手调系数，而是用成对比较从数据里学出来。
约束仍是手设的二次罚项，可行解上能量恒等于负收益。

## 场景

台面装配：12 个零件、8 个槽位。放进去就固定，放错槽位永久报废；槽位的类别要求有 55% 概率是过期信息；
同一类零件全部装完才给 0.90 的成套收益。

## 编码与学习

- 变量 `z[动作, 步]`，每步一个动作。
- 约束：每步一个动作、每零件/每槽位至多用一次（固定罚 LAM=3），全正耦合。
- 学习的打分：`score(a) = w·phi(a)`，`phi = [1, value, value*fit, fit, value*stale]`；
  相邻步工具项 `u·psi(a,b)`，`psi = [换工具, 同工具]`。
- 训练：成对 logistic（Bradley-Terry），候选序列用"复制世界逐步 apply 后取 score"标注真实得分。

## 结果

闭环 10 个留出实例，执行前缀 h，分数：

| h | 保守贪心 | 手调系数的 QUBO | 学到的能量 |
|---|---|---|---|
| 1 | 0.80 | 0.72 | 0.80 |
| 2 | 0.79 | 0.45 | 0.66 |
| 3 | 0.79 | 0.17 | 0.52 |

学到的权重 `w = [0.20, 0.46, -0.52, 0.20, -0.97]`，`u = [-0.04, -0.18]`：
"零件价值"和"槽位过期乘值"值钱，"类别匹配"系数为负——信念会过期时，看着匹配是坏信号。

## 承诺长度相图

`p_stale x q_correct` 的全网格（`results/phase_h.csv`）：保守贪心在所有组合上都是 0.76–0.80；
学到的能量在 h=1 时也几乎都在 0.78–0.80，h=2/3 的下跌集中在高 `p_stale`、低 `q_correct` 的角落
（最坏 p_stale=0.75、q_correct=0.55、h=3 时掉到 0.08）。决定下跌的是未观测的不确定性剂量
`p_stale x (1 - q_correct)`：q_correct 升高或 p_stale 降低，h=2/3 回到 0.66–0.80。

## 观察也是决策

观察 0.25 s，每个过期槽以 0.55 概率被修对：

- 不观察 6 步 66% → 观察 1 次 + 5 步 81%，k≥2 掉。
- 精确自适应 DP（状态=已清掉的过期槽集合）：12 实例 83%，30 实例 84%，平均观察 1.23 / 0.97 次。

## 把观察加回相图

`results/phase_obs.csv`：在同一个 `p_stale x q_correct` 网格上给学到的能量加"观察 1 次"开关，
三种口径 `none`（原样）、`start`（开局观察一次）、`plan`（每轮规划前先观察一次）：

| 口径 | h=1 | h=2 | h=3 | 平均 spoiled（h=3） |
|---|---|---|---|---|
| none | 0.771 | 0.713 | 0.606 | 0.28 |
| start | 0.792 | 0.739 | 0.739 | 0.09 |
| plan | 0.750 | 0.800 | 0.800 | 0.00 |

高剂量角落 `p_stale=0.75, q_correct=0.55` 在 h=3 时：0.08 → 0.66（开局看一次）→ 0.80（每轮规划前看一次）。

原因是原闭环里观察只在"连续执行满 h 步"时才触发，而学过能量的 plan 在高剂量角落往往只有 1–2 步，
于是 `not plan` 分支会重规划但不观察，过期槽一直没被清掉、最后被放错。
每轮规划前补一次观察（多花 0.25 s）后，h=2/3 的全网格回到 0.800、零 spoiled，剂量依赖消失；
开局看一次能把角落从 0.08 拉回 0.66，但救不满。

## 组奖励可达（槽位 8 → 12）

上面的世界 `n_slot=8` 只有 3/3/2 个槽，而每类有 4 件零件，`W_GROUP=0.90` 的成套奖励永远触发不到，
0.800 是硬顶——学习到的能量和保守贪心"打平"是因为双方到顶了。
把槽位改成 12（4/4/4，满配 3.90），同网格同种子重跑（`results/phase_group.csv`，均分）：

| 口径 | h=1 | h=2 | h=3 |
|---|---|---|---|
| 每步重观测保守贪心 | 1.95 | 1.95 | 1.95 |
| 学到的能量 none | 1.68 | 2.93 | 3.38 |
| 学到的能量 start | 1.77 | 3.18 | 3.50 |
| 学到的能量 plan | 1.41 | 2.68 | 3.34 |

h≥2 时学到的能量在 16/16 个格子上都超过保守贪心 5% 以上（+37%~+80%）。
但换成会算工具切换的贪心 `greedy_tool`（3.87）、`risk`（3.84）后基本打满 3.90，
说明"学到的能量赢"只在最保守的基线面前成立。

## 把组完成度、工具切换、陈旧度写进 phi（重训 learned）

原来的 φ 只有 5 维（常数、价值、价值×匹配、匹配、价值×陈旧），看不到组完成度、工具切换和位置效应，
所以 h=2/3 时学到的能量打不过 greedy_tool（3.87）和 risk（3.84）。把 φ 扩成 11 维
（`src/learn_pos.py`）：

    phi = [1, value, value*fit, fit, value*st, st, close, sw0, rem/4,
           share*(1-0.45*st), early]

其中 `close = (rem<=1)`、`share = fit/rem` 是组完成度；`sw0` 只在计划第 0 步计"从当前工具切走"
（相邻步的工具切换仍由 `u·psi` 管）；`early` 只在计划前 h 步计陈旧。训练标签改成闭环量：
执行计划前 h 步 + 观察一次 + `greedy_tool` 续跑的最终得分，成对 logistic 学。

训练结果（20 个种子，40 epoch）：

    w = [0.15, 0.261, -0.654, 0.15, -0.379, -0.636, 0.207, -0.538, 0.371, 0.374, 0.267]
    u = [0.193, -0.126]

在 16 格网格（`n_slot=12`，每格 5 个种子）上，两套种子（100–104 与 200–204）的均分：

| 方法 | h=1 (100–104) | h=2 (100–104) | h=3 (100–104) | h=1 (200–204) | h=2 (200–204) | h=3 (200–204) |
|---|---|---|---|---|---|---|
| greedy_tool | 3.700 | 3.867 | 3.643 | 3.867 | 3.762 | 3.506 |
| risk | 3.700 | 3.842 | 3.603 | 3.855 | 3.762 | 3.539 |
| learned（11 维，重训） | 3.900 | 3.867 | 3.705 | 3.900 | 3.731 | 3.521 |

原网格（100–104）上 learned 与 greedy_tool 同分（3.867 = 3.867，高于 risk 3.842），h=1、h=3 也高于两个强基线；
换一批新种子后三种方法基本打平（h=2 差 0.031，h=3 在 risk 3.539 与 greedy_tool 3.506 之间），
判据“≥3.86 或稳定接近”按稳定接近算通过。手调权重在同一网格上是 3.812（100–104）/ 3.566（200–204），
学出来的权重比手调好。

复现：`python src/eval_pos.py --h 2 --which trained`；换种子加 `--seeds 200,201,202,203,204`。逐格数字在 `results/learn_pos.json`。

## CIM 定点精度闸门（稠密二阶版）

`src/dense_cim.py` 对 `learn_dense` 的 QUBO 做两件事：
1. QUBO 系数归一到 [-1,1] 后做 m 位定点量化（m=4..14），在同一实例的候选计划池上比较 argmin；
2. 按开物 SDK 的规则转 Ising（`Q_s=(Q+Q.T)/8`，线性项进辅助自旋，与 `kw.core.qubo_matrix_to_ising_matrix` 逐项一致），
   再按 8 位有符号整数 [-127,127] 量化，比较 argmin。

结果（12×12 台面、S=4、20 种子；`results/dense12_S4_*.csv`、`results/dense60_12x12_S4_*.csv`）：

- QUBO 定点：dense20 在 4–14 位的选中解真分都不低于浮点 argmin（worse=0%，均值 0.285–0.290，pool_best 0.330）；
  严格“同一条计划”的 same 率 60–85%，主要是候选池里有同分/近同分计划，argmin 索引不稳定。
  dense60 在 8 位时 same=95%、worse=0%；4/6 位各有 1/20 种子 worse=5%。
- Ising 8 位：same=0%；dense20 选中解平均真分 -0.370（浮点 0.285，pool_best 0.330），60% 种子变差；
  dense60 为 -0.265、50% 变差。原因是转换后辅助自旋的耦合把 `max|J|` 推到 ~35，
  而可学习二阶系数只有 ~10^-2 量级，8 位步长 ~0.27 把可学习项全部量化掉；
  24×24、S=5 的导出实例 `max|J|=153.7`，问题更严重。要过 8 位 Ising 闸门需要改变编码/罚权重结构或换更高精度硬件。
- 24×24、S=5、960 变量（转 Ising 后 961 自旋）的导出文件在 `results/cim_export_24x24_S5/`：
  `qubo_upper.npy`、`ising_float.npy`、`ising_int8.npy`、`meta.json`（含动作映射、系数约定、bias、scale）。

复现：

    python src/dense_cim.py --gate --weights results/learn_dense.json --tag dense12_S4
    python src/dense_cim.py --export --weights results/learn_dense60.json --npart 24 --nslot 24 --S 5 --out-dir results/cim_export_24x24_S5


## 自旋预算怎么分：只排序、只采样、两层

`src/budget_alloc.py` 在同一份自旋预算下比较三种用法。预算用 QUBO 变量数算：合法动作数 A 乘规划步数 S。世界是 24 个零件 24 个槽位（A=192），S=1..5 对应 192..960 个变量；预算 22 秒，h=2，reads=30，sweeps=600。

全网格（16 个 p_stale × q_correct 格 × 5 个种子，1200 次闭环）的均值 ± 跨格标准差（`results/budget_alloc_24_full.csv`）：

| 用法 | S=1 (192) | S=2 (384) | S=3 (576) | S=4 (768) | S=5 (960) |
|---|---|---|---|---|---|
| order 只排序（读 30 次取 argmin） | 2.42 ± 0.09 | **3.49 ± 0.07** | 3.27 ± 0.19 | 2.76 ± 0.24 | 2.75 ± 0.32 |
| two 两层（192 变量采首动作，余下 192×(S−1) 排序） | 1.85 ± 0.15 | 2.22 ± 0.41 | 2.28 ± 0.44 | 2.11 ± 0.28 | 2.06 ± 0.36 |
| sample 只采样（同一 QUBO 读 1 次当计划） | 1.78 ± 0.18 | 2.29 ± 0.31 | 2.02 ± 0.25 | 1.91 ± 0.23 | 1.92 ± 0.21 |

同网格同预算的贪心基线（`results/baseline_24_full.csv`）：greedy 0.613、greedy_safe 1.128、greedy_tool 2.180、risk 2.180。

![预算分配](figures/budget_alloc_full.png)

- 只排序在 S=2–3（384–576 变量）到顶 3.49 / 3.27，比最强贪心高 50–60%。
- 两层和只采样停在 1.9–2.3，没有超过 2.18 的基线。
- S=4–5 掉到 2.76 / 2.75：不是“预算越大越差”——reads 扫描（4 格 × 3 种子）显示 S=5 从 30 reads 的 2.71 回升到 300 reads 的 3.16，S=4 停在 2.95。

三个对照（`src/solid24.py`）：

| 对照 | 结果 |
|---|---|
| 精确 2 步穷举（学性能量下） | Exact2 = order(S=2) = 3.4000（12 次） |
| 权重：学到的 / 纯价值 / 手调初值（S=2） | 3.4000 / 0.4667 / 0.1583 |
| reads 30 → 100 → 300（S=5） | 2.7083 → 2.7917 → 3.1583 |

复现：`python src/budget_alloc.py --npart 24 --nslot 24 --budget 22 --reads 30 --sweeps 600 --out ../results/budget_alloc_24_full.csv`，然后 `python src/solid24.py all`。

## 960 物理比特的账

`src/embed_budget.py`：动作级 QUBO 每步内任意两动作之间都有罚边，每一步是一个 K_192 完全图。

| S | 逻辑变量 | 耦合边 | 最小度 | 最大度 |
|---|---|---|---|---|
| 1 | 192 | 18,336 | 191 | 191 |
| 2 | 384 | 73,536 | 383 | 383 |
| 3 | 576 | 128,928 | 384 | 575 |
| 4 | 768 | 184,512 | 385 | 576 |
| 5 | 960 | 240,288 | 386 | 577 |

目标图：Chimera 960（5×24×2×4）960 节点 / 14,880 边；中性原子 960（32×30，r=2.0）960 节点 / 5,452 边。S=1 的源图边数已超过 Chimera 960 整图边数，minorminer 对两个目标图都失败。

960 物理比特能装的是稀疏图：早先嵌入测试里，同为 Chimera 960 时，物体级位置索引编码 n=40/60/80/100/120 分别占 81/142/154/365/487 比特，平均度 6 的随机图 n=320 占 852 比特。要上 960 比特需要物体级稀疏编码或压低 A。

## 稠密二阶项：把可学习耦合铺开

`learn_pos.py` 的 QUBO 虽然边多，但非对角线上几乎全是固定约束罚项：24×24 世界 A=192 时，
S=2 的 73,536 条非零边里可学习边只有 36,864 条，且只是相邻两步、2 维的“同工具/换工具”切换项
（uv = [0.193, -0.126]）；S=5 非零密度只有 0.522。

`src/learn_dense.py` 把二阶项 ψ 从 2 维扩到 13 维，并覆盖**所有步对** s<t：
相邻步/远距步 × 同工具/换工具、零件组类相同、同组类且换工具、价值乘积、
陈旧度（先/后/两者）、陈旧×对方价值、同组类且任一方陈旧。约束罚项与一阶 11 维 φ 不变。
`src/dense_stats.py` 给出 24×24、S=1..5 的矩阵统计（`results/dense_stats.json`）：

| S | 逻辑变量 | 旧：非零边 / 密度 / 可学习边 | dense：非零边 / 密度 / 可学习边 |
|---|---|---|---|
| 1 | 192 | 18,336 / 1.000 / 0 | 18,336 / 1.000 / 0 |
| 2 | 384 | 73,536 / 1.000 / 36,864 | 73,536 / 1.000 / 36,864 |
| 3 | 576 | 128,928 / 0.779 / 73,728 | 165,600 / 1.000 / 110,592 |
| 4 | 768 | 184,512 / 0.626 / 110,592 | 294,528 / 1.000 / 221,184 |
| 5 | 960 | 240,288 / 0.522 / 147,456 | 460,320 / 1.000 / 368,640 |

S=5 时可学习二阶边从 147,456 增到 368,640（占非零边 80.1%），非零密度从 0.522 到 1.000。
可学习二阶系数范围从旧模型的 [-0.126, 0.193] 扩大到 [-0.490, 0.141]；
完整 Q 矩阵（含约束）对角 [-0.054, 1.820]、非对角 [-0.490, 6.000]，最大绝对系数 6.0。

消融（12×12 台面，16 格 × 5 种子，h=2，共 80 次闭环；`src/dense_ablation.py`，`results/dense_ablation.csv`）：

| 配置 | 均分 | 相对 |
|---|---|---|
| old_full（旧 11 维 φ + 2 维相邻步 uv） | 3.8675 | — |
| old_no_uv（旧 φ，去掉二阶 uv） | 3.1237 | -19.2% |
| dense20（20 种子训练，13 维全部对） | **3.9000** | 触到 3.9 上限 |
| dense20_no_pair（同 wv，uv=0） | 3.3300 | -14.6% |
| dense20_rand（同 wv，同尺度随机 uv） | 2.6987 | 随机耦合更差 |
| linear_greedy（同 wv，纯一阶贪心解码） | 2.6287 | -32.6% |

泛化检查：dense20 在换种子 200–204 上为 3.6400（100–104 的 3.9000 有过拟合）；
用 60 个训练种子重训的 dense60 在 100–104 / 200–204 上分别为 3.8475 / 3.7737（均值 3.8106），
旧 learned 为 3.8675 / 3.7310（均值 3.7993）。dense60 的消融：no_pair 3.1550、随机同尺度 2.0612。
结论：学到的稠密二阶项是主力（去掉或换随机都掉），dense20 于原网格触顶但泛化弱，
dense60 泛化更稳，整体均分与旧模型持平略好；矩阵结构上的提升（密度、可学习边占比）是确定的。

复现：

    python src/learn_dense.py
    python src/dense_ablation.py --configs dense,dense_no_pair,dense_rand,linear_greedy
    python src/dense_stats.py

## 目录

    src/          场景、后端接口、QUBO 编码、闭环、学能量、观察策略、CIM 闸门、预算分配、稠密二阶与 960 比特嵌入
    results/      norm_gate.csv、phase_*.csv、learn_pos.json、learn_dense*.json、dense_ablation.csv、dense_stats.json、dense12_S4_*.csv/json、dense60_12x12_S4_*.csv/json、cim_export_24x24_S5/、budget_alloc_24*.csv、baseline_24_full.csv、exact24.csv、hand24.csv、reads24.csv、embed_budget.json
    figures/      budget_alloc.png、budget_alloc_full.png

## 跑

    python src/learn_energy.py
    python src/learn_pos.py
    python src/eval_pos.py --h 2 --which baseline
    python src/observe_dp.py 30
    python src/norm_gate.py
    python src/budget_alloc.py --npart 24 --nslot 24 --budget 22 --reads 30 --sweeps 600 --out ../results/budget_alloc_24_full.csv
    python src/solid24.py all
    python src/embed_budget.py
    python src/plot_budget_full.py

PYTHONPATH 指向 src；依赖 numpy、dimod、dwave-samplers、pulp、highspy；嵌入测试另需 minorminer、networkx。

## 基线对比（2026-12-29）
12×12 台面（16 格 × 5 种子 = 80 次闭环，h=2，S=4，预算 18s；`episode_fixed`）：
| 方法 | 均分 |
|---|---|
| Ours-dense20 | **3.9000** |
| Ours-dense60 | **3.9000** |
| Greedy-tool | 3.8675 |
| Risk-greedy | 3.8425 |
| SA-hand | 3.8500 |
| Tabu | 3.8675 |

24×24 台面（16 格 × 5 种子 = 80 次闭环，h=2，S=2，预算 22s）：
| 方法 | 均分 | 标准差 |
|---|---|---|
| Ours-dense20 | **3.8200** | 0.3623 |
| Ours-dense60 | 3.1000 | 0.0000 |
| Greedy-tool | 2.1800 | 0.3623 |
| Risk-greedy | 2.1800 | 0.3623 |
| SA-hand | 2.1600 | 0.4211 |
| Tabu | 2.1400 | 0.3903 |

复现：
    python src/baseline_compare.py --suite 12
    python src/baseline_compare.py --suite 24 --S 2 --budget 22

结果文件：`results/baseline_compare_12x12*.json`、`results/baseline_compare_24x24.csv` / `_summary.json`。
