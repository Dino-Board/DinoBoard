# 勃艮第高预算搜索调优、Gumbel 瓶颈诊断与 `turn_puct` 设计方向

> **定位**：总结 2026-12-11 勃艮第 (`burgundy`) 4,400 局等墙钟时间搜索调优与卡卡颂 Phase 1 吞吐校准的实测发现，系统梳理当前 C++ 引擎中 `gumbel` / `turn_gumbel` 的工程与算法不足，明确未测透的参数边界，并给出下一代多步连续回合搜索算法 **`turn_puct`** 的详细设计与交接实施路线。

---

## 1. 背景与已有实测汇总

### 1.1 勃艮第 Phase 1：RTX 4070 Ti SUPER GPU FP16 单桌真实吞吐标定（1,000 sims/步）

模型：`burgundy_2p.onnx`（FP16，`DINO_PREFER_FP16=1`，单桌顺序测完整对局中位单步耗时）。

| 配置 | 中位耗时 | P90 耗时 | 实测吞吐 (`sims/s`) | 相对旧 Gumbel |
| :--- | ---: | ---: | ---: | ---: |
| `g_m8_lb8_w0`（旧线上） | 355.5 ms | 479.4 ms | 2,812 | 1.00× |
| `g_m8_lb16_w0` | 303.4 ms | 418.3 ms | 3,296 | 1.17× |
| `g_m16_lb16_w0` | 363.5 ms | 490.0 ms | 2,751 | 0.98× |
| `tg_m8_lb16_dag` | 119.2 ms | 171.2 ms | 8,386 | 2.98× |
| `tg_m8_lb32_dag` | 114.6 ms | 147.4 ms | 8,727 | 3.10× |
| `tg_m8_lb64_dag` | 109.9 ms | 145.9 ms | 9,098 | 3.24× |
| `tg_m16_lb32_dag` | 104.7 ms | 140.5 ms | 9,548 | 3.40× |
| **`tg_m8_lb32_nodag`** | **82.2 ms** | **108.9 ms** | **12,170** | **4.33×** |
| `puct_lb16` | 123.9 ms | 148.1 ms | 8,071 | 2.87× |
| **`puct_lb32`** | **100.6 ms** | **143.7 ms** | **9,941** | **3.53×** |
| `puct_lb64` | 108.9 ms | 126.3 ms | 9,179 | 3.26× |

补充：**卡卡颂 (`carcassonne_rtok_v2`, 2,500 sims/步)** Phase 1 同步复现了普通 `gumbel` 严重慢于 `puct` 的现象：
- `online_g_m16_w0_lb32`：924.8 ms（**2,703 sims/s**）
- `g_m16_w32_lb64`：1,045.6 ms（**2,391 sims/s**）
- `puct_c1.6_w32_lb32`：574.1 ms（**4,355 sims/s**，**1.61×**）
- `puct_c1.6_w32_lb64`：548.7 ms（**4,557 sims/s**，**1.69×**）

### 1.2 勃艮第低预算 vs 高预算实测对比（同种子交换先后手配对）

- **Phase 2 低预算筛查（21 组 × 100 局，~0.12s/步）**：
  - `turn_beam`（`-130.9 Elo`）、关闭 `dag_share`（`-63.2 Elo`）、`fpu`（`-41.9 Elo`）、`c_visit=20`（`-27.9 Elo`）、`rescale_values=True`（`-34.9 Elo`）均显著负向。
  - **关键误导信号**：低预算下 `tg_m4_cs0.3_dag` 表现最佳（`56.0%, +41.9 Elo`），`puct_c0.75_w0` 仅 `48.0%`。

- **Phase 3 高预算单因素复验（9 组 × 100 局，等时间 ~0.48s/步：`old gumbel=1350` ≈ `turn_gumbel=4000` ≈ `puct=4750`）**：

| 候选配置 | 对手基准 | 战绩 (100局) | 胜率 (95% CI) | Elo |
| :--- | :--- | :---: | :---: | ---: |
| `cur_tg_m4_w0_4000` | `old_g_m8_lb8_1350` | 45 - 55 | 45.0% ± 9.0% | -34.9 |
| `puct_c0.75_w64_4750` | `old_g_m8_lb8_1350` | 58 - 42 | 58.0% ± 7.1% | +56.1 |
| `tg_m6_w64_4000` | `cur_tg_m4_w0_4000` | 63 - 37 | **63.0% ± 7.3%** | **+92.5** |
| `tg_m4_w32_4000` | `cur_tg_m4_w0_4000` | 60 - 40 | **60.0% ± 7.4%** | **+70.4** |
| `tg_m4_cs0.6_w64_4000` | `cur_tg_m4_w0_4000` | 58 - 42 | 58.0% ± 8.1% | +56.1 |
| `tg_m4_w64_mix0.25_4000` | `cur_tg_m4_w0_4000` | 58 - 42 | 58.0% ± 8.6% | +56.1 |
| `tg_m4_w64_4000` | `cur_tg_m4_w0_4000` | 54 - 46 | 54.0% ± 8.3% | +27.9 |
| `tg_m4_w256_4000` | `cur_tg_m4_w0_4000` | 54 - 46 | 54.0% ± 8.8% | +27.9 |
| `tg_m4_w128_4000` | `cur_tg_m4_w0_4000` | 51 - 49 | 51.0% ± 7.7% | +6.9 |

- **Phase 4A & 4B 200 局决赛（~0.48s 等时间，新种子段）**：

| 对局 | 战绩 (200局) | 胜率 (95% CI) | Elo |
| :--- | :---: | :---: | ---: |
| `tg_m6_cs0.3_w32_4000 (lb=16)` vs `puct_c0.75_w64_4750 (lb=32)` | 89 - 111 | 44.5% ± 5.7% | -38.4 |
| `tg_m6_cs0.6_w32_4000 (lb=16)` vs `puct_c0.75_w64_4750 (lb=32)` | **98 - 102** | **49.0% ± 6.2%** | **-6.9** |
| `tg_m6_cs0.6_w64_4000 (lb=16)` vs `puct_c0.75_w64_4750 (lb=32)` | 92 - 108 | 46.0% ± 6.3% | -27.9 |
| `puct_c0.75_w32_4750` vs `puct_c0.75_w64_4750` | **105 - 95** | **52.5% ± 5.6%** | **+17.4** |
| `puct_c1.0_w64_4750` vs `puct_c0.75_w64_4750` | 101 - 99 | 50.5% ± 4.7% | +3.5 |
| `puct_c0.5_w64_4750` vs `puct_c0.75_w64_4750` | 93 - 107 | 46.5% ± 5.4% | -24.4 |
| `puct_c0.75_w64_4750` vs `cur_tg_m4_w0_4000` | **117 - 83** | **58.5% ± 6.1%** | **+59.6** |

> 阶段性结论：已暂将 `puct (c_puct=0.75, world_cap=32, leaf_batch_size=32)` 推至勃艮第线上（相对旧版 `turn_gumbel(m=4, w=0)` 合计约 `+77 Elo`），但如第 3 节复盘所示，`turn_gumbel` 与 `turn_puct` 仍有显著未释放空间。

---

## 2. 当前 `gumbel` / `turn_gumbel` 的 5 大不足（源码定位 + 实测证据）

### 2.1 工程缺陷 1：普通 `gumbel` 按 slice（`16→8→4→2`）强制打断 GPU 合批（最严重性能坑）

- **源码位置**：`engine/search/net_mcts.cpp` 第 1237–1242 行、1632–1635 行：
  ```cpp
  auto gumbel_round_ends = [&](int sim_index) {
    if (!gumbel) return false;
    return gumbel_cfg.turn_batch_slices
        ? (gumbel_stage_end[static_cast<size_t>(sim_index)] != 0)
        : (gumbel_slice_end[static_cast<size_t>(sim_index)] != 0);
  };
  ...
  if (inflight_sims >= leaf_batch || gumbel_round_ends(sim)) flush_pending();
  ```
- **问题本质**：`turn_batch_slices` 目前只允许 `algorithm="turn_gumbel"` 配置，普通 `algorithm="gumbel"` 硬编码为 `false`。结果即便设置 `leaf_batch_size=32/64`，普通 `gumbel` 每走完 1 个 slice（当前存活的 `m` 个动作各走 1 次）就强行 `flush_pending()`：
  - `m=16` 阶段 batch 上限 16；`m=8` 上限 8；`m=4` 上限 4；**决胜 `m=2` 阶段（占总模拟量 ~25%）每 2 个叶子就调用一次 GPU 推理！**
- **实测代价**：
  - 勃艮第：普通 `gumbel (lb=16)` 仅 `3,296 sims/s`，而打开 stage 合批的 `tg_nodag (lb=32)` 高达 **`12,170 sims/s`（3.7× 快，反超 PUCT 的 `9,941 sims/s` 22%）**。
  - 卡卡颂：普通 `gumbel (lb=64)` 仅 `2,391 sims/s`，远低于 `puct (lb=64)` 的 `4,557 sims/s`（慢 1.9×）。
- **修复建议**：将 stage 级合批作为通用能力开放给普通 `gumbel`（例如 `gumbel_batch_slices`，或默认在 halving stage 边界 flush 而非每个 slice flush），因为同一 stage 内候选动作集合不变，`gumbel_root_edge` 已按 `visit_count + virtual_loss == target` 正确推进。需配合验证 CRN 配对与棋力是否完全无损。

### 2.2 工程缺陷 2：`gumbel_sigma_q` 与内部选边存在频繁堆分配与重复 `log`/`exp`

- **源码位置**：`engine/search/net_mcts.cpp` 第 330–405 行：
  - `gumbel_sigma_q()` 每次调用都在堆上分配 `std::vector<double> completed(n)`（第 351 行）；
  - `gumbel_interior_edge()` 在每个内部节点下降时都对全部合法边重算 `safe_log(prior)` 与 `std::exp(...)`（第 382–391 行）；
  - 单步 4,000 sims 搜索会触发数万次 `malloc/free` 与超越函数计算。
- **修复建议**：将 `completed` 提升为搜索局部可复用 buffer（与 `gumbel_scratch` 同生命周期）；在节点展开时缓存 `log_prior` 或避免重复 `safe_log`。

### 2.3 工程缺陷 3：`turn_dag_share` 开启后的 CPU 同步开销拖低吞吐 ~28%

- **实测现象**：勃艮第 Phase 1 中，`tg_m8_lb32_nodag` 达 `12,170 sims/s`，开启 `turn_dag_share` 后降至 `8,727 sims/s`（慢于 `puct_lb32` 的 `9,941 sims/s`）。
- **原因**：`turn_aware` 开启时，`backup()` 在路径上每个节点都要维护 `turn_value` / `turn_q`（见 `net_mcts.cpp:1060-1115`），且当 `turn_max_tau == 0` 时仍走了一段重复判定逻辑。优化分支预测与仅对 `det_same_player` 路径做轻量更新可缩窄这部分开销。

### 2.4 算法短板 1：高预算下的硬截断 `m` 与 Sequential Halving 强制均分预算

- Gumbel 论文的核心优势在**超低预算（2–64 sims）下的策略改进保底**。到了数千 sims 高预算线上推理时：
  1. **硬截断 `m`**：只考虑先验 Top-`m` 动作，可能直接漏掉排在第 `m+1` 名之后但深搜能翻盘的战术连招（勃艮第高预算下 `m=4→6` 暴涨 `+92.5 Elo` 即是明证）。
  2. **预算平均摊派**：Sequential Halving 在每轮淘汰前必须把预算均分给所有幸存动作，即便第 1 招已大幅领先，仍要给弱候选耗费大量模拟量；而紧探索 PUCT 可把 70%+ 算力集中砸在最有悬念的 1–2 条主线上，获得显著更深的战术视野。

### 2.5 算法短板 2：根部决策保留先验偏置 + 不支持墙钟 `time_limit_ms`

- **先验残余偏置**：`net_mcts.cpp:1680-1695` 中 Gumbel 最终按 `logit(prior) + sigma(completedQ)` 决胜，即使在 4,000+ sims 下仍带着原始网络先验权重（勃艮第 Phase 4A 中 `c_scale: 0.3 → 0.6` 立刻从 `44.5%` 跳到 `49.0%`，说明高预算下原配置过度迷信 prior、低估了深搜 Q）。
- **无墙钟控时**：Sequential Halving 要求预先排定总模拟数表，`time_limit_ms` 强制必须为 `0`（`net_mcts.cpp:1810, 1866`），面对线上不同局面分支因子/耗时波动，只能靠静态 `sims_per_sec` 估算，无法像 PUCT 那样精确卡死墙钟时间。

---

## 3. 本轮勃艮第实验未测透的边界（交接前需补测项）

回顾 Phase 4A（`tg_m6_cs0.6_w32_4000` vs `puct_c0.75_w64_4750` 打成 `98:102 = 49.0% ± 6.2%`），`turn_gumbel` 实际存在 **4 处未探到拐点的欠调空间**：

1. **`m` 未摸顶**：`m=4 → 6` 涨 `+92.5 Elo`，但未继续测 `m ∈ {8, 12, 16}`（且 Phase 1 显示 `m=16, lb=32` 吞吐反而更快达 `9,548 sims/s`）。
2. **`c_scale` 未摸顶**：`cs=0.3 → 0.6` 涨 `+31.5 Elo` 呈单调上升，未继续测 `cs ∈ {0.8, 1.0, 1.2}`。
3. **`leaf_batch_size` 未对齐最优吞吐**：Phase 4A 给 `turn_gumbel` 写死了 `lb=16`（仅按 `4,000 sims` 配额），而 `lb=32/64` 实测可达 `8,727–9,548 sims/s`，等时间本可配到 `4,300–4,550 sims`。
4. **`turn_max_mix=0.25` 未叠加**：Phase 3 单因素显示 `mix=0.25`（`58%`）优于 `mix=0`（`54%`），但未与 `m>=6, cs>=0.6, w=32` 组合测试；此外还需在最新 **Step 9600+（或收官 Step 9800）** 网络及 **1s / 3s** 多档预算下验证。

> **调优铁律提醒**：后续实验凡是胜出参数落在扫描网格边界（单调上升未出现倒 U 拐点），**必须继续向边界外扩档直到观察到明确拐点**，绝不可在边界处提前定冠。

---

## 4. 新算法方向：`turn_puct` 设计与实施指南

### 4.1 核心动机

在**单回合连续多步确定性动作 → 回合末随机转移/换手**的桌游（勃艮第、自然和弦、方舟等）中：
- `puct` 拥有**无 `m` 截断 + 集中深挖主线 + 满批 GPU 并发 + 支持 `time_limit_ms` 墙钟控时**的高预算王牌；
- `turn_gumbel` 拥有**同回合确定性子 DAG 估值共享 (`turn_dag_share`) + Expecti-Softmax-Max 回传**的回合结构红利；
- 目前 `net_mcts.cpp` 将 `turn_aware` 逻辑硬绑定在了 `const bool turn_aware = gumbel && (...)`（第 1048 行），导致 PUCT 完全享受不到回合感知机制。

**`turn_puct` 的目标**：在保留 PUCT 全部高预算优势与高吞吐的同时，将多步同玩家确定性回合的结构特性原生融入 PUCT 树搜索。

### 4.2 四大核心机制（全部支持独立消融开关）

| 参数名 | 类型 / 默认值 | 解决的问题 | 详细机制 |
| :--- | :--- | :--- | :--- |
| **`turn_dag_share`** | `bool` / `true` | 普通 PUCT 的 DAG 仅复用了已展开节点的 NN 评估，但每条边仍用各自路径的 `e.value_sum / e.visit_count`。同回合换动作顺序到达同一中间节点 `child` 时，后探索的路径吃不到 `child` 已有数百次深搜估值。 | 对确定性同玩家边（`e.det_same_player && e.has_turn_q`），实时同步 `child.turn_value` 至 `e.turn_q`；PUCT 选边时用 `q = (e.turn_q * e.visit_count - e.virtual_loss) / (e.visit_count + e.virtual_loss)`，既共享 DAG 估值，又完整保留并发 `virtual_loss` 防撞车。 |
| **`turn_max_tau` / `turn_max_mix`** | `float` / `0.0, 0.0` | 同玩家连续确定性子树内己方拥有完全控制权，真实最优值接近 Max；普通 PUCT 的纯 Mean 回传会让探索劣质分支拉低父节点 Q。 | 仅在同玩家确定性转移上启用访问量加权 Softmax-Max 与 Mean 的线性混合（`mix ∈ [0, 1]`）；遇换手或随机分支（`!det_same_player`）自动退回 Expecti-Mean，避免纯 Max 的 Maximizer's Bias。 |
| **`turn_c_puct`** | `float` / `0.0`（沿用 `c_puct`） | 回合内连续 2–5 步是确定性组合优化，跨回合/对手步带强随机噪声，共用单一 `c_puct` 往往顾此失彼。 | 下降过程维护 `in_root_turn` 标志（一旦遇到 `to_play != root_player` 或非确定性边即置 `false`）；`in_root_turn == true` 时采用 `turn_c_puct`，其余节点采用 `c_puct`。 |
| **`turn_root_select`** | `str` / `"visits"` (`"visits"` \| `"lcb"` \| `"q_filtered"`) | 高预算 PUCT 偶尔出现「早期次优招 `N` 略高，后期真优招 `Q` 明显更高但 `N` 差几十次落选」。 | `"visits"`：与原 PUCT 一致；`"lcb"`：最大化 `Q_i - z / sqrt(N_i)`；`"q_filtered"`：在 `N_i >= alpha * max_N`（如 `alpha=0.25`）的高频候选里选最高 `turn_q`。用于严格消融验证是否真涨 Elo。 |

*(可选进阶研究项)*：
- **同回合换序重复访问抑制（`turn_dag_dedup`）**：当同一回合内两条不同顺序路径指向同一个 `child`，探索项 `u` 是否参考 `child.visit_count` 而非单边 `e.visit_count`（注意避免破坏根节点各合法动作的独立访问分布，建议先消融验证上述 4 项后再单独评估）。

### 4.3 精确代码落点（改动面极小）

1. **`engine/search/net_mcts.cpp`**：
   - 将 `TurnParams` 从 `GumbelParams` 中拆出共享结构体（或同时给 `TurnPuctParams` 使用）：`turn_dag_share`、`turn_max_tau`、`turn_max_mix`、`turn_c_puct`、`turn_root_select`、`turn_lcb_z`。
   - 第 1048 行解耦：`const bool turn_aware = turn_cfg.turn_dag_share || (turn_cfg.turn_max_tau > 0.0f && turn_cfg.turn_max_mix > 0.0f);`（不再要求 `gumbel == true`）。
   - 第 1455–1478 行 PUCT 选边循环中：
     - 若 `turn_cfg.turn_dag_share && e.det_same_player && e.has_turn_q`，用 `(e.turn_q * static_cast<float>(e.visit_count) - static_cast<float>(e.virtual_loss)) / static_cast<float>(n_eff)` 计算 `q`；
     - 根据 `in_root_turn` 选择 `eff_c_puct = (in_root_turn && turn_cfg.turn_c_puct > 0.0f) ? turn_cfg.turn_c_puct : cfg_.c_puct`。
   - 第 1656–1680 行根部选招：当 `!gumbel` 时按 `turn_root_select` 分派 `"visits"` / `"lcb"` / `"q_filtered"`，并将选出的 `best_edge` 同步到 `stats->selected_action`（确保 `choose_root_action` 在 `temperature==0` 时尊重该选择）。
   - 新增 `TurnPuctSearchAlgorithm`（`name() = "turn_puct"`, `supports_selfplay() = true`，支持 `time_limit_ms`、`world_cap`、`fpu_reduction`、`opponent_selection`、`root_dirichlet`、`cover_root_edges`），在 `register_builtin_tree_searches()` 注册。
2. **`training/search_schema.py`**：
   - 注册 `SearchAlgorithmSchema(name="turn_puct", supports_selfplay=True, params={...})`。
3. **编译与单测**：
   - 增量重编 C++ 扩展；
   - 补充单测覆盖：参数校验、确定性单回合游戏 DAG 共享等价性、换手自动切回 Expecti-Mean、`turn_puct (全部关)` 与裸 `puct` 逐位一致、`time_limit_ms > 0` 控时与 `world_cap > 0` 兼容性。

### 4.4 建议的下一步严谨评测路线（给接手 Agent）

1. **Step A（先修引擎再比速度）**：
   - 完成普通 `gumbel` 的 stage 合批开关 + `gumbel_sigma_q` 堆分配消除；
   - 实现并单测 `turn_puct`。
2. **Step B（勃艮第 Step 9600/9800 决战：三方公平等时间 200 局）**：
   - 先做 Phase 1 GPU FP16 单桌吞吐重标定（覆盖 `puct`、`turn_puct`、满配 `turn_gumbel lb=32/64`）；
   - 先把 `turn_gumbel` 边界测透（`m=8/12/16`、`cs=0.8/1.0/1.2`、`mix=0.25`、`w=16/32` 直到出现拐点）；
   - 再对 `turn_puct` 做单因素消融（`turn_dag_share` → `turn_c_puct` → `turn_max_tau/mix` → `turn_root_select`）；
   - 最后拿最强 `turn_puct` vs 最强 `turn_gumbel` vs `puct (c=0.75, w=32)` 在 **~0.5s 和 ~2.0s 两档预算**下各跑 **200 局同种子换边**定冠。
3. **Step C（推广至自然和弦 B 面、卡卡颂、璀璨宝石）**：
   - 自然和弦 B 面：直接用 `turn_puct` vs `turn_gumbel` vs `puct` 做 200 局高预算对决；
   - 卡卡颂 & 璀璨宝石：用修好 stage 合批的新 `gumbel` 与 `puct` 重新校准吞吐并做 200 局等时间对决。

---

## 5. Step A 工程与算法升级落地记录（已实现并验证）

在原设计基础上，已完成引擎第一批核心优化并合入 `engine/search/net_mcts.cpp`、`training/search_schema.py` 及回归测试 `tests/framework/test_turn_puct_and_gumbel_batch.py`：

### 5.1 新增与优化清单

1. **普通 `gumbel` 开放 Stage 级 GPU 合批（`gumbel_batch_slices`）**
   - 默认 `false` 保持历史测试与旧配置兼容；设为 `true` 后在 Sequential Halving stage 边界 flush，单桌吞吐由 `3,512` 跃升至 **`13,097 sims/s`（3.73×）**。
2. **消除 `gumbel_sigma_q` 热路径堆分配 + 缓存 `Edge::log_prior`**
   - 节点展开及根先验扰动后一次性写入 `log_prior`，`gumbel_sigma_q` 复用搜索级 `completed_buf`，消除热路径 `malloc/free` 与重复 `std::log`。
3. **实时 DAG 估值共享（`resolve_live_edge_q`）**
   - 对 `det_same_player` 确定性同玩家边，选边时直接在线读取 `nodes[e.first_child]` 的实时均值 / `turn_value`，彻底消除换序汇合路径的滞后 `e.turn_q`，并在 `turn_max_tau == 0` 时完全跳过 `backup()` 里的额外循环；`turn_gumbel (dag=T)` 吞吐从旧版 `8,727` 提至 **`12,509 sims/s`（+43%）**。
4. **Empirical-Bayes 收缩 `turn_max`（`turn_max_shrink`）**
   - 同时支持 `turn_gumbel` 与 `turn_puct`：在 Softmax-Max 前先将低访问边估值向节点均值收缩 \(\tilde{q}_e = (N_e q_e + m_0 \bar{v}) / (N_e + m_0)\)，抑制低访问 NN 幻觉引发的 Maximizer's Bias。
5. **内置新算法 `turn_puct`（`supports_selfplay = true`，支持 `time_limit_ms` / `world_cap` / `fpu_reduction` / `root_dirichlet`）**
   - 全部机制支持独立消融，且全关时与裸 `puct` 逐位一致：
     - `turn_dag_share`（默认 `true`）：实时 DAG 估值共享
     - `turn_crn_worlds`（默认 `false`）：**Root-Edge-Aligned CRN**，按根边独立游标锁步遍历同一世界序列 `W[0], W[1], ...`，消除 PUCT 的世界混叠方差
     - `turn_collision_flush`（默认 `false`）：大 batch 叶子碰撞自适应早 flush + `det_same_player` 子节点级 Virtual Loss 感知
     - `turn_c_puct`：回合内确定性阶段独立探索系数（`0.0` 沿用 `c_puct`）
     - `turn_dag_dedup`：仅限 `depth >= 1 && in_root_turn` 内部节点的置换去重分母混合系数 `[0, 1]`
     - `turn_root_warmstart_k` / `turn_root_warmstart_visits`：轻量 CRN Top-k 根预热
     - `turn_root_select`（`visits` / `lcb` / `var_lcb` Welford 在线方差 LCB / `q_filtered`）+ `turn_lcb_z` / `turn_q_filter_alpha`

### 5.2 升级后 RTX 4070 Ti SUPER GPU FP16 单桌吞吐重标定（`burgundy_2p.onnx`，1,000 sims/步）

| 配置 | 中位耗时 | P90 耗时 | 实测吞吐 (`sims/s`) | 平均唯一评估数 |
| :--- | ---: | ---: | ---: | ---: |
| `gumbel` 旧版 (`m8, lb16, batch=F`) | 284.7 ms | 339.0 ms | 3,512 | 974.2 |
| **`gumbel` 新版 (`m8, lb32, batch=T`)** | **76.4 ms** | **82.7 ms** | **13,097 (`3.73×`)** | 942.0 |
| **`turn_gumbel` (`m8, lb32, dag=T`)** | **79.9 ms** | **83.5 ms** | **12,509**（旧 `8,727`，**+43%**） | 958.6 |
| `puct` (`c0.75, lb32, w32`) | 78.4 ms | 82.3 ms | 12,762 | 956.8 |
| `turn_puct` (`dag, lb32, w32`) | 80.1 ms | 82.8 ms | 12,478 | 957.7 |
| **`turn_puct` (`dag+crn+flush, lb32, w32`)** | **78.3 ms** | **84.7 ms** | **12,773**（与裸 PUCT 零开销持平） | **961.0** |

> 回归验证：`tests/framework/test_turn_puct_and_gumbel_batch.py` 与既有 MCTS / `world_cap` / 隐藏信息不变量套件全部通过。由于 `turn_gumbel` 吞吐提升 +43%、普通 `gumbel` 提速 3.73×、且 `turn_puct` 零损耗落地，下一步应基于最新网络重跑勃艮第等时间搜索调优（Step B）。
