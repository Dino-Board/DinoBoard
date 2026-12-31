---
name: new-game-playbook
description: DinoBoard 新游戏开发与 V2 迭代端到端手册 — 官方规则书与开源实现差分测试、基于社区高阶策略的 Token Transformer / 稀疏注意力 / RelationBias 编码设计与流派（显式/隐式）胜利占比监控、自回归 Transformer 信念网络、轻量启发式或 V1 教师引导、主推 CPO-KLENT（+ Muon / 开局与中盘探索 / 异步多卡）及备选 AlphaZero MCTS 训练配置、CUDA FP16 吞吐调优，以及基于 V1 的大预算裸 Gumbel（c / m / w）搜索调优（对照 AlphaGo puct=1.4）。凡涉及添加新游戏、设计编码器/信念网络、流派生态统计与失衡排查、CPO-KLENT/AlphaZero/KataGo 配置、样本增强/对称增强、启发式引导、防过拟合调参、吞吐调优、搜索调参或训练 V2 模型时使用。
---

# DinoBoard 新游戏与 V2 迭代工程手册

为每款 DinoBoard 新游戏或 V2 架构升级遵循以下 7 步流程。同步参照主仓 `/home/administrator/DinoBoard/.claude/skills/` 下的子技能（`onboarding`、`game-rules`、`game-ai`、`game-test`、`training`、`value-overfit`、`eval-model`）。

## 必做 7 步检查清单

```text
- [ ] Step 1：官方规则书 PDF + 开源引擎差分测试（≥ 1,000 局，0 差异）
- [ ] Step 2：社区高阶策略调研 + 主仓同类游戏对标 → ① Token Transformer 编码器（稠密 vs 稀疏注意力、RelationBias、棋盘无关泛化、状态规范化）；② 提炼社区核心流派并在 `episode_stats_extractor` 埋点每种流派胜利比例（显式胜利路径 / 隐式流派分类），监控训练是否失衡
- [ ] Step 3：社区高阶策略调研 + 主仓同类游戏对标 → 信念追踪器与自回归 Transformer 信念网络（仅当隐藏信息与玩家决策强相关时）
- [ ] Step 4：轻量教师引导（冻结 V1 / 开源强 AI / 策略规则启发式）— 极小预算，尽早切回纯自弈
- [ ] Step 5：训练与防过拟合（分两节）— **5.1 无搜索训练路线（主推 `CPO-KLENT`）**：On-Policy 纯终局 z + `alpha/beta` 熵与信任域 + `cpo` 多 Follower + `opening_exploration`/`midgame_start` + `opponent_pool` + `score_head`/`ema`；**5.2 搜索训练路线（备选 `AlphaZero`）**：MCTS + 回放池 `reuse < 1.0` + 对称增强 + 全套 KataGo 防过拟合
- [ ] Step 6：硬件吞吐调优（FP16 CUDA Graphs 2 的幂 `batch_size`，标定 `workers` / `leaf_batch_size` / 线程数）
- [ ] Step 7：评测与大预算上线搜索调优（`scripts/search_arena.py`）— **训练期定期评测**一律用零调参 **`PUCT (c_puct=1.4)`**（每 ~2 `4090 * 天`、即 `4 * 4090` 下每 12h 测 200 局，占总训练算力 ~1%）；**发版冲上限**按 RTX 4070 Ti SUPER FP16 `3.0s/步` 深树 A-B-B-A 标定 → **`1.0s` 预算档**裸 `gumbel` 单变量扫 `c → m → w` → **`3.0s` 等墙钟 `puct=1.4` 硬性守门终审**（换互斥种子；**唯有击败/战平满配同 `w_3s*` 的 `puct=1.4` 才可上 `gumbel`，否则由升级版 `puct=1.4` 守门上线！**）
```

## 每步核心准则

1. **规则与差分校验**：下载官方规则书 PDF（如对接 BGA 则核对 BGA 勘误与平局细则）。寻找开源实现跑 `>= 1,000` 局同随机种子差分测试，严格比对状态转移、合法动作集、计分与平局判定。
2. **Token Transformer 编码器**：先读 BGG/论坛高阶攻略并参考主仓现代 `token_transformer` 游戏（`harmonies`、`carcassonne`、`brass`、`burgundy`、`arknova`、`6nimmit`、`forestshuffle`）。当 token 数 `<= ~120` 时优先**全稠密注意力**；仅当 token 极多或强图局部结构时才开 `graph_sparse_mask = true`。务必单测验证 `RelationBias`（`links @ key^T`）存在非零边；**保留 `"value_pool": "type_pool"` 并遵循「逐牌独立事实 / 共享预算规划标志 / 去重预估收益」三层分离原则（防 Value Hacking 且不蒙蔽 Policy 视野，详见下文专节）**——严禁用贪心预算结果去抹零单卡真实的 `affordable / has_place / can_build / synergy` 独立可行事实，只在可累加的计划收益通道与全局手牌预估总分上按共享预算和终局剩余行动硬上限去重，并显式单列 `in_budget_plan` 规划选中标志；在状态层规范化顺序无关状态（如骰子排序）；将 `token_dim` 对齐到 8 的倍数以吃满 FP16 Tensor Core。
3. **信念网络（统一自回归 Transformer）**：仅当对手暗牌/隐藏目标与公开行动强相关时训练信念网，**统一采用自回归 Transformer 信念网络**（将视角掩码后的公开实体、未知牌池统计与公开行动/选秀/弃牌事件编码为结构化 Token，按 `sequence_nll` 在均匀合法发牌对数先验上逐元素自回归联合采样整套隐藏状态；禁止沿用旧式 `mlp` 分类/边际+IPF、`per_entity` 或定长倒序填充扁平向量编码）；纯公开随机抽袋/盲摸无需神经信念网。
   - **规模上限（严禁反超 PV 主网，方舟 16M 实战红线）**：自回归信念网络的层数**严禁超过 PV 主干网络**；大桌游推荐 **`4~6` 层**（如 `d256×4` 或 `d384×5`），**绝不配成 `10+` 层反超主网**。
   - **Stage 1 跟训开销红线（`belief_target_replay_ratio = 0.20 ~ 0.30`）**：
     - Stage 1 `CPO-KLENT` 无搜索自弈期间，**自弈本身不调用信念网推理**，信念网仅在 GPU 上顺带跟训。
     - 必须将 Stage 1 的 `belief_target_replay_ratio` 控制在 **`0.20 ~ 0.30`**，并监控每步日志确认 `train` 总耗时与 `selfplay` 耗时匹配；**严禁因跟训过深的信念网吃掉 `> 50%` 单步墙钟时间反客为主拖慢主网迭代**。
4. **仅做轻量引导**：教师优先级为冻结 V1 > 强开源 AI > 紧凑策略 C++ 启发式。比例克制、尽早退出（如 `initial_ratio ~0.5–0.7`，短 `hold_steps`，总步数 `< 3%` 内衰减至 0），避免继承教师盲区。走 `klent`/`ppo` 时优先短跑 AlphaZero 引导热启动后，再以 `--init-from <warmstart>/checkpoint.pt` 接纯自弈（`initial_ratio: 0.0`）。
5. **训练与防过拟合**（全路线强制纯终局回报 `z` — **绝不**使用 TD(λ)/GAE 自举；`token_transformer` 优先 `"optimizer": {"type": "muon"}`）：
   - **5.1 无搜索训练路线（主推：`CPO-KLENT`，见 `docs/TRAINING_ALGORITHMS.md`）**：
     - **核心防过拟合视角**：无搜索 On-Policy 每步现产 2048 局、`epochs=1–2` 用完即弃，天然免疫回放池重复刷样本导致的 Value 记忆化；真正的风险是**策略早熟坍缩、开局锁死与循环遗忘**，对应 5 层防线：
       1. **`alpha` 熵正则 + `beta` 信任域**（如 `alpha=0.04→0.02, epochs=1`，`<=4M` 小网取 `beta=0.8~1.2`，**`8M/12M/16M` 中大网无论是否带对称增强一律取 `beta=0.6~0.85`** 防策略梯度被 Value/Q 淹没）；
       2. **CPO 多 Follower 耦合探索**（`num_followers=3, kl_to_leader=0.08, ess_target=0.88, diversity_coef=0.02, is_clip=2.0`），推理仅导出 Leader（零开销）；
       3. **`opening_exploration` + `midgame_start`**（前缀步自动过滤不进梯度，专治无搜索模式坍缩）；
       4. **`opponent_pool`**（`self_ratio=0.8, size=20~24, target_score=0.55, opponent_pool_max_distinct=4`）防循环遗忘；注意 C++ `SharedEvaluatorCache` 为每个对手快照独立维护 ORT `BFCArena`，`T >= 100` + 2D `RelationBias` + 大 `evaluator.batch_size`（`1024~2048`）模型单会话常驻 `~1.5–2.0 GiB`，严禁照搬 `DINO_EVAL_CACHE_MAX=128`（累积 10+ 快照即撑爆 24GB 显存），须设 **`DINO_EVAL_CACHE_MAX = opponent_pool_max_distinct + 2`**（如 `6` 或默认 `8`）；
       5. **`score_head`（`0.5`）+ `ema`（`0.99`）** 补足表征密度并平滑自弈权重。
     - **对称样本增强（已原生支持）**：棋盘类游戏开启 `symmetry_augmentation: true` 后，`KlentTrainer` 会对 `(state, legal_mask, action_id)` 同步施加随机群变换（支持静态表 `SymmetryAugmenter` 与样本相关 `SampleSymmetryAugmenter`，终局 `z` 不变）；`playout_cap` / `selfplay_search` / `replay_buffer` / `tail_solve_enabled` 等则属于搜索路线专有项，不用于无搜索训练。
   - **5.2 搜索训练路线（备选：`AlphaZero`，强制纯 `PUCT` 训练，严禁 `Gumbel` 训练！）**：
     - **MCTS 训练搜索铁律（严禁 `selfplay_search: gumbel`）**：凡走 MCTS 带搜索训练（含冷启动热身、完整 AlphaZero 训练及 CPO-KLENT 后的搜索微调），**一律强制使用默认 `PUCT`（严禁配置 `selfplay_search.algorithm: "gumbel"` 或 `"turn_gumbel"`！）**。Gumbel 蒸馏目标 $\log \pi_t + \sigma(\hat{Q})$ 无有限熵不动点、硬禁了 `root_policy_temperature` 与 `dirichlet_shaped`，且中高 sim 下压小 `c_scale` 会同步锁死内节点，长训必引发慢性先验过尖与战术盲区（如 `azul_tok` 历史事故）；Gumbel **仅限**训练完成后的线上推理候选（且须过 `PUCT=1.4` 守门）。
     - **核心防过拟合视角**：靠回放池多步采样，首要防**小窗口重复刷旧样本导致 Value 记忆化**——直接在 `training` 中配置 **`"target_replay_ratio": 0.8`（严格 `< 1.0`；短程搜索微调可设 `1.2~1.6`）** 由框架按当步真实入池样本自动缩放批次数（避免 `playout_cap` 快搜过滤导致手动 `train_batches_per_step` 膨胀 4 倍，同时信念网自动按全步独立锁准回放比）、`replay_buffer >= 100` 步（`float16` compact）、`symmetry_augmentation: true`（棋盘无关编码器白拿 8–12× D4/D6 样本），配齐 KataGo-PUCT 套件（`c_puct: 1.4`、`fpu_reduction: 0.2`、`dirichlet_shaped: true`、`root_policy_temperature: 1.25 -> 1.1`、`playout_cap`、`score_head`、`score_breakdown_head`、`ema`、指数 `temperature_schedule`、`opening_exploration`、`midgame_start`、`opponent_pool`）。
     - *衔接提示*：短跑 AlphaZero 引导热启动后，可直接 `--init-from <warmstart>/checkpoint.pt` 切入主推的 `CPO-KLENT`（`initial_ratio: 0.0`，开 `alpha_schedule` 余弦退火至 `0.015`）；`CPO-KLENT` 退火结束后亦可直接对原运行目录原生 `--resume` 切回 `"algorithm": "alphazero"`（`MuonAdamW` 自动卸载 `klent_q_head`/`cpo_heads` 并保留主干动量，配 `mcts_selfplay_overrides.simulations: 800`、`target_replay_ratio: 0.85`（详见下文「三段式管线用法」）与 `lr_schedule.start_step`）做 ~4 `4090 * 天`（`4 * 4090` 下 ~1 天，按 `KLENT : 微调 = 5 : 1` 算力配比）`PUCT-800` 搜索微调；`ppo` 仅作次要对照（降 `lr: 1e-4` 且不支持 `ema`）。
6. **硬件吞吐调优（只动数学等价旋钮，严禁调算法超参刷假 `wall_smp/s`）**：
   - **合法的真工程吞吐旋钮（数学严格等价，必调）**：对照 `training/performance.md`，依据瓶颈切分训练/自弈卡拓扑（KLENT 训练重用 `3+1`、MCTS 自弈重用 `4卡串行` 或 `1+3`）、开启 `async_selfplay: true`、`on_policy_amp: "bf16"`、仅改显存切分不改梯度步长的 `on_policy_microbatch_size`、开启 `DINO_PREFER_FP16=1` 并把 `evaluator.batch_size` 严格取 **2 的整次幂**（配 `batch_timeout_us` / `num_inference_threads`）、调优 `runtime.workers` / `leaf_batch_size` / CPU `OMP_NUM_THREADS` 及 `DINO_EVAL_CACHE_MAX = opponent_pool_max_distinct + 2`，将 GPU 利用率压满至 `~95–100%`。
   - **Muon `minibatch_size` 双边红线与 `lr` 比例缩放（SNR 相变律）**：在 Muon（Newton-Schulz 正交归一化固定步长 $\Delta W \propto \text{lr}$）下，**`epochs` 必须保持 `1`**（最多 `2`），**既严禁把 `minibatch_size` 拉大到 `8192/16384`**（仅 `mb=6` 更新饥饿），**也严禁在中后期大模型中盲目缩至 `1024` 而不下调 `lr`**（小批采样噪声 $\sim 1/\sqrt{M}$ 被 NS 归一化放大为正熵漂移 `d_ent_ema > 0` 与策略崩塌）。实测黄金甜点为 **`epochs = 1, minibatch_size = 4096`**（`~86k` 样本下 `mb ~ 20–30`，单步最快且 `d_ent_ema < 0` 稳步下降）；若 `--resume` 将 `minibatch_size` 缩小 $k\times$，**必须按 `~1/sqrt(k)` 至 `1/k` 同步下调 `lr`** 将单步 `ACTUAL_KL` 锁在 `~1e-3..2e-3`。此外，大网络严禁同时配高 `beta (>=1.5)` + 偏高 `lr` + 偏小 `score_head.scale`，以免主干 Policy 梯度被 Value/Q 淹没导致 `POST_KL > TARGET_KL` 反向过冲；多子步游戏需额外盯中盘主阶段真实 `H(mid)`，防低分支子步拉低全局 `ent0` 掩蔽未收敛态（详参 `dinoboard-cpo-klent-tuning` §2 注记 4）。
7. **评测尺子与上线大预算搜索调优（解耦两段式）**：
   - **训练期定期评测（Benchmark）— 一律用 `PUCT`**（零调参、极难犯错、跨代/跨算法对比公平）：
     - 固定 **`PUCT (c_puct=1.4, fpu_reduction=0.2)`**，确定性游戏 `world_cap=0`，随机/隐藏信息游戏 `world_cap ≈ √S_bench`（取最近 2 的幂，严禁 `1`）；
     - **CPO-KLENT / 重策桌游深搜评测铁律**：严禁用 `PUCT-64` 等浅搜盯进度——浅搜受 1–2 层先验与随机噪声主导，会彻底掩盖主干与 Value Head 的深层长局增益（勃艮第同种子 200 局实测：`Step 16,200→18,000→19,200` 在 `PUCT-64` 下呈 `43.0%→41.5%→50.0%` 假横盘，而在 `PUCT-1000` 下为 **`48.0%→53.0%→60.5%`** 单调跃升 `+74 Elo`），且周期测评每步换种子有 `±7%` 波动；因此重策游戏必须采用**较大搜索量 `S_bench ∈ [2000, 4000]`（如 `simulations: 3000, world_cap: 64`）**，并在 `selfplay_concurrency` 中设 **`"eval_leaf_batch_size": 16`**（框架在 `eval_every` 步自动暂停异步自博弈、吃满全部 GPU 并通过局部栈 `EvaluatorPool` 跑完后自动释放显存），排查疑似退步必须固定同种子深搜回测。
   - **发版上线 `3.0s/步` 裸 `gumbel` 调优（统一基准：RTX 4070 Ti SUPER FP16）**：冻结目标 ONNX（FP32 + FP16），默认锁死 **裸 `gumbel`**（`gumbel_batch_slices=true`、`gumbel_c_visit=50.0`、`gumbel_noise=false`；大预算禁开 `turn_dag_share=true`，约亏 `-25 Elo`），仅调 3 个算法符号：**`c`**（`gumbel_c_scale`，全游戏通用标尺 `1.0`）、**`m`**（`gumbel_num_considered`，为控网格成本默认按 2 的整次幂档位扫，`net_mcts.cpp` 亦支持非 2 的幂如 `12`）、**`w`**（`world_cap`，纯确定性游戏填 `0`）：
     - **Step 1 — 深树吞吐标定（A-B-B-A）**：单桌 4070 Ti SUPER FP16，**必须在目标 `3.0s` 深度（`≥ 30,000 sims` 或实估 `S_3s`）+ 完整 `max_game_plies`（覆盖开/中/残全盘）**下，分别对 **裸 `gumbel`** 与基准 **`puct (c_puct=1.4)`** 做 A-B-B-A 对称测速，扫 `leaf_batch_size ∈ {32, 64, 128, 256}`，在 `exp/sim ≥ 0.985` 下各自取 `eff_leaf/s` 峰值作 `lb*` 并同时盯 `P90 ms`，换算 `S_3s = sims/s × 3.0` 与 **`S_1s = S_3s / 3`**（`gumbel` 必须 `time_limit_ms=0`）。
     - **Step 2 — `1.0s` 预算档单变量扫 `c → m → w`（预算 `S_1s`）**：仅与 `3.0s` 相差 3× 跨度（快 3 倍且无大跨度漂移）。同种子交换先后手星型配对赛（`--anchor`，150–200 局，单卡 `--threads 4~6`，多卡各绑 `CUDA_VISIBLE_DEVICES=i` 独立进程）；**仅劣势止损**（80 局 `<40%` 淘汰，**绝不因早期高胜率提前宣判胜出**防 peeking）：
       1. **`c`**：固定 `(m=16, w=0 或近 √S_1s 的 2 的幂)`，按 2 倍刻度扫 `c ∈ {0.5, 1.0, 2.0}`（极高方差补 `0.25`，宽平台取偏稳值）→ `c*`。
       2. **`m`**：扫 `m ∈ {8, 16}`（极小分支补 `4`，极大分支补 `32`）→ `m_1s*`。
       3. **`w`**（仅随机/隐藏信息游戏）：围绕 `√S_1s` 扫相邻 3 档 `{w0/2, w0, 2*w0}` → `w_1s*`。
     - **Step 3 — `3.0s` 生产映射与等墙钟 `PUCT=1.4` 硬性守门终审（换全新互斥 `--seed`，严禁无守门直切 `gumbel`）**：
       - **参数映射**：`c = c*`、`m_3s = max(16, m_1s*)`、`w_3s ≈ w_1s* × √3`（取最近 2 的幂，不完美信息游戏顺带复核相邻一档）。
       - **为什么必须由等墙钟 `PUCT (c_puct=1.4, w=w_3s*, lb_puct*)` 硬性守门（一票否决权）**：Step 2 单变量扫出的 `+60 ~ +100 Elo` 仅证明 `(c*, m*, w*)` 是 **Gumbel 家族内部局部最优**，**绝不代表它强于同预算 `PUCT`**！在**先验偏尖的模型**（如低 `c_scale` / 零 Dirichlet 噪声训出的网络，或未经深搜微调的低 `alpha` 模型）与**长链条确定性战术算路游戏**中，Gumbel 内节点（`depth >= 1`）有界 $\sigma(\hat{Q})$ 修正（`±c_scale` logit）无法撬开被低先验压死的对手战术反制，而 `PUCT (c_puct=1.4)` 凭借无界 $\sqrt{N}/(1+N_a)$ 内节点破锁 + 更高 `lb_puct*` 吞吐反而可大幅反杀最优 Gumbel（`azul_tok` 实证：Gumbel 内部扫 `c=0.5`、`w: 0→64→128` 虽大涨 `+102 Elo`，但 `3.0s` 等墙钟终审 `96k` 最优 Gumbel 对 `119k` `PUCT (c=1.4, w=128, lb=128)` 仅得 **`28.1%` / `-163 Elo`**！）。
       - **双分支准入判决**（用**全新互斥种子段**打 150–200 局等 `3.0s` 墙钟配对赛，多桌部署对 `simulations` 留 10–15% 余量）：
         1. **若 `gumbel_3s_tuned` 显著击败或战平满配 `puct_3s_14`**：将裸 `gumbel` 设为线上默认 profile；
         2. **若 `gumbel_3s_tuned` 输给满配 `puct_3s_14`**：**严禁盲目切 Gumbel 上线！** 必须由 **`PUCT (c_puct=1.4)` 守门胜出作为默认线上 profile**，同时把 Step 1–2 挖出的**跨算法通用收益**（如有限 `world_cap = w_3s*` 跨回合树复用、`lb_puct*`、`tail_solve_enabled`）完整移植给线上 `PUCT`，并将调好的最优 Gumbel 存入 `gumbel_tuned_ref` 备查。
       - **落盘与桥接核查**：将最终胜出的默认 profile 与备选 profile（含 GPU/CPU `leaf_batch_size`、`sims_per_sec`、`simulations_3s`、`world_cap`、`search` 与残局求解器策略）写入该游戏独立的 **`games/<game>/config/online_search.json`**（同时更新 `mcts.json` 基线，**保持内置网页端 `web.json` 为 `simulations: 100` 纯单叶 `PUCT` `search: {}` 不动**），并同步线上服务（`bga-dinoboard` / `DinoBoard-service`），**同步核查线上 bridge 的 `MAX_LEAF_BATCH` 上限、`leaf_batch_size` / `world_cap` / `tail_solve_enabled` / `gumbel_batch_slices` / `search={...}` 嵌套透传与 Gumbel `time_limit_ms=0` 约束，并通过 `/health` + 真引擎 `/infer` 冒烟确认参数生效而非报错或静默回退**。
   - **MCTS 训练禁令（严禁 Gumbel 训练）**：凡用户要求跑 MCTS 训练、AlphaZero 热启动或搜索微调，**默认且唯一合法的自弈搜索就是 `PUCT`（严禁配置 `selfplay_search.algorithm = "gumbel" / "turn_gumbel"`）**。
   - *每游戏权重与线上最优搜索参数单一信源（Git 解耦至 GitHub Releases）*：所有 `.onnx` 二进制权重均已通过 `.gitignore` 从 Git 追踪解耦，严禁强行 `git add -f *.onnx` 入库！新模型或基准模型落盘至 `games/<game>/model/<variant>_2p.onnx` 后，统一执行 **`python scripts/sync_models.py --publish games/<game>/model/<variant>_2p.onnx [--role online|benchmark]`** 自动上传至 GitHub Release `models-v1`、原地生成并保证 `mtime(fp16) >= mtime(fp32)` 的 `fp16/<variant>_2p.onnx`、更新 `models/manifest.json`，仅将更新后的 `models/manifest.json` 提交入 Git；新克隆或云服务器按需拉取模型执行 `python scripts/sync_models.py [--game <game>]`（国内机可配 `GITHUB_MIRROR=https://ghfast.top`）。**每个游戏必须在 `games/<game>/config/online_search.json` 中独立记录线上 `3.0s` 最优搜索参数**，而内置网页端 `games/<game>/config/web.json` 固定保持 `100` 次模拟纯 `PUCT`（由 `tests/framework/test_online_search_config.py` 门禁守护）。

## 默认训练配置（档位表，新游戏/V2 开训前先按此选档）

**总流程**：（可选）轻量引导/PUCT 热启动 → `CPO-KLENT` 主训练 → 原生 `--resume` 切 `alphazero` 做 `PUCT-800` 搜索微调。**`CPO-KLENT : PUCT 微调` 算力预算（同机器墙钟时间）比例固定 `5 : 1`**。

**训练算力预算 4 档**（单位：**`4090 * 天`**，即单卡 RTX 4090 等效天数；默认按 `4 * 4090` 标定，总预算 = KLENT + 微调，`N` 张 4090 机器的实际墙钟天数 = `预算 / N`；`steps` 按当前机器实测吞吐由换算后的墙钟 deadline 反推，不要拍脑袋写死）：

| 档 | 总预算（`4090 * 天`） | CPO-KLENT（`4090 * 天`） | PUCT-800 微调（`4090 * 天`） | 参考：`4 * 4090` 墙钟 |
|---|---|---|---|---|
| T1 | 12 `4090 * 天` | 10 `4090 * 天` | 2 `4090 * 天` | 3 天（2.5 + 0.5 天） |
| T2 | 24 `4090 * 天` | 20 `4090 * 天` | 4 `4090 * 天` | 6 天（5 + 1 天） |
| T3 | 36 `4090 * 天` | 30 `4090 * 天` | 6 `4090 * 天` | 9 天（7.5 + 1.5 天） |
| T4 | 48 `4090 * 天` | 40 `4090 * 天` | 8 `4090 * 天` | 12 天（10 + 2 天） |

**网络规格 4 档**（`token_transformer` + Muon；参数量 ≈ `L × (4d² + 2·d·ffn)` + 嵌入/头）：

| 档 | 参数量 | `d_model / num_layers / num_heads / ffn_dim` | KLENT 峰值 `learning_rate` | `klent.beta` | `ema.decay` | `weight_decay` | 参考实例 |
|---|---|---|---|---|---|---|---|
| S | ~4M | 256 / 6 / 8 / 640 | `2.5e-4` | `0.8 ~ 1.2` | `0.99` | `1.0e-4` | `burgundy` (2.7M) |
| M | ~8M | 288 / 8 / 6 / 672 | `1.5e-4 ~ 1.6e-4` | `0.65 ~ 0.85` | `0.995` | `1.2e-4` | `harmonies_mix` |
| L | ~12M | 384 / 9 / 6 / 960 | `1.0e-4 ~ 1.2e-4`（不超 `1.4e-4`） | `0.60 ~ 0.80` | `0.995` | `1.2e-4` | `splendor_tok_v2` |
| XL | ~16M | 384 / 8~12 / 6 / 960 | `1.0e-4 ~ 1.2e-4`（默认 `1.1e-4`） | `0.60 ~ 0.80` | `0.997` | `1.5e-4` | `arknova_mw` |

- **网络档与算力预算档不必严格一一对应**：按游戏复杂度/动作空间/对局长度选网络，按算力选预算档（如 8M 跑 24 `4090 * 天`、12M/16M 跑 48 `4090 * 天` 都合理）；但**小预算档配大网络**要警惕欠训练，**大预算档配小网络**要警惕后期平台期。
- **大网络 + Muon 经验基线与防主干梯度淹没**：参数越大，峰值 `lr` 越低、`ema.decay` 越大，且 **`8M/12M/16M` 严禁高 `beta (>=1.5)` + 偏高 `lr` + 偏小 `score_head.scale` 组合**（实测 `splendor_tok_v2` 12.3M 与带对称增强的 `harmonies_mix` 8M 在 `beta=1.5` 下，`policy_loss` 主干梯度均被 `q_loss/v_loss` 淹没 `100×+` 锁死平台；须把 `beta` 控在 `0.6~0.85`、`minibatch_size=4096, epochs=1`、`score_head.scale` 宁大勿小对齐真实终局分差；多子步游戏按动作数分桶单盯高分支主行动阶段 `H(mid)` 与 `Top-1`）。**注意 EMA 半衰期单位是 `optimizer.step()`（每个 minibatch 更新一次）**：`ln2 / (1 − decay)` 次梯度更新（每轮 ~21 个 minibatch 时：`0.99≈69` 次更新/约 `3.3` 轮自弈、`0.995≈138` 次/约 `6.6` 轮、`0.997≈231` 次/约 `11` 轮；因 `ema_net` 直接导出用于下一轮 On-Policy 自弈采样，严禁配 `0.9995+` 造成自弈策略严重滞后离线）。
- **lr 曲线**：KLENT 段余弦退火至 `lr_min ≈ 1e-5`（**不要退得过低**）；微调段 `learning_rate` **等于 KLENT 结束时的实际 lr**（不得跳升/回升），再退火到 `lr_min ≈ 2.5e-6 ~ 3e-6`，`lr_schedule.start_step = KLENT 末步 + 1`。
- **KLENT 段默认**：`alpha 0.04 → 0.02` 余弦退火（`kl_to_leader` 初值取约 `2×alpha_start`，如 `0.08`，由 `ess_target` 自适应调节），`epochs=1, minibatch_size=4096`，`score_head` + `ema`，`opponent_pool`，周期评测用 `PUCT (c_puct=1.4)` 大搜索量（`S_bench 2000–4000`，`w≈64`）约每 2 `4090 * 天`（`4 * 4090` 下每 12h）200 局。
- **引导默认**：轻量启发式 `hold_steps ≈ 50, steps ≈ 100`（置于 Stage 0 `alphazero` PUCT 热启动）；有可用旧版网络时优先用旧网络做 `PUCT`（严禁 Gumbel）热启动，引导时长可适当拉长。
- **微调段默认**：`PUCT-800`（严禁 Gumbel），`target_replay_ratio ≈ 0.85`（`< 1.0`）、`replay_buffer ≥ 100` 步样本、随机/隐藏信息游戏必须设 `world_cap`、`dirichlet_alpha=0` + `dirichlet_total_alpha≈10`、`ema` 沿用该档值。
- **信念网络（若需要）**：信念网编码（视角掩码后的公开实体 + 对手近若干回合行动历史等）通常与主网络输入不同，**默认不共享主干、采用独立 `AdamW` 训练**，共用主网学习率调度与 `weight_decay`（当前框架信念网无独立 EMA）；**层数严禁超过 PV 主网**（大桌游推荐 `4~6` 层，如 `d256×4` 或 `d384×5`，绝不配 `10+` 层），Stage 1 无搜索期设 **`belief_target_replay_ratio = 0.20 ~ 0.30`**（详见第 3 节红线）。

## 三段式管线用法：PUCT 热启动（KLENT Q 引导）→ CPO-KLENT → PUCT-800 微调

**Stage 0 — PUCT 热启动 + `klent_q_warmstart`（KLENT Q 网络引导）**：
```json
"training": {
  "algorithm": "alphazero",
  "ema": null,
  "klent_q_warmstart": {"loss_weight": 1.0, "zero_init_q": true},
  "mcts_selfplay_overrides": {"simulations": 256}
}
```
- 仅 `algorithm: "alphazero"` 合法（`klent`/`ppo` 下配置会直接报错——KLENT 自身原生训练 Q 头）；`true` 等价 `{"loss_weight": 1.0, "zero_init_q": true}`。
- 作用：热启动期间额外训练 `klent_q_head`，目标为 **MCTS 根节点 completed-Q**（已访问子节点取搜索 Q，未访问子节点统一填 FPU 值，范围 `[-1, 1]`）；启发式/旧网络教师步（`pv_*`、`rule_*` selector）同样产出 completed-Q 目标；若开 EMA 则 `ema_klent_q_head` 同步平滑；回放池持久化 completed-Q（带 schema 校验，旧回放池不兼容会报错）；支持对称增强同步变换 Q。
- 意义：不开时，切入 KLENT 的 Q 头是零初始化的，Stage 0→1 交接处会出现明显掉点（璀璨宝石 V2 `Step 1,000` 对 `s600` 一度 `0/60`）；开启后 Q 头已有合理初值，交接平滑。
- 引导教师：优先旧版网络（冻结 V1，走 `PUCT`，**严禁 Gumbel**），其次轻量启发式；`heuristic_guidance` 按常规 `initial_ratio / hold_steps / steps` 衰减。
- **Stage 0 严禁开启 EMA（方舟 16M 实战红线）**：
  - Stage 0（PUCT 启发式引导/预热，通常仅跑 `100~200` 步、总梯度更新仅数百至上千次）**必须关闭 EMA**（不配 `ema` 字段或设为 `null`）。
  - **原因**：`pipeline.py` 导出自弈与评测模型优先使用 EMA 权重，若误配 `ema.decay = 0.995~0.997`（例如 $0.997^{500} = 22.3\%$），会导致整个引导阶段的自弈与评测模型长期掺杂高比例随机初始化噪声而失效。
  - **启用时机**：EMA **仅在进入长周期的 Stage 1 `CPO-KLENT` 主训练时开启**。

**Stage 1 — CPO-KLENT 主训练**：`algorithm: "klent"`，用 **`--init-from <stage0_dir>/checkpoint.pt`** 新开运行目录（加载主干 + 已预训练的 `klent_q_head` / `ema_klent_q_head` 及同目录 `belief_checkpoint.pt` / `belief_buffer.npz`，重置优化器并**在此阶段按档位开启 `ema`**；**注意 `klent.py` 要求纯 on-policy 采样，`heuristic_guidance.initial_ratio` 必须设为 `0.0`**）。

**Stage 2 — PUCT-800 搜索微调**：对 Stage 1 **同一运行目录原生 `--resume`**，配置改为 `"algorithm": "alphazero"`：
- **累计步数公式（必核防 0 步空跑）**：`--resume` 使用全局累计步数！设 Stage 1 实际结束 checkpoint 步数为 $S$、计划微调新增轮数为 $K$，必须设置 **`steps = S + K`、`lr_schedule.start_step = S + 1`、`lr_schedule.end_step = S + K`**（监工脚本应在 Stage 1 结束时自动读取 `checkpoint.pt['step']` 与末步实际 `lr` 动态写入 Stage 2 运行配置，同时静态模板 JSON 的占位 `steps` 也须 `> Stage 1 steps`）；
- 框架自动卸载 `klent_q_head` / `cpo_heads`，保留主干与 Muon 动量；`mcts_selfplay_overrides.simulations: 800`（纯 PUCT，随机/隐藏信息游戏设 `world_cap`，`dirichlet_alpha: 0` + `dirichlet_total_alpha ≈ 10`）；
- `learning_rate` = KLENT 末步实际 lr（**零跳变**），余弦退火至 `lr_min ≈ 2.5e-6 ~ 3e-6`；默认 `target_replay_ratio: 0.85`（短程低过拟合实验另标参数）；吞吐需在 KLENT 与 PUCT 两阶段分别调优。
- **监工脚本热重载坑**：若用 `run_*_pipeline.sh` 的 `run_with_deadline` / `timeout` 串联各阶段，中途改配置重载 Stage 1 时**必须先杀 bash 监工及其 `sleep`/`timeout` 子进程**，再对 `training.cli` 发 `SIGTERM`；否则优雅退出码会被当成阶段完赛，直接写 `stage1_done.flag` 提前跳入微调。

## `type_pool` 大桌游编码器「事实 / 规划标志 / 去重收益」三层规范（防 Value Hacking 且不蒙蔽策略）

1. **保留 `"value_pool": "type_pool"` 为大盘面默认方案**：场上几十个已上场部件的真实得分天然可加，保留 `type_pool` 维持大盘面聚合精度。真正引发收官囤废牌 Value Hacking 的根源，是在多张抢同一槽位/同一笔钱/最后 1 回合的未兑现候选牌上把「人工预估得分」重复复制粘贴了 $N$ 份，在无搜索 KLENT 未覆盖的囤牌 OOD 分支上被宽搜索钻了空子。
2. **新游戏 / 从零训练编码器必须严格区分以下三层特征（严禁一刀切抹掉单卡可行事实）**：
   - **第一层 — 逐牌独立事实特征（100% 忠实保留，绝不用贪心预算覆写）**：每张候选牌单独作为下一动作时的真实条件与可行性（如单卡真实费用、`affordable` 当前买不买得起、`req_ok` 前置条件是否满足、`has_place` 当前是否有合法空位、`can_build_place` 能否建对应建筑、以及该牌客观匹配哪些场上目标/终局牌的 `synergy` 事实与 `RelationBias` 边）。两张牌争同一空位或待建建筑时，**两张牌的独立事实特征都必须如实点亮**，切忌用粗糙贪心排序把落选牌伪造成“买不起 / 不能建 / 零联动”而蒙住 Policy 头发现连招与建房规划的眼睛。
   - **第二层 — 共享预算规划选中标志（显式单列通道，如 `in_budget_plan`）**：每步编码开始时，按真实共享预算池（当前货币/资源、空位/特殊容器剩余容量、活跃工人/行动点、唯一可消耗前置品）**叠加终局剩余行动硬截断**（终局触发后按实际剩余回合数与行动类别互斥封顶），以包含联动加成的综合单卡评分做一次轻量贪心分配，在候选 token 上将分配结果写入**独立的 `in_budget_plan` 通道（选中填 `1`，互斥落选填 `0`）**，供 Value MLP 明确区分“预算内可兑现”与“抢同一槽位的备胎选择权”。
   - **第三层 — 可累加的预估收益与全局估值汇总（严格按共享预算去重）**：所有容易在求和池化或全局玩家 token 上被当成准真分线性相加的**预估得分通道**（如单卡 `planned_yield` / 未上场手牌预估终局收益、玩家级 `hand_endgame_cp` / 储备计划总预估分），**仅对 `in_budget_plan = 1` 的牌计入一次，互斥冗余牌的预估收益通道归零**，确保“同一份槽位/资金/最后 1 回合的预估分绝不被重复计费”。
   - *附注（旧模型不改 `token_dim` 的手术热微调例外）*：仅当对已训成网络在不改动通道定义的前提下做短期救急微调（如勃艮第 `V2Surgical`）时，因旧 Value 头已将旧可拍标志本身绑定为正向分值且无法新增 `in_budget_plan` 通道，才允许对超额冗余格连同旧动态可拍通道一并压零；从零开训的新模型一律按上述三层分离实现。
3. **开训前必做双项校验**：
   - **逐牌事实与顺序无关性单测**：两张都能进唯一空位（当前只够打一张）的候选牌，逐牌独立事实通道均应为 `1`，交换手牌顺序后按卡牌对应比较事实特征与总计划收益严格一致；
   - **互斥囤牌预算封顶消融**：构造终盘临界局面（仅 `1` 个空位 / 仅够 `1` 张牌的钱 / 终局仅剩 `1` 回合），断言手握 `1` vs `2` vs `4` 张抢同一预算的候选牌时，`in_budget_plan` 选中总数与第三层预估收益总和严格封顶不随冗余囤牌翻倍；长局游戏配齐 `midgame_start.max_plies` 覆盖后盘并在 KLENT 后按 `5:1` 接 `PUCT-800` 微调。

## 社区高阶流派提炼与终局流派胜利占比监控（防策略坍缩与生态失衡）

整体测试胜率或场均得分（`mean_vp`）稳步上升，**并不代表策略生态健康**——AI 极易在某条主力算分线上越练越精，却将另一条高阶流派彻底丢弃而形成严重战术盲区（如 `7 Wonders Duel` 对基准涨至 `87.8%` 时科技胜率却坍缩至 `< 2%`）。因此开训前必须把“社区高阶攻略流派总结 → 终局流派胜率埋点 → 训练期失衡巡检”做成标准闭环：

1. **开训前必做：从社区高阶攻略总结 3～6 个核心流派（Archetypes）并零开销埋点**：
   - 在 Step 2 研读 BGG 攻略、锦标赛战报与高玩复盘时，除提取编码特征外，必须**显式列出该游戏公认的核心致胜流派及其预期生态占比区间**。
   - 统一在 `<game>_register.cpp` 的 **`b.episode_stats_extractor(final_state, initial_state, samples)`** 中埋点（每局仅在终局调用 1 次，**MCTS 树搜索零开销**，`KlentTrainer` 与 `AlphaZeroTrainer` 每步自动求均值打入 `train.log`；对 `midgame_start` 残局若需区分全盘统计，可按 `initial_state` 过滤或单独打标）。
2. **显式胜利路径 vs 隐式流派统一分类规范（互斥完备，完赛有胜负局之和 `= 1.0`）**：
   - **显式流派游戏（规则原生区分多种获胜条件）**：直接按终局 `TerminalReason` 输出各路径胜局占比 `win_<type>`，例如 `7 Wonders Duel` 的 `win_scientific`（科技杀）、`win_military`（军事杀）、`win_political`（政治杀）、`win_civilian`（算分胜）。
   - **隐式流派游戏（规则仅有单一 VP 结算，流派灭绝最易被总分曲线掩盖）**：读取**胜者（`winner`）**的终局盘面组件构成、分项得分主导项（`score_breakdown` 占比大头）或行动轨迹（`samples`），编写轻量确定性互斥分类器（按优先级或最大贡献分项归入唯一主标签 `win_arch_<name> ∈ {0.0, 1.0}`，平局单列 `win_draw` 或半胜分摊）：
     - *璀璨宝石（Splendor）*：`win_arch_rush`（低购牌数直扣 T3 大牌快冲 15 分）、`win_arch_engine`（多张 T1/T2 折扣基建滚雪球 + 贵族）、`win_arch_midrange`（中速均衡）。
     - *森森不息（Forest Shuffle）*：按胜者最高生态得分簇归类，如 `win_arch_deer_wolf`（鹿狼体系）、`win_arch_butterfly`（蝴蝶植物流）、`win_arch_canopy`（树栖鸟类流）、`win_arch_cave`（洞穴塞牌流）、`win_arch_mixed`（混搭均衡）。
     - *方舟动物园（Ark Nova）*：按胜者升级卡牌组合与保护分/魅力分主轴归类，如 `win_arch_conservation`（协会保护快冲）、`win_arch_sponsor`（赞助商控休息引擎）、`win_arch_big_animal`（大动物魅力爆发）、`win_arch_icon_swarm`（小动物/鸟爬图标铺场）。
     - *勃艮第城堡（Burgundy）*：按胜者得分主轴归类，如 `win_arch_pasture`（牧场同种动物连刷）、`win_arch_knowledge`（知识黄片终局倍率）、`win_arch_city_rush`（填满区域抢早期阶段奖分）。
   - **配套埋点流派前置组件量**：同步输出关键前置资源的场均获取数（如 7WD 绿卡/发展标记数、璀璨 T3 预留兑现数、森森洞穴牌数），失衡时一眼区分“根本不拿组件（先验坍缩）”还是“拿了组件赢不下终局（转化断链）”。
3. **训练期流派失衡告警阈值与纠偏处方**：
   - **流派灭绝坍缩（任一社区主流流派长期 `< 2% ~ 3%`）**：重点排查三类根因 —— ① **无搜索长链条断链**：多步凑牌 Combo / 即死斩杀流在无搜索 `CPO-KLENT` 期因探索扰动凑不齐组件，期望回报低于稳健算分而被压灭；② **镜像自弈稀缺资源互锁**：公共牌池组件有限时，双边同先验对抢 `4:4` 两败俱伤；③ **规则/编码特征缺陷**：漏算间接获取渠道的手写剪枝特征反向毒化先验。**纠偏处方**：先核查规则与编码无误伤（宁让 Transformer 自悟，勿写易漏算的硬剪枝特征）→ 在 `opponent_pool` 保留弱防异质快照（`self_ratio ≈ 0.78~0.80`）持续提供流派斩杀正反馈 → 配齐 `midgame_start` 或转入 `PUCT` 深搜微调看穿多步连招（已坍缩模型可用冻结主干零空间先验解锁 + 状态条件对称破缺恢复生态位）。
     - **标准抢救流程（必读）**：一旦 `episode_stats_extractor` 监控到主流流派长期坍缩 `< 2% ~ 3%`，立即调用 **`dinoboard-specialist-injection`**（仓内 **`specialist-injection`**）技能：用 `scripts/build_nullspace_specialist.py` 构造零空间专家并配置 `opponent_pool_pinned_models` + `opponent_pool_seat_ingest`（P+V 双视角在线注入）。
   - **单一流派垄断（单一套路长期 `> 75% ~ 85%` 挤压其余高阶流派）**：排查是否存在规则分值错算、`alpha` 退火过快过早锁死短视快攻局部最优、自弈模拟数过浅看不穿长线引擎反超，或启发式教师偏置未退净。

## 详细参考与理论附录

完整工程细则、KataGo 清单、对称增强数学、常见避坑以及 **附录：为什么大预算下裸 `gumbel` 优于 `turn_gumbel` 与 `puct`**，详见 [reference.md](reference.md)。
