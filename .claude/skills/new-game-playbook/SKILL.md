---
name: new-game-playbook
description: DinoBoard 新游戏开发与 V2 迭代端到端手册 — 官方规则书与开源实现差分测试、基于社区高阶策略的 Token Transformer / 稀疏注意力 / RelationBias 编码设计、自回归 Transformer 信念网络、轻量启发式或 V1 教师引导、主推 CPO-KLENT（+ Muon / 开局与中盘探索 / 异步多卡）及备选 AlphaZero MCTS 训练配置、CUDA FP16 吞吐调优，以及基于 V1 的大预算裸 Gumbel（c / m / w）搜索调优（对照 AlphaGo puct=1.4）。凡涉及添加新游戏、设计编码器/信念网络、CPO-KLENT/AlphaZero/KataGo 配置、样本增强/对称增强、启发式引导、防过拟合调参、吞吐调优、搜索调参或训练 V2 模型时使用。
---

# DinoBoard 新游戏与 V2 迭代工程手册

为每款 DinoBoard 新游戏或 V2 架构升级遵循以下 7 步流程。同步参照主仓 `/home/administrator/DinoBoard/.claude/skills/` 下的子技能（`onboarding`、`game-rules`、`game-ai`、`game-test`、`training`、`value-overfit`、`eval-model`）。

## 必做 7 步检查清单

```text
- [ ] Step 1：官方规则书 PDF + 开源引擎差分测试（≥ 1,000 局，0 差异）
- [ ] Step 2：社区高阶策略调研 + 主仓同类游戏对标 → Token Transformer 编码器（稠密 vs 稀疏注意力、RelationBias、棋盘无关泛化、状态规范化）
- [ ] Step 3：社区高阶策略调研 + 主仓同类游戏对标 → 信念追踪器与自回归 Transformer 信念网络（仅当隐藏信息与玩家决策强相关时）
- [ ] Step 4：轻量教师引导（冻结 V1 / 开源强 AI / 策略规则启发式）— 极小预算，尽早切回纯自弈
- [ ] Step 5：训练与防过拟合（分两节）— **5.1 无搜索训练路线（主推 `CPO-KLENT`）**：On-Policy 纯终局 z + `alpha/beta` 熵与信任域 + `cpo` 多 Follower + `opening_exploration`/`midgame_start` + `opponent_pool` + `score_head`/`ema`；**5.2 搜索训练路线（备选 `AlphaZero`）**：MCTS + 回放池 `reuse < 1.0` + 对称增强 + 全套 KataGo 防过拟合
- [ ] Step 6：硬件吞吐调优（FP16 CUDA Graphs 2 的幂 `batch_size`，标定 `workers` / `leaf_batch_size` / 线程数）
- [ ] Step 7：评测与大预算上线搜索调优（`scripts/search_arena.py`）— **训练期定期评测**一律用零调参 **`PUCT (c_puct=1.4)`**（每 12h 测 200 局，占总训练时间 ~1%）；**发版冲上限**按 RTX 4070 Ti SUPER FP16 `3.0s/步` 深树 A-B-B-A 标定 → **`1.0s` 预算档**裸 `gumbel` 单变量扫 `c → m → w` → **`3.0s` 等墙钟 `puct=1.4` 硬性守门终审**（换互斥种子；**唯有击败/战平满配同 `w_3s*` 的 `puct=1.4` 才可上 `gumbel`，否则由升级版 `puct=1.4` 守门上线！**）
```

## 每步核心准则

1. **规则与差分校验**：下载官方规则书 PDF（如对接 BGA 则核对 BGA 勘误与平局细则）。寻找开源实现跑 `>= 1,000` 局同随机种子差分测试，严格比对状态转移、合法动作集、计分与平局判定。
2. **Token Transformer 编码器**：先读 BGG/论坛高阶攻略并参考主仓现代 `token_transformer` 游戏（`harmonies`、`carcassonne`、`brass`、`burgundy`、`arknova`、`6nimmit`、`forestshuffle`）。当 token 数 `<= ~120` 时优先**全稠密注意力**；仅当 token 极多或强图局部结构时才开 `graph_sparse_mask = true`。务必单测验证 `RelationBias`（`links @ key^T`）存在非零边；**显式编码双方「未兑现的潜在分数」**（如自然和弦里盘面已达标但尚未放置的动物分、终局结算卡/黄板/未封口区域/农田与剩余资源折算分），避免模型只盯面上即时分产生短视误判；在状态层规范化顺序无关状态（如骰子排序）；将 `token_dim` 对齐到 8 的倍数以吃满 FP16 Tensor Core。
3. **信念网络（统一自回归 Transformer）**：仅当对手暗牌/隐藏目标与公开行动强相关时训练信念网，**统一采用自回归 Transformer 信念网络**（将视角掩码后的公开实体、未知牌池统计与公开行动/选秀/弃牌事件编码为结构化 Token，按 `sequence_nll` 在均匀合法发牌对数先验上逐元素自回归联合采样整套隐藏状态；禁止沿用旧式 `mlp` 分类/边际+IPF、`per_entity` 或定长倒序填充扁平向量编码）；纯公开随机抽袋/盲摸无需神经信念网。
4. **仅做轻量引导**：教师优先级为冻结 V1 > 强开源 AI > 紧凑策略 C++ 启发式。比例克制、尽早退出（如 `initial_ratio ~0.5–0.7`，短 `hold_steps`，总步数 `< 3%` 内衰减至 0），避免继承教师盲区。走 `klent`/`ppo` 时优先短跑 AlphaZero 引导热启动后，再以 `--init-from <warmstart>/checkpoint.pt` 接纯自弈（`initial_ratio: 0.0`）。
5. **训练与防过拟合**（全路线强制纯终局回报 `z` — **绝不**使用 TD(λ)/GAE 自举；`token_transformer` 优先 `"optimizer": {"type": "muon"}`）：
   - **5.1 无搜索训练路线（主推：`CPO-KLENT`，见 `docs/TRAINING_ALGORITHMS.md`）**：
     - **核心防过拟合视角**：无搜索 On-Policy 每步现产 2048 局、`epochs=1–2` 用完即弃，天然免疫回放池重复刷样本导致的 Value 记忆化；真正的风险是**策略早熟坍缩、开局锁死与循环遗忘**，对应 5 层防线：
       1. **`alpha` 熵正则 + `beta` 信任域**（如 `alpha=0.03`，长训大模型用 `beta=1.5, epochs=1` 控单步 KL 温和稳定）；
       2. **CPO 多 Follower 耦合探索**（`num_followers=3, kl_to_leader=0.5, diversity_coef=0.05, is_clip=2.0`），推理仅导出 Leader（零开销）；
       3. **`opening_exploration` + `midgame_start`**（前缀步自动过滤不进梯度，专治无搜索模式坍缩）；
       4. **`opponent_pool`**（`self_ratio=0.8, size=20~24, target_score=0.55, opponent_pool_max_distinct=4`）防循环遗忘；注意 C++ `SharedEvaluatorCache` 为每个对手快照独立维护 ORT `BFCArena`，`T >= 100` + 2D `RelationBias` + 大 `evaluator.batch_size`（`1024~2048`）模型单会话常驻 `~1.5–2.0 GiB`，严禁照搬 `DINO_EVAL_CACHE_MAX=128`（累积 10+ 快照即撑爆 24GB 显存），须设 **`DINO_EVAL_CACHE_MAX = opponent_pool_max_distinct + 2`**（如 `6` 或默认 `8`）；
       5. **`score_head`（`0.5`）+ `ema`（`0.99`）** 补足表征密度并平滑自弈权重。
     - **对称样本增强（已原生支持）**：棋盘类游戏开启 `symmetry_augmentation: true` 后，`KlentTrainer` 会对 `(state, legal_mask, action_id)` 同步施加随机群变换（支持静态表 `SymmetryAugmenter` 与样本相关 `SampleSymmetryAugmenter`，终局 `z` 不变）；`playout_cap` / `selfplay_search` / `replay_buffer` / `tail_solve_enabled` 等则属于搜索路线专有项，不用于无搜索训练。
   - **5.2 搜索训练路线（备选：`AlphaZero`，强制纯 `PUCT` 训练，严禁 `Gumbel` 训练！）**：
     - **MCTS 训练搜索铁律（严禁 `selfplay_search: gumbel`）**：凡走 MCTS 带搜索训练（含冷启动热身、完整 AlphaZero 训练及 CPO-KLENT 后的搜索微调），**一律强制使用默认 `PUCT`（严禁配置 `selfplay_search.algorithm: "gumbel"` 或 `"turn_gumbel"`！）**。Gumbel 蒸馏目标 $\log \pi_t + \sigma(\hat{Q})$ 无有限熵不动点、硬禁了 `root_policy_temperature` 与 `dirichlet_shaped`，且中高 sim 下压小 `c_scale` 会同步锁死内节点，长训必引发慢性先验过尖与战术盲区（如 `azul_tok` 历史事故）；Gumbel **仅限**训练完成后的线上推理候选（且须过 `PUCT=1.4` 守门）。
     - **核心防过拟合视角**：靠回放池多步采样，首要防**小窗口重复刷旧样本导致 Value 记忆化**——直接在 `training` 中配置 **`"target_replay_ratio": 0.8`（严格 `< 1.0`；短程搜索微调可设 `1.2~1.6`）** 由框架按当步真实入池样本自动缩放批次数（避免 `playout_cap` 快搜过滤导致手动 `train_batches_per_step` 膨胀 4 倍，同时信念网自动按全步独立锁准回放比）、`replay_buffer >= 100` 步（`float16` compact）、`symmetry_augmentation: true`（棋盘无关编码器白拿 8–12× D4/D6 样本），配齐 KataGo-PUCT 套件（`c_puct: 1.4`、`fpu_reduction: 0.2`、`dirichlet_shaped: true`、`root_policy_temperature: 1.25 -> 1.1`、`playout_cap`、`score_head`、`score_breakdown_head`、`ema`、指数 `temperature_schedule`、`opening_exploration`、`midgame_start`、`opponent_pool`）。
     - *衔接提示*：短跑 AlphaZero 引导热启动后，可直接 `--init-from <warmstart>/checkpoint.pt` 切入主推的 `CPO-KLENT`（`initial_ratio: 0.0`，开 `alpha_schedule` 余弦退火至 `0.015`）；`CPO-KLENT` 退火结束后亦可直接对原运行目录原生 `--resume` 切回 `"algorithm": "alphazero"`（`MuonAdamW` 自动卸载 `klent_q_head`/`cpo_heads` 并保留主干动量，配 `mcts_selfplay_overrides.simulations: 800`、`target_replay_ratio: 1.2~1.5` 与 `lr_schedule.start_step`）做 ~1 天 `PUCT-800` 搜索微调；`ppo` 仅作次要对照（降 `lr: 1e-4` 且不支持 `ema`）。
6. **硬件吞吐调优（只动数学等价旋钮，严禁调算法超参刷假 `wall_smp/s`）**：
   - **合法的真工程吞吐旋钮（数学严格等价，必调）**：对照 `training/performance.md`，依据瓶颈切分训练/自弈卡拓扑（KLENT 训练重用 `3+1`、MCTS 自弈重用 `4卡串行` 或 `1+3`）、开启 `async_selfplay: true`、`on_policy_amp: "bf16"`、仅改显存切分不改梯度步长的 `on_policy_microbatch_size`、开启 `DINO_PREFER_FP16=1` 并把 `evaluator.batch_size` 严格取 **2 的整次幂**（配 `batch_timeout_us` / `num_inference_threads`）、调优 `runtime.workers` / `leaf_batch_size` / CPU `OMP_NUM_THREADS` 及 `DINO_EVAL_CACHE_MAX = opponent_pool_max_distinct + 2`，将 GPU 利用率压满至 `~95–100%`。
   - **Muon `minibatch_size` 双边红线与 `lr` 比例缩放（SNR 相变律）**：在 Muon（Newton-Schulz 正交归一化固定步长 $\Delta W \propto \text{lr}$）下，**`epochs` 必须保持 `1`**（最多 `2`），**既严禁把 `minibatch_size` 拉大到 `8192/16384`**（仅 `mb=6` 更新饥饿），**也严禁在中后期大模型中盲目缩至 `1024` 而不下调 `lr`**（小批采样噪声 $\sim 1/\sqrt{M}$ 被 NS 归一化放大为正熵漂移 `d_ent_ema > 0` 与策略崩塌）。实测黄金甜点为 **`epochs = 1, minibatch_size = 4096`**（`~86k` 样本下 `mb ~ 20–30`，单步最快且 `d_ent_ema < 0` 稳步下降）；若 `--resume` 将 `minibatch_size` 缩小 $k\times$，**必须按 `~1/sqrt(k)` 至 `1/k` 同步下调 `lr`** 将单步 `ACTUAL_KL` 锁在 `~1e-3..2e-3`。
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
   - *每游戏权重与线上最优搜索参数单一信源*：所有游戏权重统一发布至 `games/<game>/model/{<variant>_2p.onnx, fp16/<variant>_2p.onnx, ...}`（确保 `mtime(fp16) >= mtime(fp32)`、无 `.bak` 残留、CUDA FP16 冒烟通过）；**每个游戏必须在 `games/<game>/config/online_search.json` 中独立记录线上 `3.0s` 最优搜索参数**，而内置网页端 `games/<game>/config/web.json` 固定保持 `100` 次模拟纯 `PUCT`（由 `tests/framework/test_online_search_config.py` 门禁守护）。

## 详细参考与理论附录

完整工程细则、KataGo 清单、对称增强数学、常见避坑以及 **附录：为什么大预算下裸 `gumbel` 优于 `turn_gumbel` 与 `puct`**，详见 [reference.md](reference.md)。
