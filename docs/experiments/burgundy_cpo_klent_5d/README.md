# 勃艮第城堡（`burgundy`）5 天 4×RTX 4090 CPO-KLENT 从零训练实验清单

- **启动时间**：2026-12-16 22:05（UTC+8）
- **训练机器与目录**：`seeta:/root/autodl-tmp/runs/burgundy_cpo_klent_5d/`（引擎代码基线 commit `f9c10b8` + 锁定配置 commit `8a8c31c`）
- **同目录归档文件**：
  - `train_cpo_klent_5d.json`：冻结的 120.0h 生产训练配置（与 `games/burgundy/config/train_cpo_klent_5d.json` 完全一致）
  - `launch.sh`：`seeta` 4×RTX 4090 启动与断点自动恢复（`--resume`）脚本

---

## 1. 起点网络、热启动与评测基准（Starting Network & Benchmark）

1. **起点网络（完全从零随机初始化，`From Scratch`）**
   - **`init_from = null`（未加载任何旧神经网络权重，零蒸馏、零预训练迁移）**
   - **`zero_init_q = true`**：Q 头末层零初始化，避免训练初期随机 Q 偏置污染 KLENT 闭式不动点目标
   - **全局随机种子**：`runtime.seed = 20261216`

2. **网络结构（与线上 `burgundy_2p.onnx` 1:1 同构，支持无缝替换部署）**
   - **编码器**：`BurgundyTokenEncoder` V2（`token_dim = 80`，FP16 8 对齐，固定序列长度 `T = 105` tokens/sample，全连接稠密注意力，`num_token_types = 8, num_entity_ids = 32`，5 个指针动作头，`action_space = 135`，无信念网络）
   - **骨干参数（共 `2,709,706` 参数）**：
     - `type = "token_transformer"`, `d_model = 192`, `num_layers = 6`, `num_heads = 6`, `ffn_dim = 384`
     - `attention = "fused"`, `value_pool = "type_pool"`, `anchor_embedding = false`, `relative_position_radius = 6`（六边形轴坐标 2D 相对位置偏置）
   - **同构目的**：保持与线上生产模型完全一致的推理算图，在 RTX 4070 Ti SUPER（`DINO_PREFER_FP16=1`）上可直接复用 `3.0s ≈ 61,500 sims` 的高速 Gumbel 搜索深度。

3. **纯规则启发式热启动（`Steps 1..40`，耗时约 1 分钟）**
   - `heuristic_guidance`: `name = "rule_v1", initial_ratio = 1.0, hold_steps = 40, steps = 41, temperature = 0.15`
   - 仅在 `Steps 1..40` 使用纯 C++ `rule_v1` 规则启发式自博弈填充经验回放池（`replay_buffer_size = 262144, compact_replay.features_dtype = "float16", batch_size = 2048, train_batches_per_step = 16`，样本复用率 `0.34 < 1.0`），**无旧模型蒸馏、无 MCTS 回退**。
   - **第 `41` 步自动零人工干预切入**单波融合 `cpo_PlayWave`（4 套耦合头同波 ORT FP16 推理）的纯在策/近策 CPO-KLENT 训练。

4. **冻结周期 Benchmark 对手网络与无偏评测协议**
   - **冻结主参照模型**：当前最新线上生产网 `games/burgundy/model/burgundy_2p.onnx`（2026-12-12 V2 MCTS 训练产物，文件大小 `10,916,261` bytes，`sha256: 2c90146238db0b008f8bd471d0a5e937909fdc498aa92ad3929fc4df684f4d60`），外加 `eval_heuristic = "rule_v1"`。
   - **对称无偏评测（`mcts_eval_overrides`）**：每 `eval_every = 2050` 步（约 `11.9h`）执行 `eval_games = 200` 局换边评测，固定纯 `PUCT`（`simulations = 1000, c_puct = 1.4, fpu_reduction = 0.2, world_cap = 32, opponent_selection = "puct", search = {}`），消除 Gumbel `c_scale` 对不同策略温度网络的偏好偏差。

---

## 2. CPO-KLENT、KataGo、Muon 优化器与 120.0h 排期完整参数

### 2.1 CPO-KLENT 耦合多策略与无偏 Retrace
- **Leader KLENT 核心参数**（`Step 3512 -> 3513` 在线热更新后现行生产参数；`Steps 1..3512` 初始值为 `alpha=0.020, beta=1.25`）：
  - `alpha = 0.045`（适配中位合法分支 `|A|=5.0` 的 `3.0s ≈ 61,500 sims` 深 Gumbel 搜索：防止 Gumbel `depth >= 1` 内节点有界 $\sigma(\hat{Q})$ 锁死定理导致 `#2..#4` 战术分支被过尖先验永久屏蔽，并精准对齐线上 `burgundy_2p.onnx` 先验平滑度 `H_med = 1.42, Logit(max-med) = 1.58`）
  - `beta = 2.0`（按 $\alpha$ 等比放大信赖域阻尼，$\frac{\beta}{\alpha+\beta} = \frac{2.0}{2.045} = 0.978$）, `epochs = 1`（单轮分片 `single_epoch_sharded` 免除多卡目标张量 `all_reduce`）, `minibatch_size = 16384`
  - `q_loss_weight = 1.0, value_loss_weight = 0.5, zero_init_q = true`
- **CPO 3-Follower 耦合与 Rényi-2 ESS 对偶自适应**：
  - `num_followers = 3`, `follower_alpha_scales = [0.5, 1.35, 2.2]`（`follower_alpha_min_scale = 0.5, follower_alpha_max_scale = 2.2`）
  - `kl_to_leader = 0.090`（`2.0 * alpha`，`Steps 1..3512` 为 `0.040`；初始有效温度 `[0.833×, 1.117×, 1.400×] * alpha = [0.0375, 0.0503, 0.0630]`），自适应边界 `[0.012, 0.60]`
  - `ess_target = 0.88, kl_to_leader_lr = 0.02`, `diversity_coef = 0.025, init_noise_std = 0.02`
  - `leader_episode_ratio = 0.36, matchup_mode = "vs_leader", follower_self_ratio = 0.0`（确保按座位切分的 Retrace 轨迹中，跳过的对手步 100% 由 Leader 执行，消除离策对手分布偏差）
  - `off_policy_weight = 0.65, is_clip = 2.0`（严格收缩回传 `c_k = min(1.0, rho_k)`）, `follower_loss_weight = 1.0, follower_on_leader_weight = 0.25`

### 2.2 KataGo 探索、辅助头、对称增强与质量加权对手池
- **分数差辅助头（`score_head`）**：`loss_weight = 0.5, scale = 45.0`（预测 `(VP_self - VP_opp) / 45.0`，稳态初始 `s_loss ≈ 0.10–0.13`）
- **开局探索（`opening_exploration`）**：`episode_ratio = 0.25, min_plies = 4, max_plies = 20, temperature = 1.25, uniform_mix = 0.15`（覆盖城堡选位与阶段 A 前半程，前缀步不入训）
- **中盘分叉起点（`midgame_start`）**：`episode_ratio = 0.15, min_plies = 32, max_plies = 112, temperature = 0.70, fork_min_choices = 2, fork_max_choices = 5`（针对中位 `|A|=5` 加密 `#2..#4` 战术分叉率）
- **12× D6 六边形轴对称增强**：`symmetry_augmentation = true`（对全部 10 张版图施行 12 阶旋转+镜像轴坐标变换，在变换前记录 `behavior_logp` 以保持 Retrace 重要性比率严格不变）
- **EMA 与质量加权历史对手池**：
  - `ema`: `decay = 0.99`
  - `opponent_pool`: `enabled = true, self_ratio = 0.80, window = 0.60, size = 24, target_score = 0.55, opponent_pool_max_distinct = 4`

### 2.3 Muon 优化器与 120.0 小时排期锁定
- **优化器**：`optimizer = {"type": "muon", "momentum": 0.95, "ns_steps": 5}`（非矩阵/1D 参数自动走 `SelectiveAdamW` 零权重衰减）
- **学习率与正则**：`learning_rate = 1.5e-4` → `lr_min = 7.5e-6`（Cosine 退火），`weight_decay = 1.5e-4`, `grad_clip_norm = 1.0`
- **120.0h（5 天）排期参数**：
  - `steps = 19900`, `episodes_per_step = 512`（热启动后每步约 `86k–91k` 训练样本，总计约 `1.75B–1.81B` 在策样本、`~119k` 次 Muon 更新）
  - `eval_every = 2050`（共 10 次 200 局评测：9 次周期评测 + `Step 19900` 终局评测），`save_every = 200`, `checkpoint_every = 25`

---

## 3. `seeta` 4×RTX 4090 硬件拓扑（`B3` 最优档）与监控基线

### 3.1 4×RTX 4090 `3+1` 异步拓扑与环境变量
经 `B1..B6` 六组实测吞吐扫描验证（`T=105` 稠密注意力 + 2D 相对位置偏置属训练侧瓶颈，单卡自博弈 512 局仅需 `~6.0s`），锁定 **`B3` 最优配置**（稳态吞吐 **`3,748.8 wall_smp/s`**，较 `2+2` 拓扑提速 **`+45.4%`**）：
- **设备切分**：`--train-devices 0,1,2 --devices 3`（3 张 4090 DDP `bf16` 训练 + 1 张 4090 ORT `fp16` 单波 `cpo_PlayWave` 异步自博弈，`async_selfplay = true`）
- **推理与微批参数**：
  - `inference_precision = "fp16"`, `on_policy_amp = "bf16"`, `on_policy_microbatch_size = 2048`（训练卡峰值显存 `~17.6 GiB / 24.5 GiB`）
  - `runtime.workers = 1024`, `selfplay_concurrency.leaf_batch_size = 1`
  - `evaluator`: `batch_size = 2048, batch_timeout_us = 45, max_queue_size = 32768, intra_op_num_threads = 1, num_inference_threads = 2`
- **进程环境变量（`launch.sh`）**：`DINO_PREFER_FP16=1`, `DINO_DISABLE_CUDA_GRAPH=1`, `DINO_EVAL_CACHE_MAX=6`（限制 GPU 3 ORT 会话缓存池上限，将自博弈卡显存稳定压在 `< 8.0 GiB`）, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`（加速 128 核主机上的 CPU D6 在线对称增强）

### 3.2 建筑策略专项监控（`building_telemetry.jsonl` & `train.log`）
- **回合日志内联指标**：每步统计终局落盘建筑数 `bldg_placed`、得分构成（`area_vp, goods_vp, livestock_vp, knowledge_vp, bonus_vp, mean_vp`）。
- **专项建筑遥测（`building_telemetry.jsonl`）**：周期记录 8 类米色建筑（`market, carpenter, church, warehouse, boarding_house, bank, town_hall, watchtower`）在含建筑可选动作局面下的：
  - `bldg_prob`：Leader 与 3 个 Follower 的建筑动作策略概率质量 `pi`、实际采样选中率 `ch`、局面出现率 `av`
  - `end_bldg`：按座位与策略头拆分的终局平均上板建筑总数及 8 类子建筑明细分布

### 3.3 早期运行状态与 `Step 1500`（~9.5h / 7.5% 进度）预览基线
- **训练健康度（`Step 41 -> Step 1589`）**：第 41 步平滑切入单波 CPO-KLENT（`async_lag=1, sp_wait=0.1s`），至 `Step 1589` 时 `v_loss` 由 `0.526` 降至 `0.383`，`q_ev` 由 `0.000` 升至 `0.504`，`ess ≈ 0.90–0.92`（自适应 `gamma` 由 `0.0400` 稳步收敛至 `0.0299`），历史对手池采样胜率单调分层（对 `step_00800/1000/1200/1400` 采样权重与胜率梯度清晰）。
- **`Step 1500` 早期快照对比 `burgundy_2p.onnx`（100 局配对换边，`temperature=0.0`）**：
  - 纯网络 `1-sim`（`world_cap=1`）：**`3.0 - 97.0`（胜率 `3.0%`，`-578.0 Elo` `[-921.3, -438.3]`）**
  - 对称 `PUCT-1000`（`c_puct=1.4, fpu=0.2, world_cap=32`）：**`3.0 - 97.0`（胜率 `3.0%`，`-578.0 Elo` `[-921.3, -438.3]`）**
  - 说明：从零初始化仅 7.5% 进度（尚未到达首次 `Step 2050` 周期评测）时，网络刚完成基础规则与价值校准，后续以每 `2,050` 步（~11.9h）的 200 局 `PUCT-1000` 曲线追踪完整 120h 爬升轨迹。

### 3.4 `Step 3512 -> 3513` 在线热更新记录（`alpha: 0.020 -> 0.045`）
- **热更新时点与无缝恢复**：2026-12-18 06:33（UTC+8）于 `Step 3512` 发送 `SIGTERM` 优雅落盘 `checkpoint.pt` 后，同步将 `checkpoint.pt` 中持久化的对偶变量 `klent_state.current_kl_to_leader` 由 `0.0266` 原子重置为 `0.0900`（$2.0 \times \alpha_L$），并从 `Step 3513` 无缝 `--resume`（`PID=3681`，`DINO_EVAL_CACHE_MAX=6`，`GPU 3` 显存 `7,925 MiB < 10 GiB`）。
- **参数变更明细**：
  - `alpha`: `0.020 -> 0.045`
  - `beta`: `1.25 -> 2.0`
  - `cpo.kl_to_leader`: `0.040 -> 0.090`
  - `cpo.kl_to_leader_min`: `0.005 -> 0.012`
  - `cpo.kl_to_leader_max`: `0.30 -> 0.60`
- **数学依据**：
  1. **消除 Gumbel `depth >= 1` 内节点有界 $\sigma(\hat{Q})$ 锁死**：在 `alpha = 0.020` 下，策略熵已收敛至 `ent ≈ 0.92–0.94`（先验 logit 间距 $\Delta\text{logit} = \Delta Q / 0.020$ 过尖）；由于 Gumbel 搜索在 `depth >= 1` 内节点采用确定性非根节点选择且 $\sigma(\hat{Q})$ 有界，过尖先验会在深搜（`3.0s ≈ 61,500 sims`）中锁死内节点 `#2..#4` 候选分支。
  2. **对齐线上 `burgundy_2p.onnx` 先验平滑度分布**：上调至 `alpha = 0.045` 可将闭式不动点先验温度精准对齐线上主力模型 `burgundy_2p.onnx`（实测 `H_med = 1.42, Logit(max-med) = 1.58`），同时按比例放大 `beta = 2.0` 与 `kl_to_leader = 0.090` 保持信赖域阻尼比 $\beta/\alpha \approx 44.4$ 及 Follower 耦合比 $\gamma/\alpha = 2.0$ 不变。
- **恢复后实测动力学验证（`Step 3513..3520+`）**：单步更新熵增量 $\Delta\text{ent} = \text{ent}_1 - \text{ent}_0$ 由热更新前的负值（`-0.002`/步）立即反转为严格正值（每步稳定 **`+0.004 ~ +0.005`**），在 `ema.decay = 0.99` 与 $\frac{\beta}{\alpha+\beta} = 0.978$ 绝热阻尼下平滑抬升策略熵，同时保持 `cpo_ess ≈ 0.88–0.91`、`cpo_gamma ≈ 0.090` 零离策冲击。

### 3.5 `Step 8826 -> 8827` 双版本（2011 初版 + 2019 版 50/50）无损兼容热切换记录
- **热切换时间与无缝恢复**：2026-12-19 16:41（UTC+8）先在副本预编译并跑通 8 项双版本与等价性单测，随后于 `Step 8826` 发送 `SIGTERM` 优雅落盘 `checkpoint.pt`，仅用 ~13s 停机窗口完成 `checkpoint.pt`（`model_state_dict` + `ema_state_dict`）与对手池全部 47 个 `.onnx`（含 `fp16/`）新增 23 行 `type_weight` 归零，并从 `Step 8827` 无缝 `--resume`（`PID=546728`）。
- **双版本与评测配置**：
  - 训练自弈切换为 `--game burgundy_mix`：每局按 SplitMix64 无偏 50% / 50% 抽样 `is_1st_edition ∈ {0, 1}`，双方公国地图在 BGA `#1..#10`（`0..9`）上独立随机抽取（同一 `seed` 下初版与 19 版发牌/地图/骰子完全同构）。
  - 周期评测锁定 `"eval_game": "burgundy"`（100% 2019 版规则，对齐历史 `Step 2050/4100/6150/8200` 的 `8.5% -> 13.5% -> 21.5% -> 23.5%` 基准曲线）。
  - 恢复后首两步（`Step 8827..8828`）指标零冲击：`v_loss=0.497, kl=0.0000, ess=0.873->0.896, gamma=0.0284, mean_vp=110.5->111.2`，`GPU 3` 显存 `7,403 MiB`。

### 3.6 `Step 12691 -> 12692` Muon Minibatch SNR 相变修复、25 步真实验证与 96.0h 续训重启
- **停机备份与 `MB=1024` 事故复盘**：2026-12-20 18:15（UTC+8）于 `Step 12691`（最新评测 `Step 12300` 胜率 `29.0%`）优雅落盘并备份为 `checkpoint.pre_mb_fix_bak.pt`、`train_cpo_klent_5d.pre_mb_fix_bak.json`。最初尝试 `minibatch_size = 1024, lr = 8.57e-5` 虽将 `mb` 从 `6` 提至 `85`，但在 `seeta` 19 点单步 `ACTUAL_KL` 扫描（`/tmp/diag_cpo/diag.log`）中被证实触发了 **Muon Minibatch SNR 相变律**：由于 Muon 的 Newton-Schulz 正交化每步都将小批梯度噪声（`~1/sqrt(0.36*M)`）归一化到单位谱范数，`MB=1024, lr=8.57e-5, beta=1.0` 导致 `ACT_KL = 0.01637`（相对基线 `0.000897` 超调 `18.3×`）、`d_ent_ema = +0.00513/步` 正熵漂移并引发策略崩塌；即使降至 `lr=1.5e-5`，`MB=1024`（`d_ent_ema=+0.00227`）与 `MB=2048`（`d_ent_ema=+0.00068`）仍存在正熵漂移。
- **`minibatch_size = 4096` 黄金甜点与 25 步真实验证通关**：
  - 跨越 SNR 阈值后，**`epochs = 1, minibatch_size = 4096`（`mb = 21~22`, `on_policy_microbatch_size = 2048`, `OMP_NUM_THREADS = 16`）** 在所有测试点均保持 `d_ent_ema < 0`（`-0.00033 ~ -0.00040`，干净跟踪 `ent1 < ent0`），同时稳态单步耗时最快（扫描 `19.8–20.4s/步`，较 `MB=1024` 快 `~22%`）；在 `beta = 1.0, lr_eff = 2.5e-5..2.7e-5` 下 `ACT_KL = 0.00164`、`EMA_KL = 0.000422`（`2.0×` 基线单步推进且零熵超调）。
  - 从 `checkpoint.pre_mb_fix_bak.pt`（排除损坏的 `12800/13000` 快照）在 `/tmp/burg_verify` 执行 **25 步真机闭环验证（`Steps 12692..12716`，`beta=1.0, mb=21~22, lr=2.65e-5`）**：稳态步时 **`24.11s/步`**，`ent0` 稳定于 **`1.234..1.264`** 且 **25/25 步全部满足 `ent1 < ent0`**，**`pool_wr = 481/925 = 52.00%`（>= 52% 门槛）**；随后 100 局 GPU **`PUCT-200` 对抗评测**（`Step 12716` vs `model_step_12600.onnx`）取得 **`53-47`（`53.0%` >= 48% 门槛）**。
- **干净回滚与 96.0h 生产续训（`PID=96467, PPID=1`）**：
  - 恢复 `checkpoint.pre_mb_fix_bak.pt -> checkpoint.pt`，清除损坏的 `model_step_12800/13000.onnx`（含 `fp16/`）并回指 `model_step_12600.onnx -> model_latest.onnx`（对手池保留 63 个干净快照）。
  - 生产配置更新为：`epochs = 1, minibatch_size = 4096, beta = 1.0, on_policy_microbatch_size = 2048`；按实测 `24.11s/步` + 7 次 200 局 `PUCT-1000` 评测（`eval_every = 2000`，每次 `~725s`）标定 **`steps = 26800`**（`14,109` 步 + `7` 次评测 ≈ **`95.9h`**）；Cosine LR 设为 `learning_rate = 4.48e-05, lr_min = 6.0e-06`，使 `Step 12692` 精准以 **`lr = 2.70e-05`** 起步并平滑退火至 `6.0e-06`。
  - 上线实测首 3 步（`Steps 12692..12694`）：`GPU 0/1/2 = 11.2 GiB`、`GPU 3 = 7,925 MiB`；`lr=2.70e-05, mb=21~22, ent0=1.242->1.268->1.250`（每步均 `ent1 < ent0`）、`ess=0.866..0.902`、`q_ev=0.442..0.454`。
