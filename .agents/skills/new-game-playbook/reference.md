# DinoBoard 新游戏与 V2 迭代详细参考手册

本文档为 `/home/administrator/DinoBoard` 添加新游戏或升级 V2 模型 7 个阶段的详细工程指南。

---

## Step 1 — 官方规则书与开源引擎差分测试

1. **权威规则来源**：下载官方规则书 PDF 及官方 FAQ/勘误表；若目标对接 BGA，额外核对 BGA 的实现说明、版本年份、变体版图与精确平局判定规则。
2. **开源交叉校验**：在 GitHub 搜索现有成熟实现（BGA PHP/JS 源码、Python/C++/Rust 规则引擎或桌游模拟器）。
3. **差分测试框架**：
   - 在完全一致的随机种子/发牌序列下，用 C++ DinoBoard 引擎与参考引擎对齐回放 `>= 1,000` 局随机与启发式对局。
   - 逐手断言状态转移、合法动作集、轮次顺序、资源/得分变化、阶段切换、终局触发与平局判定 100% 一致。
   - 跑通 DinoBoard 框架契约测试（`pytest tests/framework/ -k <game>`），校验隐藏信息掩码、Schema/Hash 对齐（`BUG-037`）、视角轮转与确定性回放。

---

## Step 2 — 策略驱动的 Token Transformer 编码器设计

### 动工前调研
1. 研读 BGG / 论坛 / 赛事高阶攻略，梳理人类高手真正关注的核心要素：节奏与顺位价值、卡位/抢牌威胁、即时分与终局分权衡、连携触发、板块/套装冲刺、资源转换成本。
2. 先对标主仓已有的 `token_transformer` 典范：
   - **稠密网格/六角盘 + 公共区（`<= ~120` tokens）**：`games/harmonies/`（`tok_v2`）、`games/burgundy/`（V2）。
   - **大型/变长棋盘需稀疏图注意力**：`games/carcassonne/`（`rtok_v2`）、`games/brass/`。
   - **卡牌 / 市场 / 面板类游戏**：`games/arknova/`、`games/6nimmit/`、`games/splendor/`、`games/jaipur/`、`games/forestshuffle/`。

### 核心设计准则与经验教训
- **稠密 vs 稀疏注意力（`graph_sparse_mask`）**：
  - 当 `N_tokens <= ~120` 时优先**全稠密注意力**（`graph_sparse_mask = false`）。现代 GPU 上融合 FP16 注意力跑 105–120 tokens 极快，且不会误切断关键全局依赖（如「公共市场/储藏区 ↔ 棋盘格」）。
  - 仅在 token 数庞大或严格图结构时开 `graph_sparse_mask = true`（`carcassonne`、`brass`），并确认 `global_token_types` 与关系边保证手牌/公共区能一跳触达棋盘。
- **`RelationBias`（`rel_key_col` + `rel_link_col`）契约**：
  - `training/model.py` 按 `links @ key^T + (links @ key^T)^T` 构建关系邻接。
  - **常见坑**：只在 `rel_links` 填了 ID 而忘记在目标 token 上写对应的 `rel_key`，会静默生成 **0 条边**。
  - **规范**：己方与对手的区域/编组 ID 严格互斥（如 `own_reg: 13..36`、`opp_reg: 37..60`），并写单测断言有效对边数 `> 0`、隔离对边数 `== 0`。
- **2D 空间几何、规范化与棋盘无关泛化**：
  - 在 C++ `TokenLayout` 中启用 `token_positions = true`，并在 `train.json` 的 `network` 中配置 `relative_position_radius` 覆盖棋盘直径（如六角盘取 `6`；注意 `train.json` 的 `network` 不接受 `token_positions` 字段）。
  - 对多版图/随机版图游戏，棋盘格设 `anchor_embedding = false`、`entity_id = 0`，迫使网络学拓扑和局部特征而非死记固定格号。
  - 格子特征保持**各向同性**（2D 相对位置已足够时勿塞方向性邻居 one-hot），以便 Step 5 无缝开启 D4/D6 对称增强。
  - 在 `IGameState` 中直接规范化顺序无关状态（如骰子按 `a <= b` 排序），源头消除平凡对称。
- **FP16 Tensor Core 对齐**：`token_dim`（`kHeader + kFeatures + kRelCols`）补齐到 **8 的倍数**（`64`、`80`、`96`）。
- **无损实体标识、未兑现潜在分数与廉价派生战术特征**：
  - 独立卡牌/科技/能力优先精确 one-hot，少做有损桶压缩；
  - **显式输入双方「未兑现的潜在分数」（强烈强调）**：不要只喂记分板上的“面上即时分”，必须把盘面上已形成条件或终局才统一结算的潜在分拆成显式数值特征（挂在各玩家 token 及对应实体 token 上），防止 Value/Score 头只盯面上分数产生短视误判：
    - 例：**自然和弦（`harmonies`）**中盘面地形已凑齐、可以放置但**尚未放置的动物方块**潜在分，以及已摆景观的实时预估分；
    - 例：**卡卡颂**未封口城堡/道路/修道院/农田当前估值、**勃艮第**黄板终局分与未售货物/银币/工人折算分、**森林混洗/方舟动物园**等终局才统一计分的卡牌组合与目标预估分；
    - 原则：只要规则能用低成本确定性算清“假如现在立刻按当前盘面结算能拿多少分 / 还差几步就能兑现多少分”，就直接喂给双方玩家 token（同时保留面上分 + 未兑现潜在分 + 两者之和，视角严格对齐）。
  - 直接在目标 token 上附带廉价派生特征（是否合法购买/放置、资源/工人成本、即时得分预览、成片完成预览、2 人局对手抢夺威胁）；
  - 逐一审计所有中断/子阶段（如爆仓弃牌、连锁奖励），确保网络永远不会“看不到触发源”。

---

## Step 3 — 策略驱动的自回归 Transformer 信念网络设计

参照 `/home/administrator/DinoBoard/.claude/skills/game-ai/belief-net.md` 与 `tracker.md`。

1. **判断是否需要神经信念网**：
   - **需要**：对手暗手牌、身份、隐藏目标与公开行动强相关（选秀、让牌、叫价、诈唬、绕色出牌）。
   - **不需要**：隐藏信息仅来自公开均匀随机（如盲抽袋/洗牌堆且无玩家私密筛选），faithful `IBeliefTracker::randomize_unseen` 即可。
2. **统一架构范式（自回归 Transformer 信念网络）**：
   - 凡需神经信念网的新游戏或 V2 升级（含手牌/目标卡推断与诈唬博弈），**一律采用自回归 Transformer 信念网络 + `sequence_nll` 序列极大似然**（基于 `engine/core/belief_sequence.h`，在均匀合法发牌对数先验上预测残差 logits，根节点 `prepare_for_root` 一次性联合采样整批合法世界并经 `shared_ptr` 缓存）。
   - **彻底淘汰旧范式**：不再使用 `coup`/`liarsdice`/`maskmen` 的 `mlp` 分类头、逐牌独立边际 / `per_entity` 或 IPF 后验拟合，亦不再使用扁平 MLP 主干。
3. **结构化 Token 信念编码（替代定长倒序填充扁平向量）**：
   - 按高阶攻略将公开推理线索编码为结构化实体与事件 Token（未知池中的候选牌/实体 Token、双方公开面板与未兑现潜在分 Token、公开选秀/弃牌/叫价/过牌事件与正负向手牌线索 Token，席位统一按观察者视角轮转），严禁沿用旧式定长倒序填充（reverse+pad）扁平历史链喂给前馈 MLP。
   - 自回归序列生成过程参考 `games/6nimmit/`、`games/arknova/`、`games/brass/`、`games/forestshuffle/` 的 `belief_sequence` 接入方式，但主干与输入表征统一采用 Token Transformer。
4. **硬性隔离不变量**：`IBeliefFeatureExtractor` 仅可读视角掩码后状态（`viz=0` 为 placeholder）+ `IBeliefTracker` 公开事件统计；`IBeliefLabelExtractor` 仅限训练期读真值，AI 推理会话绝对不可访问；信念 logit 温度框架固定为 `1.0`，严禁配置。

---

## Step 4 — 轻量教师引导（切忌过度引导）

1. **教师优先级**：
   - **V2+**：冻结 V1 模型（`MctsPVHeuristic::make_from_onnx`，保留 V1 编码器注册并配 FP16 旁路提速）。
   - **有开源强 AI 的 V1**：速度足够时封装或移植最强开源 Bot。
   - **从零起步的 V1**：按高阶攻略写紧凑快速的 C++ 规则启发式（覆盖得分效率、节奏、卡位与防送分）。
2. **克制引导（“一点点就行了”）**：
   - 目的仅是帮策略/价值头快速跨过初始随机噪声，避免被教师天花板或盲区锁死：
     - 强 V1 教师：`initial_ratio: 0.50–0.65`、`hold_steps: 5–10`、`steps: 30–50`（占总步数 `< 2–3%`）。
     - 弱规则启发式：`initial_ratio: 0.8–1.0`、`hold_steps: 5–15`、`steps: 40–80`。
   - 将 `train.json` 中的 `eval_heuristic` 设为最强教师（V2 用 `v1_teacher_mcts`，V1 用 `rule_v1`），实时追踪超越节点与净胜余量。

---

## Step 5 — 训练路线与防过拟合

同步对照 `/home/administrator/DinoBoard/docs/TRAINING_ALGORITHMS.md`、`.claude/skills/training/overconfidence.md`、`katago-techniques.md` 与 `/value-overfit/reference.md`。

**两条路线共通硬约束**：
- **价值目标**：仅用**纯终局结果 `z`** — **绝不**使用 TD(λ) / GAE 自举。
- **优化器**：`token_transformer` 优先 `"optimizer": { "type": "muon", "momentum": 0.95, "ns_steps": 5 }`（2D 主干权重走 Muon，1D/Embedding/Heads 走 AdamW）。

---

### 5.1 无搜索训练路线（主推：`CPO-KLENT`）

**默认首选路线**：免去训练期昂贵的树搜索，自弈吞吐高出 1–2 个数量级，且推理导出仅保留 Leader（部署零开销）。

#### 核心防过拟合机制（以 `CPO-KLENT` 视角设计）
与 AlphaZero 不同，`CPO-KLENT` 是 **On-Policy 现产现训**（每步 2048 局、`epochs=1–2` 消费完即丢弃），天然不存在“小回放池反复刷旧样本导致 Value 记忆化”的问题；它在长训中真正需要防范的是 **① 无搜索导致的策略早熟坍缩与开局锁死、② 自弈循环遗忘与局部过拟合、③ 仅靠 0/1 终局胜负导致的表示噪声、④ 重要采样（IS）失真**。对应完整防线如下：

| 防过拟合 / 稳定性模块 | 推荐配置 | 防什么过拟合 / 怎么起作用 |
|---|---|---|
| **单次 On-Policy 消费 + 纯终局 `z`** | `episodes_per_step: 2048`（长局可按 `mb~20–30` 取 `192~768`）, `epochs: 1`, `minibatch_size: 4096`, `leaf_batch_size: 1` | 每步全量新鲜样本、不跨步复刷，根治回放池 Value 记忆化与自举漂移 |
| **熵正则 `alpha` + 信任域 `beta`** | 统一以 `SKILL.md` 四档网络默认表为唯一基准（`alpha: 0.04→0.02` 余弦退火，`8M/12M/16M` 锁 `beta: 0.6~0.85` 并按档压低 `lr`） | 锁死稳态策略熵并控单步 KL，防止中大网高 `beta`+偏高 `lr` 致主干 Policy 梯度被 Value/Q 淹没 |
| **CPO 多 Follower 耦合探索** | `num_followers: 3`, `kl_to_leader: 0.08`（`~2×alpha_start`）, `ess_target: 0.87~0.88`, `kl_to_leader_lr: 0.02`, `leader_episode_ratio: 0.34`, `matchup_mode: "vs_leader"`, `off_policy_weight: 0.75`, `follower_alpha_scales: [0.5, 1.35, 2.2]`, `diversity_coef: 0.02` | 在 Leader KL 邻域内维持多条非对称温度策略持续试错，对偶自适应维持 `ess ≈ 0.87`，推理导出仅留 Leader 零成本 |
| **开局探索 + 中盘分叉起点** | `opening_exploration`（`ratio=0.20, T=1.25, uniform_mix=0.15`）+ `midgame_start`（`ratio=0.15, fork 3..8`） | 专治无搜索自弈“开局路径锁死”；`training/klent.py` 自动过滤前缀步不进梯度，后续回报完全无偏，纯增状态分布覆盖面 |
| **历史对手池 `opponent_pool`** | `enabled: true`, `self_ratio: 0.8`, `size: 20~24`, `target_score: 0.55`, `max_distinct: 4`，配环境变量 **`DINO_EVAL_CACHE_MAX = opponent_pool_max_distinct + 2`**（如 `6` 或默认 `8`） | 防止循环遗忘；注意 `SharedEvaluatorCache` 每个缓存会话独立持有 ORT `BFCArena`（`T >= 100` + 2D `RelationBias` + `batch >= 1024` 单会话常驻 `~1.5–2.0 GiB`），严禁设 `DINO_EVAL_CACHE_MAX=128` 以免对手池累积 10+ 快照后撑爆 24GB 显存 |
| **辅助分差头 + EMA 平滑** | `score_head`（`loss_weight: 0.5`, `scale` 宁大勿小对齐真实终局分差使 `s_loss ≈ 0.07–0.13`）+ `ema`（按 `SKILL.md` 四档表：`0.99 / 0.995 / 0.995 / 0.997`，按每个 minibatch 更新） | 用高密度终局分差信号稳住主干表征（零推理开销），滤除单步内高频梯度抖动同时保持采样网络紧跟 On-Policy 自弈 |
| **权重衰减 + 梯度裁剪** | `weight_decay: 2e-4`, `grad_clip_norm: 1.0`, `zero_init_q: true` | 抑制长训权重膨胀与初始 Q 头噪声冲击 |
| **对称样本增强（已原生支持）** | `training.symmetry_augmentation: true`（棋盘无关编码器 D4/D6 同步变换 `(state, legal_mask, action_id)`，不改终局 `z`） | 现已原生接入 `KlentTrainer`（普通 KLENT 与 CPO-KLENT 均支持静态表 `SymmetryAugmenter` 与样本相关 `SampleSymmetryAugmenter`），零额外内存倍增棋盘覆盖面 |

#### 工程与诊断要点
- **多卡高吞吐**：`on_policy_amp: "bf16"`、`on_policy_microbatch_size` 尽量拉大（`2048–4096`）、`compact_replay: {"features_dtype": "float16"}`、`async_selfplay: true`，多卡按 `--train-devices 0,1,2 --devices 3` 物理隔离训练卡与自弈卡（`disjoint=True`）。
- **热启动衔接**：如需借助教师/V1 起步，先短跑 5.2 搜索路线引导热启动，再通过 `--init-from <warmstart>/checkpoint.pt` + `heuristic_guidance.initial_ratio: 0.0` 无缝切入 `CPO-KLENT`。
- **不适用项（仅属搜索路线）**：`selfplay_search`、`playout_cap`、`score_breakdown_head`、`tail_solve_enabled`、回放池复用调优（定期评测的 `mcts_eval_overrides` 按 Step 7 固定为 `PUCT c_puct=1.4`）。
- **健康诊断**：重点盯 `ent0/ent1`（缓慢收敛、不骤降坍缩）、`kl`（温和稳定）、`q_ev`（稳步上升）、`ess`（`>0.60`）以及每 12h 固定对手的 held-out benchmark 胜率。

---

### 5.2 搜索训练路线（备选：`AlphaZero`）

仅在需要极高样本效率、做短步数引导热启动、或强依赖树搜索靶策略/现成棋盘对称增强时选用（`ppo` 仅作次要对照，需降 `lr: 1e-4` 且不支持 `ema`）。

#### 5.2.1 棋盘对称样本增强（`training.symmetry_augmentation: true`）
- **核心洞见**：即使印刷版图花色/点数不对称，只要编码器采用棋盘无关设计（`entity_id=0`、`anchor_embedding=false`、各向同性格子特征 + 2D 坐标），外层晶格仍拥有精确点群对称——如六角盘 **12× D6**（6 旋转 × 2 镜像，`harmonies`/`burgundy` V2）或方格盘 **8× D4**。在 `training/symmetry.py` 中按 batch 行实时变换，**零回放池内存开销**将有效样本与虚拟版图放大 8–12 倍。
- **静态 vs 样本相关**：映射与盘面无关时实现 `IFeatureEncoder::symmetries()` 返回 `EncoderSymmetry{anchor_map, position_affine, action_map}`；仅在规范化依赖样本时实现 `sample_symmetry_count()` + `apply_sample_symmetry()`（如 `carcassonne`）。
- **契约**：`anchor_map[old] = new`、`action_map[old] = new`，对称索引 `0` 必须为恒等变换，支持 `--resume` 途中无缝开启。

#### 5.2.2 AlphaZero（KataGo）防过拟合清单
搜索路线因多步复用回放池，**首要防线是控制样本复用率与窗口宽度，防止 Value 记忆化**：

| 配置项 | 推荐设定 | 作用 / 注意事项 |
|---|---|---|
| **样本复用率** | `(batch_size * train_batches_per_step) / new_samples_per_step < 1.0` | 防价值记忆化（value overfit）的第一道防线 |
| **回放池容量** | `>= 100 * new_samples_per_step` + `"compact_replay": {"features_dtype": "float16"}` | 防止小窗口过拟合陈旧策略 |
| **价值目标** | 纯终局回报 `z` | **绝不**用 TD(λ) 或搜索均值 `V_search` 自举 |
| **`playout_cap`** | `full / fast ≈ 4:1`（如 `192/48` 或 `256/64`），`full_search_prob: 0.25` | 对局提速 3–4× 并降低单局样本相关性 |
| **`score_head` / `score_breakdown_head`** | `0.5` / `0.25`（令初始 `s_loss ≈ 0.1`） | 高密度主干监督，零推理成本 |
| **`ema`** | `decay: 0.99`（`0.99–0.995`） | 平滑自弈/评测导出权重且不滞后 |
| **`temperature_schedule`** | 快指数衰减（`initial: 0.85 → final: 0.1, halflife_plies ≈ 0.08 * avg_plies`） | 保持残局价值目标干净 |
| **`opening_exploration` / `midgame_start`** | `ratio: 0.25` / `0.15` | 拓宽开局与中盘多样性 |
| **`opponent_pool`** | `enabled: true, self_ratio: 0.75–0.8, max_distinct: 2–4, size: 20` | 防循环遗忘与自弈坍缩 |
| **自弈搜索（强制纯 `PUCT`）** | **固定默认 `PUCT`（严禁设 `selfplay_search: gumbel`！）** | 配 `c_puct: 1.4`、`fpu_reduction: 0.2`、`dirichlet_shaped: true`、`root_policy_temperature: 1.25->1.1`；随机游戏 `world_cap ≈ √sims`（严禁 `world_cap=1`）；**严禁用 Gumbel 跑 MCTS 训练或搜索微调** |

---

## Step 6 — 硬件吞吐调优

对照 `/home/administrator/DinoBoard/.claude/skills/training/performance.md`：

1. **推理栈**：开启 `"inference_precision": "fp16"`（若 4090/大 batch 下 FP32 反快且无显存瓶颈可实测择优），设置 `DINO_PREFER_FP16=1`，确保 `LD_LIBRARY_PATH` 指向 CUDA/cuDNN 库。
2. **CUDA Graph 分桶对齐**：ORT CUDA Graph 按 **2 的整次幂**向上取整，务必设 `evaluator.batch_size` 为 `128 / 256 / 512`（切勿设 `384`，会白白 padding 浪费 25% 算力）。
3. **2–3 分钟快速扫参**：开长训前扫描 `(episodes_per_step, workers, leaf_batch_size, evaluator.batch_size, num_inference_threads)`，看 `nvidia-smi` 稳态利用率达 `~95–100%` 并同时关注 `mcts/s` 与 `smp/s`。
4. **多卡扩容**：保持 `network` 与本地热启动一致以便 `--resume` 无缝衔接；等比例放大 batch/workers/buffer，保持 `reuse < 1.0`。

---

## Step 7 — 评测尺子（训练期 PUCT）与大预算上线调优（`1.0s → 3.0s` 裸 Gumbel）

把**「训练期定期评测尺子」**与**「上线发版冲棋力上限的搜索调优」**彻底解耦，既保证训练期零调参不踩坑，又能在线上 `3.0s/步` 吃满裸 `gumbel` 的 +60~80 Elo 红利。

---

### 7.1 训练期定期评测（Benchmark）— 固定用 `PUCT`（每 ~2 `4090 * 天`、`4 * 4090` 下每 12h 测 200 局，占总训练算力 ~1%）
- **为什么评测用 `PUCT`**：
  - 几乎无需调参、极难犯错，不依赖模型的先验 logit 温度与值头校准尺度，拿 V2（如 `CPO-KLENT`）和 V1（如 `AlphaZero`）跨代对打时作为尺子最公平；
  - 彻底免除开训前为低预算评测额外扫 Gumbel 参数的成本与漂移隐患。
- **固定配置（直接写入 `mcts_eval_overrides`）**：
  - 算法：`puct`，**`c_puct: 1.4`**、**`fpu_reduction: 0.2`**；
  - `world_cap`：纯确定性游戏填 `0`；随机/隐藏信息游戏直接按 **`world_cap ≈ √S_bench`** 取最近的 2 的整次幂（严禁填 `1`）。
- **预算标定 `S_bench` 与 CPO-KLENT 深搜铁律（每 ~2 `4090 * 天` / `4 * 4090` 下每 ~12h 测 200 局）**：
  - **严禁浅搜评测（如 `PUCT-64`）**：无搜索 `CPO-KLENT` 退火中后期的进步集中于主干表征与长局 Value Head 校准，浅搜受 1–2 层先验与骰子运气主导会呈现长达数千步的假横盘（勃艮第同种子 200 局审计：`Step 16,200 → 17,200 → 18,000 → 19,200` 在 `PUCT-64` 下为 `43.0% → 42.0% → 41.5% → 50.0%`，而在 `PUCT-1000` 下为 **`48.0% → 54.5% → 53.0% → 60.5%`**）；叠加每轮周期测评更换种子（`200` 局 `95% CI ≈ ±7%`），极易误判为倒退。
  - **原生全卡并发深搜配置**：在 `selfplay_concurrency` 中配置 **`"eval_leaf_batch_size": 16`**（框架在 `eval_every` 步自动暂停异步自博弈、回收 `evaluator.devices` 全部 GPU 并发执行，局部 `EvaluatorPool` 返回即释放显存），重策游戏直接取 **`S_bench = 2000 ~ 4000`**（如 `simulations: 3000, world_cap: 64`）；若遇周期测评单点波动，务必用**固定同一种子段 + `PUCT >= 1000~3000`** 跨里程碑配对复测。

---

### 7.2 上线大预算搜索调优 SOP（基准：RTX 4070 Ti SUPER FP16 · `3.0s/步`）

准备把训练好的模型（或 V1/V2 候选）上线至大模拟预算时，用冻结 ONNX（FP32 + FP16 旁路文件）跑 `scripts/search_arena.py` 实测定参：

> **默认锁定项（不调）**：采用 **裸 `gumbel`**，固定 `gumbel_batch_slices: true`、`gumbel_c_visit: 50.0`、`gumbel_noise: false`。
> （大预算下**禁止**开启 `turn_dag_share: true` — 换序扎堆与公私账本混用会稳定掉 ~`-25 Elo`。）
>
> **唯一需要调的 3 个算法符号**：
> - **`c`**（`gumbel_c_scale`）：内部节点 Q 值相对先验的权重（值头归一化在 `[-1, +1]`、分母固定 `2 * value_clip = 2.0` 时，**`c = 1.0`** 是引擎默认与全游戏通用标尺锚点）。
> - **`m`**（`gumbel_num_considered`）：根节点 Sequential Halving 淘汰赛入围候选招数（为控制扫参网格成本默认按 2 的整次幂档位扫；`net_mcts.cpp` 本身完全支持非 2 的幂如 `m=12`：`12→6→3→2`）。
> - **`w`**（`world_cap`）：多世界决定化上限（纯确定性游戏固定 `0` 跳过）。

#### 1. 深树吞吐标定（硬件标定，同时覆盖 `gumbel` 与基准 `puct`）
- **深度与局面铁律**：在单桌 RTX 4070 Ti SUPER FP16 上，**必须在目标 `3.0s` 深度（`≥ 30,000 sims` 或先粗估一轮 `S_3s` 后按该深度复测）+ 完整 `max_game_plies`（覆盖开/中/残全盘）下跑标定**。严禁用 `1,000 sims` 浅树或截断短局代替——浅树下大 `leaf_batch_size`（如 `128`）碰撞率虚高，与深树峰值甜点完全不同。
- 使用 `scripts/search_arena.py calibrate`（默认开启对称 **A-B-B-A** 轮转，抵消冷启动、温控降频与后台抖动；`--max-plies` 默认 `0` 自动读取 `game.json` 的 `max_game_plies`，绝不硬截 160）：
  ```bash
  # agents_calib.json 中各候选 simulations 设为目标 3.0s 深度（>= 30,000 或预估 S_3s）
  DINO_PREFER_FP16=1 CUDA_VISIBLE_DEVICES=0 python scripts/search_arena.py calibrate \
    --game <game_id> --agents agents_calib.json \
    --names g_lb32 g_lb64 g_lb128 puct_lb128 --games 4 --out runs/<id>_calib.json
  ```
- 扫描 `leaf_batch_size ∈ {32, 64, 128, 256}` 以及纯工程并发项（编码线程、推理批大小等）；
- 在 **唯一叶子率 `exp/sim ≥ 0.985`** 的前提下，各自取 **有效唯一叶子速率（`eff_leaf/s = sims/s × exp/sim`）峰值** 作为最优 `lb*`（4070 Ti SUPER 深树下两者通常同为 `128`），**同时盯住 `search_ms P90`**（确保线上个别高分支长局面不超时）；
- 按输出的 `S_3s`（`sims/s × 3.0`）锁定 `3.0s` 生产固定预算，并算出 **`1.0s` 调优档预算 `S_1s = round(S_3s / 3)`**。
- **引擎硬约束**：`algorithm=gumbel` 不支持 `time_limit_ms > 0`（`net_mcts.cpp` 会直接抛异常），必须使用标定好的固定 `simulations`（`time_limit_ms: 0`）。

#### 2. `1.0s` 预算档单变量调优：`c → m → w`（预算 `S_1s = S_3s / 3`）
在 **`1.0s` 预算档（`S_1s`）** 下做单变量扫描：相比直接扫 `3.0s` 提速 **3 倍**，同时与 `3.0s` 仅差 3 倍预算跨度，避免了 `1k → 64k` 跨度下 `c_scale` 右移与 `m=16` 过稀的漂移风险。

统一采用 **同种子交换先后手星型配对赛**（`--anchor` 仅打基准，每对 150–200 局）。
> **统计铁律（仅劣势止损，防 peeking）**：`--futility-games 80 --futility-wr 0.40` 在 `--anchor` 模式下**只淘汰明显劣势候选（`<40%`），绝不因早期高胜率提前宣判胜出**（避免 sequential peeking 膨胀假阳性，胜出候选必须打满 200 局）。
```bash
# 并发注意：单卡最优 --threads 4~6（如 64 会严重争锁拖慢吞吐）；
# 多卡（如 4×4090）严禁单进程挂多卡（会自动关闭 CUDA Graph），
# 应启动多个独立进程各绑 CUDA_VISIBLE_DEVICES=0..3（每进程 --threads 4~6）分担不同候选或不同 --seed！
DINO_PREFER_FP16=1 CUDA_VISIBLE_DEVICES=0 python scripts/search_arena.py match \
  --game <game_id> --agents agents_1s.json \
  --anchor g_c10 --names g_c10 g_c05 g_c20 \
  --games-per-pair 200 --futility-games 80 --futility-wr 0.40 \
  --seed 777000 --threads 4 --out runs/<id>_search_tune_1s.json
```
1. **扫 `c`**：固定 `(m=16, w=0 或接近 √S_1s 的 2 的幂)`，按 2 倍刻度扫 **`c ∈ {0.5, 1.0, 2.0}`**（极高方差游戏左补 `0.25`；前两名接近可补测中点，宽平台取偏稳一侧）→ 锁定 **`c*`**；
2. **扫 `m`**：扫 **`m ∈ {8, 16}`**（极小分支补 `4`，极大分支补 `32`；按需亦可测非 2 的幂如 `12`）→ 锁定 **`m_1s*`**；
3. **扫 `w`**（仅随机/隐藏信息游戏）：围绕 `√S_1s` 扫相邻 3 档 2 的整次幂 **`{w0/2, w0, 2*w0}`** → 锁定 **`w_1s*`**。

#### 3. `3.0s` 生产档映射与等墙钟 `PUCT=1.4` 硬性守门终审（一票否决权）
1. **映射参数至 `S_3s`**：
   - **`c`**：直接沿用 `c*`（`1.0s → 3.0s` 仅 3× 跨度，几乎无漂移）；
   - **`m`**：取 `m_3s = max(16, m_1s*)`（高预算下 `m=16` 为工整的 4 轮淘汰赛甜点，必要时复核相邻档位）；
   - **`w`**：按 **`w_3s ≈ w_1s* × √3`** 取最近的 2 的整次幂（不完美信息游戏顺带复核相邻一档 2 的幂）。
2. **等 `3.0s` 墙钟硬性守门配对赛（必须换全新互斥 `--seed` 段，基准方 `PUCT` 同样配满 `w_3s*` 与 `lb_puct*`）**：
   - **为什么绝不能跳过 `PUCT=1.4` 守门**：Step 2 内部扫出的 `+60 ~ +100 Elo` 只代表 Gumbel **自身参数修正后的局部最优**，**完全不能证明它强于等墙钟 `PUCT`**！一旦模型先验偏尖（如低 `c_scale` / 零 Dirichlet 噪声训出的模型，或低 `alpha` 模型）且游戏包含多步确定性战术算路，Gumbel 内节点有界 $\sigma(\hat{Q})$（`±c_scale` logit）会锁死对手反制分支，被无界 $\sqrt{N}/(1+N_a)$ 的 `PUCT=1.4` 大幅反杀（`azul_tok` 实测：Gumbel 内部扫 `c=0.5, w=128` 虽比原 Gumbel 涨 `+100+ Elo`，但在 `3.0s` 守门赛中 `96k` Gumbel 对等墙钟 `119k` `PUCT (c=1.4, w=128, lb=128)` 仅得 **`28.1%` / `-163.0 Elo`**！若不设 `PUCT` 守门直接切 Gumbel，线上将血亏 `160+ Elo`）。
   - **候选方**：满配裸 `gumbel (S_3s_gumbel, c*, m_3s*, w_3s*, lb_gumbel*)`
   - **守门基准方**：AlphaGo 原文 **`puct (S_3s_puct, c_puct=1.4, w=w_3s*, lb_puct*)`**（必须同样给 `puct` 配上扫出的最优 `w_3s*` 与 `lb_puct*` 等墙钟模拟数，公平对决！）
   ```bash
   DINO_PREFER_FP16=1 CUDA_VISIBLE_DEVICES=0 python scripts/search_arena.py match \
     --game <game_id> --agents agents_3s.json \
     --anchor puct_3s_14 --names puct_3s_14 gumbel_3s_tuned \
     --games-per-pair 200 --seed 888000 --threads 4 --out runs/<id>_3s_final.json
   ```
3. **双分支准入判决与上线落盘**：
   - **分支 A（`gumbel_3s_tuned` 显著击败或战平 `puct_3s_14`）**：裸 `gumbel` 准予作为 `games/<id>/config/online_search.json` 的 `default` 线上算法上线；
   - **分支 B（`gumbel_3s_tuned` 输给 `puct_3s_14`）**：**`PUCT=1.4` 守门触发否决！** 严禁将线上切为 Gumbel；必须将升级后的 **`puct (c_puct=1.4, w=w_3s*, lb_puct*, tail_solve_enabled=true)`** 设为 `online_search.json` 默认线上配置（把调参挖出的 `world_cap` 跨回合树复用、`lb_puct*` 等跨算法红利吃干榨净），同时将最优 Gumbel 参数存为 `gumbel_tuned_ref` 备查。
   - 生产存在多桌并发时对 `simulations` 预留 10–15% 耗时余量，落盘至 `games/<id>/config/{online_search.json, mcts.json}`（保持 `web.json` 为 `100` 次纯单叶 `PUCT` 不动）并同步线上服务（`bga-dinoboard` / `DinoBoard-service`）。
   - **MCTS 训练禁令**：自弈训练与搜索微调阶段**一律严禁使用 Gumbel（禁设 `selfplay_search.algorithm: "gumbel" / "turn_gumbel"`）**，必须固定使用带 KataGo 护栏（`root_policy_temperature` + `dirichlet_shaped`）的纯 `PUCT`。

---

## 常见避坑清单（Known Pitfalls）

- **稀疏掩码隔离公共区与棋盘**：开启 `graph_sparse_mask = true` 却未通过 `global_token_types` 或 `rel_links` 连通市场/手牌与棋盘，会让网络变成“瞎子”；`N_tokens <= ~120` 时首选全稠密。
- **静默零边 `RelationBias`**：只在 `rel_links` 填了 ID 而漏设目标 `rel_key` 不会报错，但边数为 0；训练前必跑断言检查。
- **CUDA Graph 分桶浪费**：`evaluator.batch_size` 取非 2 的幂（如 `384`）会静默 padding 到 `512`，白丢 20–25% 吞吐。
- **`score_head.scale` 过小**：导致 `s_loss` 压过 `v_loss`；务必按实测分差标准差定 `scale` 使初始 `s_loss ≈ 0.1`。
- **在 MCTS 训练或微调中误用 `selfplay_search.algorithm: "gumbel"`（严禁！）**：Gumbel 蒸馏目标 $\log \pi_t + \sigma(\hat{Q})$ 无有限熵不动点，同时禁用了 `root_policy_temperature` 与 `dirichlet_shaped`，中高 sim 下压小 `c_scale` 还会同步锁死内节点战术反制（如 `azul_tok` 历史教训）；凡 MCTS 训练/热启动/微调一律固定用 `PUCT`，严禁擅自切为 Gumbel。
- **大预算开启 `turn_dag_share: true` 或给 `gumbel` 传 `time_limit_ms > 0`**：高 sim 下 `turn_dag_share: true` 稳定亏 ~`-25 Elo`（改用裸 `gumbel` + `gumbel_batch_slices: true`）；`algorithm=gumbel` 传 `time_limit_ms > 0` 会直接抛异常，必须配固定 `simulations`。
- **`turn_gumbel` 强 Softmax-Max（`turn_max_tau > 0`）**：会放大神经估值噪声并造成严重掉分（`-52.5 Elo`），务必保持 `turn_max_tau: 0.0`。

---

## 附录：为什么大预算下裸 `gumbel` 优于 `turn_gumbel` 与 `puct`？

过去常有误解认为“Gumbel 只适合几十步的低预算，高预算还是 PUCT 或 `turn_gumbel` 更强”。在修复工程瓶颈（为裸 `gumbel` 开放 `gumbel_batch_slices=true`、拉齐 `lb=128` 吞吐）并解放 `c_scale` 后，勃艮第 4k / 16k 档数千局同种子配对实测一致证明：**裸 `gumbel` 领先 `turn_gumbel` ~28 Elo、领先最强 `puct`/`turn_puct` ~60–80 Elo**。其底层机理非常清晰：

### 1. 为什么裸 `gumbel` 优于 `turn_gumbel`？
`turn_gumbel` 原本在裸 Gumbel 上叠加了两项主要改动：阶段合批（`turn_batch_slices`）与换序共享估值（`turn_dag_share`）。
- **速度红利已完全拉平**：阶段合批现已直接移植给裸 `gumbel`（`gumbel_batch_slices=true`），两者在单桌 4070 Ti SUPER（`lb=128`）上吞吐完全一致（均 ~21.3k sims/s）。
- **`turn_dag_share=true` 在大预算下变成负累（三组独立对照一致约 `-25 Elo`）**：
  1. **换序扎堆挤占预算**：同一回合内先 A 后 B 与先 B 后 A 汇合到同一子节点 \(X\)；高预算下某条路径把 \(X\) 搜出高分后，其余换序边哪怕只访问过 1 次也会直接读到 \(X\) 的高公用均值，诱使搜索把大量预算反复灌向同一个早已被搜透的盘面 \(X\)，挤占探索真正不同战术分支的预算。
  2. **公私账本口径失真**：选边读子节点汇聚所有父路径的公用均值，而访问数与向上回传却按各边私账累计；低预算（~100 sim）时“借邻居情报”利大于弊，但高预算精细算杀时系统性估值漂移会直接污染排序。

### 2. 为什么裸 `gumbel` 优于 `puct`？
1. **根节点「公平淘汰赛 + 纯 Q 决胜」 vs PUCT「先验马太效应 + 历史投票」**：
   - PUCT 探索项正比于网络先验 \(P(a)\)，且最终按总访问次数落子；一旦高先验次优招在前大半程攒下大量访问老本，冷门妙手即便后半程 Q 值反超也常常追不回票数。
   - 裸 Gumbel 用 Sequential Halving（如 `m=16`：`16→8→4→2`）给每轮存活招分配**完全均等**的算力，决赛 2 强各吃满数千次深算，并直接按 \(\text{logit} + \sigma(Q)\) 决胜（高预算下 \(\sigma(Q)\) 权重极大，先验残余几乎归零）。
2. **随机/隐藏信息游戏的「同考卷控制变量（Slice-Aligned CRN）」**：
   - PUCT 按异步访问给各招分世界，好招与臭招面对的骰子/暗牌序列并不对齐，微小胜率差易被运气方差淹没。
   - DinoBoard 的 Gumbel 在同一 Sequential Halving 切片内让所有存活候选招共享**完全相同的未来世界 `wk = slice % K`**（`engine/search/net_mcts.cpp:1581-1599`），两招相减时随机环境方差大幅抵消，高预算下对 2%–3% 的精细优势分辨力远胜 PUCT。
3. **大 Batch 并发（`lb=128`）下内部节点「无假分分流」与指数级剪枝**：
   - PUCT 并发 128 个叶子靠 Virtual Loss 临时给在途边硬扣 `-1` 假分，并发越大 Q 失真越严重；
   - Gumbel 内部节点（`gumbel_interior_edge`）按 \(\pi' = \text{softmax}(\log P + \sigma(Q))\) 计算目标访问比例，直接挑「当前（含在途）占比缺口最大」的边派兵——**不污染 Q 值**，且一旦深算证实某条边是臭棋，`softmax` 会指数级瞬断供兵，不像 PUCT 的 \(\sqrt{N}/(1+N_a)\) 总忍不住回头摸死胡同。
4. **为什么过去会有「高预算 PUCT 更强」的旧印象？以及什么时候 `puct=1.4` 确实会反杀裸 `gumbel`（守门员边界条件）？**
   - **在先验平滑健康（`Logit(max-med) ∈ [1.8, 4.8]`）的随机/重策游戏（如 `burgundy` MCTS 网）上**：过去裸 Gumbel 吃亏多因没开 `gumbel_batch_slices=true` 或误设了过小的 `c_scale=0.1~0.3`；补齐合批并放开 `c_scale` 后，裸 Gumbel 凭借根节点 Sequential Halving + Slice-Aligned CRN 通常领先 PUCT `+60~80 Elo`。
   - **但在「先验过尖 + 多步确定性硬战术博弈」边界下，`puct=1.4` 会大幅反杀最优 `gumbel`**：当模型先验被训得极尖（如 `azul_tok` 用 `gumbel_c_scale=0.22 + 0 Dirichlet` 训练，或低 `alpha` 未经搜索微调的网络）时，Gumbel 的 `top-m` 只能解救根节点（`depth = 0`），而 `depth >= 1` 所有内节点确定性追踪 $\pi' = \operatorname{softmax}(\log P + \sigma(\hat{Q}))$，对未访问冷门反制招的抬升渐近有界（$\le c_{\text{scale}}$ logit，`c=0.5` 时仅 `+0.5` logit），在花砖一轮 9 步完全确定性拿砖算路中会永久漏算对手低先验卡砖/塞地板强招；反观 `PUCT (c_puct=1.4)` 在每个内节点都有无界的 $\sqrt{N}/(1+N_a)$ 探索项强行破锁，且大 `lb=128` 吞吐更快（`azul_tok` `3.0s` 等墙钟实测：`PUCT=1.4` 领先最优 Gumbel **`+163.0 Elo`**）。这正是 **Step 3 强制以等墙钟满配 `PUCT=1.4` 作为最终上线守门员**的第一性原理依据。
