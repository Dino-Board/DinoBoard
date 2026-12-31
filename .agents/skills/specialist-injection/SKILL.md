---
name: specialist-injection
description: DinoBoard 流派坍缩抢救与专家对手双视角（P+V）在线注入手册 — 涵盖流派灭绝双锁死机理（PUCT FPU 先验断崖 + 离轨价值盲区）、零重训零空间先验破冰（Nullspace Prior Unlock）构造高成色流派专家、常驻专家对手池配置、以及让策略头（P）与价值/算分头（V/Score/Breakdown）同步在线学习专家视角（胜局开门学 P + 全局无偏学 V / 全量 P+V）的完整闭环。凡涉及抢救训练中坍缩流派（如科技/蝙蝠/洞穴/特殊引擎流 `<2%~3%`）、构造定点流派专家入池或配置专家视角 P+V 联合训练时使用。
---

# DinoBoard 流派专家构造与双视角（P+V）在线注入手册

当主网在 Stage 1 `CPO-KLENT` 或 Stage 2 `PUCT` 中整体棋力已强（如对前代/基准胜率 `80%+`），但 `episode_stats_extractor` 监控显示某一社区核心高阶流派（如集齐爆发型、特殊胜利条件型、长链引擎型）占比跌破 **`< 2%~3%`** 发生模式坍缩时，严禁盲目推倒重训或用小样本离线硬调价值头。按本手册通过**零空间构造流派专家 + 对手池常驻 + 主网 P 与 V 双头同步学习专家视角**在线拉起。

---

## 一、为什么必须让 P 和 V **同时**学习专家视角？（双锁死定理）

流派一旦在主网中坍缩，会形成 **策略先验（P）与价值估计（V）互相锁死** 的稳定陷阱，单改任何一端都无法自持拉升：

1. **只把专家放进对手池对打（不收专家座位样本）→ 只学会“防专家”，学不会“自己玩”**：
   - 主网只记录自己座位的样本时，面对高水平专家只会学会抢卡/卡死专家的关键牌，而自己座位的该流派成型局数为 0，流派占比纹丝不动（典型案例：7WD 只和科技老师打，只学会卡绿牌、学不会自己凑 6 科技）。
2. **只让 V 学专家视角、屏蔽专家 P（`ZERO_POLICY` 陷阱）→ 卡死在 PUCT 的 FPU 先验断崖**：
   - 在 `PUCT`（模拟数 $N$，`c_puct`，$Q_{\text{init}} = V(s) - \text{fpu\_reduction}$）中，**任何动作在拿到第 1 次搜索访问（`N(s,a) = 1`）之前，根本不会去调用新学准的 `Value Head`**！
   - 一旦主流套路动作被搜出 $Q \approx V(s)$，一个未访问的冷门流派动作 $a$ 要想拿到**哪怕第 1 次访问**，其策略先验必须跨过 **FPU 先验断崖**：
     $$P_\theta(a \mid s) > \frac{\text{fpu\_reduction}}{c_{\text{puct}} \cdot \sqrt{N}} \quad \left(\text{例如 } N=800,\, c_{\text{puct}}=1.4,\, \text{fpu}=0.20 \implies P_\theta(a\mid s) > \mathbf{0.51\%}\right)$$
   - 若主网在坍缩动作上的先验已掉到 `0.05% ~ 0.30%`，即便 `Value / ScoreBreakdown` 头已经把专家盘面学得极准（甚至专家在池里对主网打出 `50%+` 胜率），主网自己自弈时 `PUCT-800` 给该动作的访问次数依然恒为 **`0`**（$\pi_{\text{MCTS}}(a) = 0$），新价值头在搜索树外空转，主网流派占比仍为 `0%`！
3. **只强拉主网 Step 0 先验 P（V 没跟上）或用百局小样本离线微调 V → 实战大幅掉 Elo**：
   - `Value Head` 尚未见过该流派成型终局时，强行把主网先验拉高会导致开局拿第 1 张流派牌、中盘搜索树被旧 `Value Head` 否定而中途弃坑，打出四不像残局掉 `50~100` Elo；
   - 而用 `< 1,000` 局离线样本直接微调 `Value Head` 极易过拟合小样本噪声，破坏主流盘面估值精度。

> **核心铁律**：专家入池后，**`Value`（含 `Score / ScoreBreakdown`）与 `Policy` 必须双头同步在线吸收专家视角数据**——由专家赢棋的搜索分布 $\pi_{\text{MCTS}}$ 把主网先验推过 FPU 断崖，同时由专家全局终局回报无偏校准主网价值头，跨过断崖后主网自身的 `PUCT-800` 自弈即可无缝接管并反超专家。

---

## 二、标准三步实施流程

### Step 1：零重训构造高成色流派专家（Nullspace Prior Unlock）

无需从头训练专家网络，直接基于当前最强主网 `checkpoint.pt` 使用独立 CLI 工具 `scripts/build_nullspace_specialist.py` 做**顶层零空间先验破冰**：

1. **采样真实状态校准集**：从自弈/回放池抽取 `16,000 ~ 24,000` 个真实合法状态 `(features [N, D], legal_mask [N, A])` 保存为 `calib.pt` 或 `.npz`（推荐同时在 `.pt`/`.npz` 中写入 `feature_dim`、`action_space`、`num_players`、`token_layout` 或另传 `--meta-json`，即可离线运行无需加载 C++ 引擎；也可传 `--game <game_id>` 自动查询 `dinoboard_engine.game_metadata`）。
2. **编写流派规则回调脚本（`--rule-script <rule.py>`）**：
   必须定义如下签名的函数，返回与 `legal_mask` 同形的 `float32` 目标 logit 偏移张量（`> 0` 表示条件触发的目标动作、` < 0` 表示付费/弃牌保护、`0` 表示其余非目标动作；脚本内部自动按 `legal_mask` 掩码）：
   ```python
   def compute_delta_logits(features: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
       # features: [B, D] float32, legal_mask: [B, A] bool
       # 返回 delta: [B, A] float32，仅对核心流派动作在满足条件与阶段门控时赋非零值
       ...
   ```
   - **极简高 EV 核心牌表**：**只选 `5 ~ 10` 个真正决定该流派上限的核心引擎动作**（切忌把同色/同标签的 `50+` 张凑数牌全加进去稀释先验）；
   - **盘面条件门控（Conditional Gating）**：只在符合高 EV 触发条件时加正偏置 $+\delta \in [+2.2, +3.6]$ logits（例如：广场牌 $\ge 4$ 才提清场熊/蜂群；手牌 $\ge 6$ 才提塞洞浣熊；场上已有 $\ge 1$ 张不同蝙蝠时阶梯放大第 2~4 张蝙蝠偏置）；
   - **动作阶段门控（Phase Gating，重中之重！）**：若游戏复用同一卡牌槽位 `ActionId` 表示“出牌”与“弃牌当费用”（如森森不息 `162+k`），**必须读取全局阶段位**：仅在 `Play / Take` 阶段加 $+\delta$，并在 `Pay / Discard` 付费阶段对核心流派牌施加 **`-1.2 ~ -1.6` logits 保护惩罚**，防止专家把核心牌当费用扔掉！
3. **一键构造专家 Checkpoint 与 ONNX（+ FP16 Sidecar）**：
   ```bash
   python scripts/build_nullspace_specialist.py \
     --train-config games/<game>/config/train.json \
     --checkpoint runs/<run>/checkpoint.pt \
     --calib-data calib_<game>.pt \
     --rule-script rules/<arch>_rule.py \
     --output-ckpt specialists/spec_<arch>.pt \
     --output-onnx specialists/spec_<arch>.onnx \
     --unlock-top-layers 1 --w-non-target 160.0 \
     --steps 400 --batch-size 256 --lr 3e-4 --weight-decay 1e-4 \
     --blend-alpha 1.0 --max-val-rms 0.005 --min-order-acc 0.975
   ```
   - **冻结与锚定机制**：脚本自动加载 `ema_state_dict`（若无则 `model_state_dict`），**100% 冻结**前 $L-1$ 层骨干、嵌入层及全部 `readout / value_head / score_head / score_breakdown_head / q_head`，仅放开顶层 Transformer 与策略头（`pointer_head / global_policy / policy_head`），以 $\mathcal{L}_{\text{target}}(\text{Huber}) + w_{\text{non}} \mathcal{L}_{\text{non-target}}(\text{MSE}) + 200 \cdot \mathcal{L}_{V}(\text{MSE})$ 优化，并强制检查三大门控指标：**`val_rms <= 0.005`**、**`non_target_order_acc >= 0.975`**、以及正/负偏移均值 **`mean_pos_shift` / `mean_neg_shift`**，同时保存双写 `model_state_dict == ema_state_dict` 的 `.pt` 与 FP32 + `fp16/` ONNX。
4. **专家成色门控（Arena Gate）**：
   - 在 `PUCT-800` 下用导出的专家 ONNX 与当前主网打 `80 ~ 100` 局镜像种子（A-B-B-A）；
   - **合格标准**：专家座位真实打出高纯度目标流派，且对当前主网胜率达到 **`25% ~ 55%+`**（若 `< 10%` 说明牌表过宽或条件/阶段门控有误，必须先修好专家再入池）。

---

### Step 2：常驻专家池 + P 与 V 双视角在线注入配置

1. **主网 Step 0 温和破冰（可选）**：
   - 可向 `build_nullspace_specialist.py` 传入 **`--blend-alpha 0.25` ~ `0.30`** 直接生成 `0.25~0.30 * fitted + 0.70~0.75 * orig` 温和破冰 Checkpoint（自动保持 `ema_state_dict == model_state_dict` 与 `step`），经 `PUCT-800` 镜像种子门控确认对原主网胜率 `>= 48.5%` 后，再以 `--init-from` 或替换起点上线。
2. **`train.json` 对手池与专家座位样本入池标准配置（`training` 块）**：
   ```json
   "opponent_pool_enabled": true,
   "opponent_pool_self_ratio": 0.75,
   "opponent_pool_pinned_models": [
     {"model": "spec_bat_canopy.onnx", "prob": 0.30},
     {"model": "spec_cave_vulture.onnx", "prob": 0.30}
   ],
   "opponent_pool_seat_ingest": {
     "mode": "win_policy_all_value",
     "patterns": ["spec_"],
     "win_margin": 0.0
   }
   ```
   - **配比解读**：`opponent_pool_self_ratio = 0.75` 保证 75% 纯主网自弈提纯上限；`opponent_pool_pinned_models` 的 `prob` 在非自弈切片（`1 - self_ratio = 0.25`）内分配（上例每个常驻专家占总对局 `0.25 * 0.30 = 7.5%`，其余 `0.40` 留给历史快照池防循环遗忘）；
   - **并发与缓存护栏**：调大 `selfplay_concurrency.opponent_pool_max_distinct` 至 `pinned_count + 2`（同步设环境变量 `DINO_EVAL_CACHE_MAX = max_distinct + 2` 防 ORT 显存膨胀）。
   - **大回放池内存盘（`DINO_BUFFER_DIR`）**：Stage 2 大回放池（如 `327,680` 样本 `replay_buffer.npz` + `belief_buffer.npz` 原子写盘峰值 `25+ GB`）在 `30 GB` 小系统盘容器上务必设置 `export DINO_BUFFER_DIR="/dev/shm/<run>_buffers"`，避免写盘触发 `ENOSPC`。
3. **`opponent_pool_seat_ingest.mode` 四种入池模式详解（匹配 `patterns` 命中的专家模型）**：
   - **`"win_policy_all_value"`（首选默认：全局无偏学 V + 胜局开门学 P）**：
     - **`Value / Score / ScoreBreakdown`**：专家座位 **100% 全部对局（无论输赢 $z \in \{-1, 0, +1\}$）** 均进入回放池，保证 $\mathbb{E}[z \mid s]$ **100% 统计无偏**；
     - **`Policy`**：仅当专家在该局击败主网（`z_spec > win_margin`，默认 `0.0`）时，完整保留专家 `PUCT-800` 搜索分布 $\pi_{\text{MCTS}}(a \mid s)$ 参与 `p_loss`，将主网先验推过 `0.51%` FPU 断崖；输/平局则将该局专家座位 `policy_target` 置全 0 跳过 `p_loss`。
   - **`"full_pv"`（强拉备选：专家座位全量 P + V 入池）**：
     - 无论胜负均收录专家座位的 `(P, V, Score, Breakdown)`；适合专家成色极高（胜率 `45% ~ 55%`）或回放池较大需快速冲破深层多步 FPU 断崖时使用，待主网自弈突破 `5% ~ 10%` 自持线后切回 `"win_policy_all_value"` 或逐步退火下调专家配比。
   - **`"value_only"`（纯价值校准，等同 `ZERO_POLICY`）**：
     - 仅收录专家座位的 `Value / Score / ScoreBreakdown`，专家座位 `policy_target` 全部置 0 跳过 `p_loss`；**禁止用于先验已坍缩的冷门流派破冰**（会卡死在 FPU 先验断崖），仅适用于主网先验已足够高、仅需校准终局估值的场景。
   - **`"none"`（完全忽略专家座位）**：
     - 仅收录主网自己座位样本、丢弃专家座位全部样本（仅用于测试或只学防守反制，无法拉升主网自身流派占比）。

---

### Step 3：工程护栏与流派自持验收

1. **监控指标分席位与 `.3f` 精度**：
   - `pipeline.py` 打印浮点型 `custom_stats` 必须保留 **`.3f` 精度**（`.1f` 会把 `<5%` 的早期爬坡全部四舍五入抹成 `0.0`）；
   - 同时关注**行为先导指标**（如场均关键牌数 `cnt_*`、该流派分项得分占比 `vp_*`）与**主胜流派归类指标**（`win_arch_*`；注意在底分大头固定的桌游如森森不息树木底分中，`argmax` 归类阈值较钝，`cnt_*` 与 `vp_*` 能提前几十步反映先验破冰）。
   - 检查主网自弈局（剔除专家自身座位贡献后）的目标流派指标是否真实爬升。
2. **大回放池磁盘护栏（`DINO_BUFFER_DIR`）**：
   - Stage 2 `PUCT-800` 大回放池（`327,680` 样本的 `replay_buffer.npz` + `belief_buffer.npz` 原子写盘峰值可达 `25+ GB`），在 `30 GB` 小系统盘容器上务必设置 `export DINO_BUFFER_DIR="/dev/shm/<run>_buffers"` 走大容量内存盘或独立数据盘，防止停机保存触发 `ENOSPC`。
3. **收官门控**：
   - 每 ~12 小时跑 `200` 局 `PUCT-800` 外部基准测试，确认在目标流派占比拉升至合理区间（如 `5% ~ 20%`）的同时，总对局 Elo / 对前代基准胜率稳步上升或持平不退化。
