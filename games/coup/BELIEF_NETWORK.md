# Coup V2 架构、信念网络与规则对齐（Belief Network & Token Transformer）

本文档说明 Coup（`games/coup`）V2 的核心实现：BGA 对齐规则、`CoupBeliefTracker` 事件记忆、自回归信念网络（`belief_sequence`）以及策略驱动 Token Transformer 编码器。框架级接口见 [ALGORITHM_OVERVIEW.md](../../ALGORITHM_OVERVIEW.md)。

---

## 1. BGA 对齐规则与物理不变量

为消除早期局部规则偏差并经受 ≥1,500 局 BGA 差分测试（[test_bga_differential.py](../../tests/coup/test_bga_differential.py)），`CoupRules` / `CoupState` 严格对齐官方与 BGA（`bga-coupcitystate`）语义：

| 规则项 | V2 对齐语义 | 实现位置 |
|---|---|---|
| **2P 首家起始金币** | 2P 局 `first_player` 仅得 `1` 金币（其余玩家 `2` 金币）；3P/4P 全员 `2` 金币 | `coup_rules.cpp` |
| **0 金币禁止 Steal** | `coins[target] > 0` 才生成 `kStealOffset + target` | `coup_rules.cpp` |
| **Assassinate 扣费时机** | 宣言时不先扣费；行动被挑战且证明撒谎时退回/不扣（`0` 费），进入执行或被 Contessa 成功阻挡时扣除 `3` 金币（`finish_successful_block` / `resolve_unblocked_action`） | `coup_rules.cpp` |
| **回合上限** | `max_game_plies: 250`（防止双方僵持无限循环） | `config/game.json` |
| **牌库确定知识与 taint** | `deck_known[p][r]` 记录 `p` 确定在牌库或 `deck_known_taint[p][q][sl]==1` 槽位中的牌数；任何对手抽未知牌（Exchange / 挑战自证重抽）都会对其未知槽位标 taint | `coup_state.h`, `coup_rules.cpp` |

---

## 2. V2 事件协议与 `CoupBeliefTracker` 行为记忆

`coup_events::extract_events_only`（`coup_register.cpp`）将每步公开动作/状态变化转为类型化公共事件，`CoupBeliefTracker<NPlayers>`（`games/coup/coup_belief.{h,cpp}`）仅消费公共事件，保证跨视角完全一致：

- **Pending 生命周期（无悬挂 bug）**：`action_declared` / `block_declared` 设置 `pending_claimer_`, `pending_claim_role_`, `pending_is_block_`；`challenge_declared` 设置 `pending_challenged_`, `pending_challenger_`；**所有**结算事件（`*_unchallenged`、`*_resolved_truthful`、以及 `claim_refuted` / `block_refuted`）一律调用 `clear_pending()`。
- **Post / Pre 洗牌双层计数器**：`reshuffle_epoch_[p]` 在 `exchange_complete` 或 `*_resolved_truthful`（被挑战证明有牌并洗回重抽）时递增，调用 `on_reshuffle` 将 `post` 层累加进 `pre` 层并清零 `post`：
  - `RoleCounter`（`N × 5`）：`action_claims`、`block_claims`、`caught_bluffs`（`claim_refuted` / `block_refuted`）、`challenges`。
  - `ScalarCounter`（`N`）：`desperation_contessa`（`1` 命时声明 Contessa 挡刺杀）、`passed_block_fa`（跳过阻挡外援）、`passed_block_steal`（持币 `> 0` 时未挡偷窃）、`passed_block_assassinate`（`2` 命时未挡刺杀）、`income_taken`。
- **5 条有界历史环缓冲（`kMaxHistoryEvents = 5`）**：每条 `CoupHistoryEntry` 记录 `kind`（8 类）、`actor`、`target`、`role`、`action_type`（`0..6` 对应 Income/FA/Coup/Tax/Assassinate/Steal/Exchange）、`coins`、`lives`、`flag`、`epoch`（用于计算 `same_epoch`）。
- **中途接入（Mid-game Bootstrap）**：`pack_init_payload(gt_state, perspective)` 与 `init(state, perspective, payload)` 无损序列化并恢复全套 V2 `pre`/`post` 计数、`reshuffle_epoch`、`pending_*`、5 条历史及 `own_deck_known` / `own_deck_known_taint`。

---

## 3. V2 自回归信念网络（`belief_sequence`）

V2 彻底废弃 V1 的 `(N-1) × 20` 独立两分支 MLP，改为框架原生 **Autoregressive Belief Network**（`config/belief.json`: `type: "autoregressive"`, `loss: "sequence_nll"`），在 15 张物理卡牌空间上按对手逐段自回归采样联合手牌。

### 3.1 15 卡空间、`deck_known` 约束与无偏标签

- **物理卡牌 ID**：`cid = 3 * role + copy`（`role ∈ 0..4`，`copy ∈ 0..2`，共 `kTotalCards = 15`）。
- **对手可用池（`compute_opponent_eligible_pool`）**：
  - `accounted[r] = public_revealed[r] + observer_unrevealed[r] + observer_exchange_drawn[r]`
  - `guaranteed_in_deck[r] = max(0, raw_deck_known[r] - tainted_opp_slots)`
  - `m_pool[r] = max(0, 3 - accounted[r] - guaranteed_in_deck[r])`
  - 当 `known_total > deck_size` 且存在 taint 槽位时，`randomize_unseen` 先将 `deck_size` 张已知牌钉入牌库、其余溢出分配至随机选择的 taint 槽位，再补充剩余未知槽位，保证不抛出池耗尽异常。
- **Copy-Permutation 无偏标签**：`CoupBeliefLabelExtractor` 对每个角色 `r` 的 `m_pool[r]` 个副本索引 `{3r .. 3r + m_pool[r] - 1}`，使用 `(truth.state_hash() ^ observer ^ r)` 确定性随机洗牌后再分配给真实持牌对手，消除物理 copy 下标偏差，使未训练网络在均匀先验下 `b_gain == 0`。

### 3.2 8-对齐输入特征（304 / 392 / 480 维）

`CoupBeliefFeatureExtractor<NPlayers>`（`sequence_layout = {classes: 15, segments: NPlayers - 1}`）输出 `216 + 88 × (NPlayers - 1)` 维特征（2P=`304`，3P=`392`，4P=`480`，全为 8 的倍数）：

1. **Global 块（56 维）**：`raw_unseen[5]`、`guaranteed_in_deck[5]`、`raw_deck_known[5]`、`max_possible[5]`、`zero[5]`、牌库/回合/存活与 1v1v1 标量（7 维）、`stage` one-hot（11 维）、`declared_action` 类型 one-hot（7 维）、`pending_role` one-hot（5 维）与 `pending_is_block`（1 维）。
2. **Per-Opponent 块（`88 × (NPlayers - 1)` 维）**：存活/生命/金币阈值/taint 槽位/已亮出牌（16 维）、超几何先验 `p_ge1[5]` 与 `p_2[5]`（10 维）、`post` 行为计数（21 维：`action_claims[5]`, `block_claims[5]`, `desperation_contessa`, `caught_bluffs[5]`, `challenges[5]`）、`post` 负信号告诉（4 维：`passed_block_fa/steal/assassinate`, `income_taken`）、鸽笼矛盾摘要（2 维）、`pre` 计数与 `last_reshuffle_kind` / `last_revealed_role`（26 维）、`pending_claimer` 标志（1 维）、当前回合/轮询顺序与相对座位步数（8 维）。
3. **逆序历史链（`5 × 32 = 160` 维）**：最近 5 条 `CoupHistoryEntry`，每条 32 维（`kind` 8 + `actor_rel` 4 + `target_rel` 4 + `role` 5 + `coins` + `lives` + `same_epoch` + `action_type` 7 + `flag`）。

### 3.3 采样与 MCTS 隔离

`prepare_for_root` 在 root 处调用 `belief_sequence::sample(..., kBeliefSampleBatch=128)` 并通过 `std::shared_ptr` 缓存联合样本；MCTS 每次世界抽样时 `sim_tracker = tracker.clone()`（O(1) 共享样本），`randomize_unseen` 从缓存抽取一致联合手牌并强制满足 `deck_known` 与剩余池守恒；若无信念模型或无有效样本则自动回退到带 `deck_known` 约束的均匀无放回采样。

---

## 4. V2 Token Transformer 编码器（`CoupFeatureEncoder`）

策略/价值网络在 `config/game.json` 中声明 `feature_dim: 0`，由 `CoupFeatureEncoder<NPlayers>`（`coup_net_adapter.{h,cpp}`）输出变长结构化 Token（`kTokenDim = 80`，FP16 Tensor Core 8-对齐）：

- **5 类 Token**：
  - `0: Global`（1 个，含阶段、行动、声明/阻挡角色、2-life/1-life 被刺杀标志、`must_keep_contessa_second_chance`、轮询进度等）；
  - `1: RolePool`（5 个，含角色能力、可见/自身/交换池、精确 `guaranteed_deck` / `raw_deck_known`、`max_opp_possible`、超几何持有率及各对手 `post`/`pre` 行为）；
  - `2: Player`（`N` 个，按相对座位顺序编码自身与对手生命、金币阈值、Exchange/Reshuffle 次数、鸽笼矛盾及被动未挡牌次数）；
  - `3: MyInfluenceSlot`（2 个，仅编码自己两个影响牌槽位的存活状态与角色 one-hot，保证槽位 0/1 置换等变）；
  - `4: HistoryEvent`（`0..5` 个，逆序公开事件流并经 `RelationBias` 链接到参与者与角色）。
- **等变性与关系偏置**：`train.json` 启用 `attention: "transformer"`、`RelationBias`（`relation_key_column = 74`, `relation_link_column = 75..79`, `relation_max_id = 16`）与 **`anchor_embedding: false`**（7 个等变指针头路由 `Coup/Assassinate/Steal` 目标座位及 `RevealSlot0/1` / `LoseSlot0/1`），从结构上消除 3P/4P 目标座位盲区与双槽位顺序偏差。
