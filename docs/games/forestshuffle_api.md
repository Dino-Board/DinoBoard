# Forest Shuffle（森森不息：双扩高山 + 林缘）— AI 接入文档

## 概览

- **game_id**：`forestshuffle`
- **玩家数**：2 人（`kNumPlayers = 2`，含基础版 158 张 + 3 张冬季牌 + 高山扩 36 张 + 林缘扩 36 张，共 `kNumCards = 233` 张物理牌、`kNumCardKinds = 160` 种牌模板、`kNumSpecies = 94` 个物种）
- **动作空间**：`682`（`0..681`，所有动作与语义 token 指针头 1-to-1 绑定；`kActHiddenStandIn = 682` 为暗打树苗时的公开占位符，不进入策略头）
- **最大步数**：`max_game_plies = 600`
- **隐藏信息**：有（`capabilities: ["hidden_info", "snapshot", "tracker"]`，`framework_whitelist: true`）
  - 双方手牌与牌堆顺序（含第 3 张冬季牌位置）对视角隔离；对手从空地拿取的已知牌通过公开状态追踪并在可能被暗打为树苗时标记 `hand_maybe_facedown`
- **网络与信念**：
  - 主网络：变长 Token Transformer + RelationBias（`ForestShuffleEncoder`，56 维 8 字节对齐，`d_model=192, num_layers=6, num_heads=6, ffn_dim=384, attention="fused", value_pool="type_pool", anchor_embedding=false`），配 `score_head` + 分项得分头（`score_breakdown_head`）
  - 信念网络：自回归残差 MLP（`belief.json`: `type="autoregressive"`, `840` 维特征 → `233` 维物理牌 logits，`sequence_nll` 损失；冬季牌 `66..68` 固定标为已见不参与对手手牌采样）

---

## 动作编码（`0..681`）

| 动作 ID 范围 | 常量名 | 数量 | 说明 |
| --- | --- | ---: | --- |
| `0` | `kActDrawDeck` | 1 | 从牌堆顶摸牌（主阶段或摸第 2 张牌阶段） |
| `1` | `kActDone` | 1 | 结束当前可选子阶段（浣熊放洞、免费打牌、鼹鼠连打、拿取空地牌等） |
| `2..161` | `kActClearingBase` | 160 | 从空地选择牌模板 `kind = action - 2`（摸牌或特殊技能拿入空地牌） |
| `162..321` | `kActHandSide0Base` | 160 | 打出手牌（单面树/灌木，或双面栖息生物的第 0 侧）；在付款/浣熊阶段亦表示选择支付或放入洞穴的手牌 `kind` |
| `322..481` | `kActHandSide1Base` | 160 | 打出双面栖息生物的第 1 侧（`kind = action - 322`） |
| `482..641` | `kActHandSaplingBase` | 160 | 将手牌 `kind = action - 482` 背面朝上作为树苗打出 |
| `642..681` | `kActPickTreeBase` | 40 | 选择将栖息生物挂载到己方森林的第 `t = action - 642` 棵树/灌木（`kMaxTreesPerPlayer = 40`） |

---

## 多步原子决策状态机（`Phase: 0..8`）

| `phase` | 枚举名 | 说明 |
| ---: | --- | --- |
| `0` | `kPhaseMain` | 回合主决策：摸牌堆、拿空地牌，或从手牌打出树/灌木/栖息生物/树苗 |
| `1` | `kPhaseDrawSecond` | 已摸第 1 张牌且手牌 `< 10`：摸第 2 张牌（牌堆或空地） |
| `2` | `kPhasePickTree` | 已选定栖息生物及半面：选择挂载到哪棵己方树/灌木（`642..681`） |
| `3` | `kPhasePay` | 支付费用牌到空地（按规范非递减 `kind` 顺序去重组合爆炸） |
| `4` | `kPhaseRaccoon` | 浣熊技能：选 `0..hand` 张手牌暗置入洞穴，或 `Done (1)` 摸回等量牌 |
| `5` | `kPhaseFreePlay` | 免费打出 1 张匹配 `pending_free_arg`（标签或幼猪）的牌，或 `Done (1)` |
| `6` | `kPhaseFreePlayAll` | 蚊蚋/蚊子（蝙蝠）或水䶄（树苗）：免费打出任意数量匹配牌，或 `Done (1)` |
| `7` | `kPhaseMole` | 鼹鼠技能：支付费用连续打出任意数量牌（支持嵌套棕熊清场延迟结算），或 `Done (1)` |
| `8` | `kPhaseTakeClearing` | 按 `pending_take_filter`（任意 / 植物灌木树 / 蝙蝠）从空地拿取至多 `pending_take_left` 张牌入手牌或洞穴，或 `Done (1)` |

---

## 公开快照、分项得分与自回归信念网络

### 公开快照关键字段（`serialize_forestshuffle`）

- **全局与队列**：`current_player`, `is_terminal`, `winner`, `num_players`, `turn_number`, `ply`, `phase`, `deck_size`, `winter_revealed`, `clearing_count`, `pending_card_kind`, `pending_side`, `pending_pay_left`, `pending_free_arg`, `pending_take_left`, `pending_take_dest`, `pending_take_filter`
- **区域与计分**：`clearing`（物理牌 ID 列表）、双方 `hand_counts`, `cave_counts`, `tree_counts`, `p{0,1}_trees`（含每棵树 `species`, `faceup_card`, `top/bot/left/right` 挂载生物）、总分 `scores` 与 4 项实时分项得分（`score_tree`, `score_top_bot`, `score_left_right`, `score_cave`）
- **可见性边界**：视角仅能读取己方 `p{self}_hand`；对手未知手牌与牌堆均被 `mask_state` 隔离。

### 自回归信念追踪（`ForestShuffleBeliefTracker`）

- `ForestShuffleBeliefFeatureExtractor` 提取 `840` 维特征（`5 * 160 + 40`），输出 `233` 维物理牌 logits（`sequence_layout = {233, 1}`），冬季牌始终标为已见。
- `prepare_for_root` 批量采样 `kBeliefSamples = 128` 份对手手牌合法 determinization，同时跟踪从空地拿取/牌堆摸牌/暗打树苗次数，并在每步估算下一张摸到冬季牌的概率 `prob_next_winter` 送入编码器 `Belief` token。

---

## Token 编码与训练配置

### `ForestShuffleEncoder`（56 维，7 类 Token）

- **表头（4 维）**：`[valid, entity_id(0..254), anchor_id(1..361), token_type(0..6)]`
- **7 类 Token**：`Global` (0)、`Player` (1)、`Belief` (2)、`HandCard` (3)、`ClearingCard` (4)、`ForestTree` (5)、`ForestDweller` (6)
- **特征（48 维）+ RelationBias（1 `rel_key` + 3 `rel_link`，`kRelMaxId = 24`）**：编码 10 种树种符号、14 种生物标签、物种属性与协同得分；RelationBias 关联树种符号（`1..10`）与主标签（`11..24`）。
- **指针头（3 头）**：
  - `Global` anchor (`0`)：head 0 → `DrawDeck (0)`，head 1 → `Done (1)`
  - `Clearing` anchor (`1 + k`)：head 0 → `TakeClearing (2 + k)`
  - `Hand` anchor (`161 + k`)：head 0 → `Side0/Pay/Racc`，head 1 → `Side1`，head 2 → `Sapling`
  - `OwnTree` anchor (`321 + t`)：head 0 → `PickTree (642 + t)`
- **配置文件**：
  - `games/forestshuffle/config/train.json`（单卡配置：`rule_v1` 轻度引导 `hold_steps=15, steps=60`、`playout_cap` 192/48、PUCT `world_cap=32`）
  - `games/forestshuffle/config/train_multigpu.json`（多卡训练配置）
  - `games/forestshuffle/config/belief.json`（自回归信念网络配置）
