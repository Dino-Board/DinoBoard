# 7 Wonders Duel（七大奇迹：对决 — 基础 + 万神殿 + 议会双扩）— AI 接入文档

## 概览

- **game_id**：`sevenwondersduel`
- **玩家数**：2 人（`kPlayers = 2`，含基础版 + Pantheon 万神殿 + Agora 议会双扩，共 `kMaterialCount = 183` 件物理素材：91 张时代/行会/神庙/参议员建筑、16 张奇迹、13 枚进展标记、20 枚法令、16 张阴谋、15 位神祇、8 枚神话标记、4 枚供奉标记）
- **胜负机制**：支持 4 种官方胜利条件（军事压制 `Military`、科技压制 `Scientific`、议会政治压制 `Political`、第三时代结束和平计分 `Civilian`）
- **动作空间**：`542`（`0..541`，将 4,512 个 BGA 规范核心动作按指针语义分解为无前缀冲突的原子序列；`kHidden = 541` 为永不合法的公开动作占位符）
- **最大步数**：`max_game_plies = 220`（实测对局均值约 123–126 原子步）
- **隐藏信息**：有（`capabilities: ["hidden_info", "snapshot", "tracker"]`，`framework_whitelist: true`）
  - 包括：未翻开的时代金字塔暗牌、神话/万神殿暗置神祇牌堆、待抽阴谋牌堆、双方秘密持有的阴谋牌与已暗置的未触发阴谋
- **网络与信念**：
  - 主网络：变长 Token Transformer + RelationBias（`SevenWondersDuelTokenEncoder`，80 维 8 字节对齐，`d_model=192, num_layers=6, num_heads=6, ffn_dim=384, attention="fused", value_pool="type_pool", relative_position_radius=6, anchor_embedding=false`），配 `score_head` + 10 项分项得分头（`score_breakdown_head`）
  - 信念网络：自回归残差 MLP（`belief.json`: `type="autoregressive"`, `192` 维特征 → `16` 张阴谋牌 logits，`sequence_nll` 损失）

---

## 动作编码（`0..541`）

| 动作 ID 范围 | 常量名 | 数量 | 语义说明 |
| --- | --- | ---: | --- |
| `0..182` | `kEntityBase` | 183 | 主实体指针（head 0）：建造建筑、选奇迹、选进展标记、选法令、选神祇、召唤神祇、选阴谋牌、选择目标卡牌等 |
| `183..273` | `kDiscardBase` | 91 | 弃掉金字塔建筑换取金币（`DiscardBuilding`，head 1） |
| `274..364` | `kWonderMatBase` | 91 | 以金字塔建筑作为祭品建造奇迹的第 1 步（`ConstructWonder`，head 2，随后紧接奇迹 `0..182`） |
| `365..455` | `kConspMatBase` | 91 | 以金字塔建筑暗置准备阴谋的第 1 步（`PrepareConspiracy`，head 3，随后紧接阴谋 `0..182`） |
| `456..457` | `kStartPlayerBase` | 2 | 选择下一时代先手玩家（`0..1`） |
| `458..463` | `kChamberBase` | 6 | 议会 6 个议室主指针（放置/移除影响力、放置法令等，head 0 on `Chamber`） |
| `464..469` | `kChamberAltBase` | 6 | 议会 6 个议室副指针（移动影响力源议室 / 移动法令目标议室，head 1 on `Chamber`） |
| `470..475` | `kPantheonSlotBase` | 6 | 万神殿 6 个神龛位置（`1..6`，head 0 on `PantheonSlot`） |
| `476..494` | `kMinervaBase` | 19 | 放置密涅瓦（Minerva）军事阻挡标记（`-9..+9`） |
| `495..519` | `kAgePosBase` | 25 | 弃置指定时代金字塔槽位牌（`0..24`） |
| `520..523` | `kMilTokenBase` | 4 | 选择军事惩罚标记（`1..4`） |
| `524..528` | `kDivDeckBase` | 5 | 选择神话/神祇牌堆（`1..5`） |
| `529..530` | `kRemnantBase` | 2 | 选择密谋后剩余阴谋牌放回牌堆顶/底（`0..1`） |
| `531..536` | `kPaymentBase` | 6 | 内部多方案资源支付选择（如阿努比斯/特惠资源折扣路径，`0..5`） |
| `537` | `kConfirm` | 1 | 确认 / 完成 / 跳过可选子动作（head 0 on `Global`） |
| `538` | `kConspiratorPlace` | 1 | 阴谋家参议员二选一：放置影响力（head 1 on `Global`） |
| `539` | `kConspire` | 1 | 阴谋家参议员二选一：发动密谋摸取阴谋牌（head 2 on `Global`） |
| `540` | `kReserved` | 1 | 预留位 |
| `541` | `kHidden` | 1 | 永不合法的公开动作占位符（私密选神祇、密谋挑阴谋牌、选放回位置等在 `public_action()` 中投影至此，防止信息泄漏） |

---

## 多步复合动作与可见性边界

### 多步复合动作分解

规则内核包含 47 个状态节点与 4,512 个规范动作，前端封装层通过 `prefix`（最长 `kMaxPrefix = 6`）将多参动作拆解为前缀无歧义的原子序列，例如：

- **建造奇迹**：`[kWonderMatBase + building_id, wonder_material_id, (optional payment_plan)]`
- **暗置准备阴谋**：`[kConspMatBase + building_id, conspiracy_material_id]`
- **神祇/议会连锁**：如移动影响力 `[kChamberAltBase + src, kChamberBase + dst]`、放置神话神祇 `[divinity_material_id, kPantheonSlotBase + slot]`

单步仅暴露当前前缀下的合法原子，最大合法分支数由 132 降至 42；私密子步骤（如暗抽神祇选 1 张、密谋 2 选 1、暗置阴谋指定牌）在 `public_action()` 中统一掩码为 `kHidden (541)`。

### 可见性声明与公开快照（`serialize_swd`）

- **`VisibilitySchema`**：
  - `kFieldPublic`（`all_public`）：编码全部公开轨道、经济、议会影响力、已建建筑/奇迹/进展/法令、万神殿显露神祇及非公开槽位的匿名占位元数据
  - `kFieldPrivate`（`owner_only_first_axis({2, 183})`）：按座位隔离每名玩家可见的私密素材（手牌阴谋、已准备暗置阴谋、神话待选神祇等）
- **公开快照字段（`serialize_swd`）**：
  - `current_player`, `is_terminal`, `winner`, `num_players`, `age`, `conflict_position`, `game_start_player`, `terminal_reason`
  - `coins`（双方金币）、`scores`（双方实时和平得分）、`senate_influence_p0` / `senate_influence_p1`（6 议室影响力分布）、`prefix`（当前未完结复合动作前缀名）
- **10 项分项得分（`extract_score_breakdown`）**：
  - 按 BGA 官方计分类别每席 10 项：`[blue, green, yellow, purple, grand_temple, divinity, wonder, progress, coin, military_senate]`
- **终局统计指标（`extract_episode_stats`）**：
  - `score_p0`, `score_p1`, `score_margin_abs`, `final_age`, `win_military`, `win_scientific`, `win_political`, `win_civilian`, `wonders_built`

---

## Token 编码与信念网络

### `SevenWondersDuelTokenEncoder`（80 维，11 类 Token，198 个 Anchor，2D 金字塔位置编码）

- **表头（7 维）**：`[valid, entity_id(0..183), anchor_id(0..198), token_type(0..10), has_pos, pos_col, pos_row]`（金字塔牌填充真实 `(col, row)` 坐标，配合 `relative_position_radius=6`）
- **11 类 Token**：`Global` (0)、`Decision` (1)、`Player` (2)、`Chamber` (3)、`PantheonSlot` (4)、`DraftCard` (5)、`Wonder` (6)、`Progress` (7)、`Divinity` (8)、`Conspiracy` (9)、`BuiltCard` (10)
- **特征（69 维）+ RelationBias（1 `rel_key` + 3 `rel_link`，`kRelMaxId = 107`）**：
  - 4 类语义关系边：连锁免费建链（`1..91`）、议会 6 议室控制与参议员/法令关联（`92..97`）、万神殿 5 神系与供奉/大殿协同（`98..102`）、5 种棕/灰基础资源供给与建筑需求耦合（`103..107`）
  - 军事冲突条与密涅瓦符号统一按 `game_start_player` 相对视角定向
- **指针头（4 头，198 个 Anchor）**：
  - `Global` (`0`)：`Confirm (537)`、`ConspiratorPlace (538)`、`Conspire (539)`
  - `Material` (`1..183`)：head 0 主实体（`0..182`）、head 1 弃牌（`183..273`）、head 2 造奇迹（`274..364`）、head 3 备阴谋（`365..455`）
  - `Chamber` (`184..189`)：head 0 主议室（`458..463`）、head 1 副议室（`464..469`）
  - `PantheonSlot` (`190..195`)：head 0 万神殿神龛（`470..475`）
  - `Player` (`196..197`)：head 0 座位等变选下一时代先手（`456..457`）

### 自回归信念追踪（`SevenWondersDuelBeliefTracker`）

- `SevenWondersDuelBeliefFeatureExtractor` 提取 `192` 维公开对局与行为历史特征（含法令控制权、各席密谋/准备/跳过发动阴谋回合数、牌顶复摸行为、实时 10 项分项得分与科技符号摘要），输出 `16` 张阴谋牌 logits（`sequence_layout = {16, 1}`）。
- `prepare_for_root` 通过 `belief_sequence::sample` 生成 `kBeliefSamples = 128` 份满足已知公开/私密约束的对手阴谋 determinization；`randomize_unseen` 在保持槽位可见性、金字塔牌背与牌堆容量一致性的前提下重采样全部未见隐藏实体。

---

## 训练配置与内置启发式

- **内置启发式（`rule_v1`）**：`SevenWondersDuelRuleHeuristic` 封装基于核心规则的 1 步前瞻估值（支持即时胜负判断、1-ply 防对手绝杀、额外回合奖励与按时代缩放的和平分差），在交换先后手测试中对 `random` 胜率 `100%`。
- **配置文件（`games/sevenwondersduel/config/`）**：
  - `train.json`：AlphaZero + KataGo 防过拟合方案（`playout_cap` 192/48、`opening_exploration`、`midgame_start`、`score_head` + 10 项 `score_breakdown_head`、`ema 0.99`、`opponent_pool`、`rule_v1` 轻度前 60 步线性退火引导、FP16 紧凑回放池、`muon` 优化器）
  - `train_klent.json`：KLENT + CPO（4 follower）+ Muon 无搜索强化学习方案
  - `belief.json`：自回归阴谋信念网络配置（`[256, 256, 256, 256]` 残差主干 + `[128, 128]` 预测头）
  - `mcts.json` / `game.json` / `heuristic.json` / `web.json`
