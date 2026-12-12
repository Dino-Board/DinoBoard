# Ticket to Ride（铁路环游：基础版）— AI 接入文档

## 概览

- **game_id**：`tickettoride`
- **版本与规则**：北美基础版（USA Base，36 城市、100 条基础线路 / 2 人局 90 条可区分线路、110 张车厢卡、30 张基础目标卡、最长连续路径 +10 分奖），并严格应用 **BGA 回合顺序规则（在全员选完初始目标卡之后再随机决定先手）**。
- **玩家数**：2 人（`kNumPlayers = 2`，严格执行 2 人局双线互斥封锁规则）
- **动作空间**：`158`（所有 158 个动作均与语义 Token 指针头 1-to-1 绑定）
- **最大步数**：`max_game_plies = 360`
- **隐藏信息**：有（`capabilities: ["hidden_info", "snapshot", "tracker"]`，`framework_whitelist: true`）
  - `pending_commits[2]`、`hand_counts[2][9]`、`offered_tickets[2][3]`、`player_tickets[2][30]`：`owner_only_first_axis`（终局时 `player_tickets` 公开）
  - `train_deck[110]`、`ticket_deck[30]`：`all_hidden`
- **网络与信念**：
  - 主网络：图稀疏 Token Transformer（`d_model=192, num_layers=6, num_heads=6, ffn_dim=384, attention="fused", value_pool="type_pool", token_dim=48`），带 `RelationBias`（`Route ↔ City`、`Route ↔ Color`、`Ticket ↔ City`）、`score_head` 与 3 项分项得分辅助头（`route_vp`, `ticket_vp`, `longest_bonus_vp`）。
  - 信念网络：自回归残差 MLP（`belief.json`: `type="autoregressive"`, `448` 维特征 → `30` 张目标卡 logits，`sequence_nll` 损失），用于在 ISMCTS 根节点推断对手隐藏目标卡集合；车厢卡则结合公开明牌追踪下界 `min_known_hand[opp][9]` 做精确受约束采样。

---

## BGA 后定回合顺序规则说明

1. 开局发给双方各 4 张车厢卡、各 3 张候选初始目标卡，并翻开 5 张面朝上车厢卡（若出现 ≥3 张彩色机车卡，全部弃掉重翻 5 张）。
2. 进入 `phase = 0`（`kPhaseInitTickets`），此时 `first_player = -1`（未决定），采用同时秘密提交机制（`acts_mask = [1, 1]`，`pending_commits` 为 `owner_only`）：
   - 玩家 0 提交保留掩码（`3/5/6/7`，保留 2 或 3 张）时，`public_action` 广播为 `kHiddenCommitAction (158)`，对手既看不到玩家 0 选了什么，也不知道谁先手。
   - 玩家 1 提交后触发 **Seal**：双方保留的目标卡生效、舍弃的目标卡放回牌堆底，随后由 RNG 等概率随机决定 `first_player ∈ {0, 1}`，并切入 `phase = 1`（`kPhaseMainTurn`）由 `first_player` 开始第一回合。

---

## 2 人局线路与双线映射说明

- 原版北美地图有 100 条基础线路（56 单线 + 10 对双灰线 + 12 对异色双线）。
- 2 人局中双线互斥（占任一条后另一条永久封闭）。10 对双灰线的两条完全同构，引擎将其合并为 10 条规范灰线（`is_double_gray = true`）；12 对异色双线保留全部 24 条并互设 `twin_route`，占领其中一条时另一条自动不可再占。
- 合计 `56 + 10 + 24 = 90` 条 2P 可区分线路（ID `0..89`，按起点/终点字母序及颜色排序，详见 `games/tickettoride/ttr_data.cpp`）。对接 BGA 等外部平台时，双灰线任一轨道均映射到同一规范 ID。

---

## 动作编码（`0..157`）

| 动作 ID 范围 | 类型（`describe_ttr`） | 说明 |
| --- | --- | --- |
| `0..8` | `draw_face_up` | 拿取面朝上指定颜色车厢卡：`0=pink, 1=white, 2=blue, 3=yellow, 4=orange, 5=black, 6=red, 7=green, 8=wild`（`kPhaseDrawSecond` 下禁用 `8=wild`） |
| `9` | `draw_blind` | 从车厢牌堆顶盲摸 1 张（牌堆空时自动洗弃牌堆） |
| `10` | `draw_tickets` | 从目标卡牌堆顶摸取 `min(3, ticket_deck_size)` 张目标卡 |
| `11..100` | `claim_route` | 占领线路 `r = action - 11`（`0..89`）；若只有 1 种合法支付方式则一步直接完成，否则进入 `kPhaseChoosePayment` |
| `101..148` | `pay_color_wild` | 为 `pending_route` 选择支付组合：`color = (action - 101) // 6`（`0..7`），`wilds = (action - 101) % 6`（`0..5`），使用 `length - wilds` 张 `color` 与 `wilds` 张 `wild` |
| `149` | `pay_all_wild` | 纯万能机车卡支付（使用 `length` 张 `wild`） |
| `150..156` | `keep_tickets` | 保留候选目标卡子集，掩码 `mask = (action - 150) + 1`（`1..7`，bit `i` 对应升序排列的 `offered_tickets[me][i]`；初始阶段仅 `3, 5, 6, 7` 合法） |
| `157` | `pass` | 仅在无牌可摸、无目标卡可摸且无路可修的极端退化局面下合法 |

> 外部广播时，`kPhaseInitTickets` 与 `kPhaseKeepTickets` 的动作经 `public_action` 掩码为 `158`（`kHiddenCommitAction`），避免泄露秘密选卡位。

---

## 状态机阶段（`phase: 0..4`）

| `phase` | 枚举名 | 合法动作分段 | 说明 |
| ---: | --- | --- | --- |
| `0` | `kPhaseInitTickets` | `152, 154, 155, 156`（mask `3,5,6,7`） | 开局同时秘密选初始目标卡（保留 ≥2 张），全员提交后随机定先手 |
| `1` | `kPhaseMainTurn` | `0..8`, `9`, `10`, `11..100`, (`157`) | 主回合：摸车厢卡 / 摸目标卡 / 占领线路 |
| `2` | `kPhaseDrawSecond` | `0..7`, `9` | 摸第 2 张车厢卡（禁拿面朝上 Wild） |
| `3` | `kPhaseChoosePayment` | `101..149` | 多支付方案时选择 `(color, wilds)` 或 `pay_all_wild` |
| `4` | `kPhaseKeepTickets` | `150..156` | 局中摸目标卡后选择保留（至少 1 张），未保留的放回目标卡牌堆底 |

---

## 公开快照字段与可见性边界

- **`all_public`**：`current_player`, `winner`, `terminal`, `ply`, `phase`, `first_player`, `acts_mask[2]`, `pending_route`, `pending_ticket_count`, `final_turns_left`, `consecutive_passes`, `route_owner[90]`, `face_up_counts[9]`, `discard_counts[9]`, `train_deck_size`, `ticket_deck_size`, `trains_left[2]`, `route_vp[2]`, `final_vp[2]`, `ticket_vp[2]`, `longest_bonus_vp[2]`, `hand_count[2]`, `ticket_count[2]`。
- **`owner_only_first_axis`**：`pending_commits[2]`, `hand_counts[2][9]`, `offered_tickets[2][3]`, `player_tickets[2][30]`（终局时 `player_tickets` 翻开公开）。
- **`all_hidden`**：`train_deck[110]`, `ticket_deck[30]`。

---

## 公开事件协议（`extract_events_ttr`）

所有事件均视角无关（perspective-invariant）：
- `faceup_draw`: `{"actor": int, "color": int}` — 玩家明拿展示区某色牌，`tracker.min_known_hand[actor][color] += 1`。
- `blind_draw`: `{"actor": int}` — 玩家从牌堆顶盲摸 1 张。
- `route_claimed`: `{"actor": int, "route": int, "pay_color": int, "color_cards": int, "wilds": int}` — 玩家修路并亮明打出车厢卡，`tracker.min_known_hand` 按打出张数扣减并截断于 0。
- `tickets_drawn`: `{"actor": int, "count": int}` — 玩家局中摸目标卡。

---

## 外部状态加载（差分测试接口）

`GameSession.load_external_state(spec)` 支持精确发牌与先手注入：
```text
setup <110 train_deck bottom->top> <30 ticket_deck bottom->top> <forced_first_player> <reshuffle_seed>
```
其中 `forced_first_player` 为 `-1` 时由 RNG 决定先手，为 `0` 或 `1` 时用于确定性差分对拍。
