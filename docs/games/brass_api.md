# Brass: Birmingham（工业革命：伯明翰）— AI 接入文档

## 概览

- **game_id**：`brass`
- **玩家数**：2 人（`kNumPlayers = 2`，严格按 2 人局规则与牌堆配置）
- **动作空间**：`128`（采用多步原子分解动作机，所有 128 个动作均与语义 token 指针头 1-to-1 绑定）
- **最大步数**：`max_game_plies = 500`（运河时代 10 轮 + 铁路时代 10 轮，运河第 1 轮每人 1 动作，其余每轮 2 动作）
- **隐藏信息**：有（`capabilities: ["hidden_info", "snapshot", "tracker"]`，`framework_whitelist: true`）
  - `hand_cards[2][40]`：`owner_only_first_axis`（各玩家仅见自己手牌；百搭牌数量 `wild_loc_in_hand` / `wild_ind_in_hand` 通过侦察动作公开）
  - `deck[40]`、`face_down_discard[2]`：`all_hidden`（牌堆顺序与运河时代初始 2 张暗弃牌对所有玩家隐藏）
- **网络与信念**：
  - 主网络：图稀疏 Token Transformer（`d_model=192, num_layers=6, num_heads=6, ffn_dim=384, attention="fused", value_pool="type_pool"`），带 `score_head` 与 5 项分项得分辅助头（`score_breakdown_head`）
  - 信念网络：自回归残差 MLP（`belief.json`: `type="autoregressive"`, `530` 维公开+历史特征 → `40` 维卡牌 logits，`sequence_nll` 损失），用于 ISMCTS 根节点采样对手手牌与剩余牌堆

---

## 动作编码（`0..127`）

每个完整 Brass 回合动作被拆解为若干步原子决策（由 `phase` 决定当前合法分段）：

| 动作 ID 范围 | 类型（`describe_brass`） | 说明 |
| --- | --- | --- |
| `0..6` | `action` | 顶层动作：`0=build`, `1=network`, `2=develop`, `3=sell`, `4=loan`, `5=scout`, `6=pass` |
| `7..26` | `card` | 选牌种类（`card_kind = action - 7`，共 20 种）：`0..13` 地点牌（Stafford, Burton-on-Trent, Cannock, Tamworth, Walsall, Coalbrookdale, Dudley, Kidderminster, Wolverhampton, Worcester, Birmingham, Coventry, Nuneaton, Redditch）、`14..17` 工业牌（Iron Works, Coal Mine, Pottery, Brewery）、`18=wild_location`、`19=wild_industry` |
| `27..75` | `slot` | 选版图建造格（`slot = action - 27`，共 49 个建造位，覆盖 20 个城镇 + 2 个农场酿酒厂） |
| `76..81` | `industry` | 选工业类型（`ind = action - 76`）：`0=coal_mine`, `1=iron_works`, `2=brewery`, `3=cotton_mill`, `4=manufacturer`, `5=pottery` |
| `82..120` | `link` | 选连接路线（`link = action - 82`，共 39 条运河/铁路连接） |
| `121..125` | `merchant` | 选 2 人局活跃商人槽位（`mslot = action - 121`，共 5 格：Shrewsbury×1, Gloucester×2, Oxford×2） |
| `126` | `use_merchant_beer` | 售卖结算时消耗商人啤酒 |
| `127` | `done` | 结束可选多步子流程（如铁路双连第 2 条、研发第 2 块、继续售卖等） |

---

## 多步原子决策状态机（`phase: 0..16`）

| `phase` | 枚举名 | 合法动作分段 | 说明 |
| ---: | --- | --- | --- |
| `0` | `kPhaseChooseAction` | `0..6` | 选择本动作的顶层操作 |
| `1` | `kPhaseBuildPickCard` | `7..26` | Build：选择打出的手牌种类 |
| `2` | `kPhaseBuildPickSlot` | `27..75` | Build：选择版图建造格 |
| `3` | `kPhaseBuildPickIndustry` | `76..81` | Build：双工业空位上选择具体工业 |
| `4` | `kPhaseNetworkPickLink1` | `82..120` | Network：选择第 1 条路线 |
| `5` | `kPhaseNetworkPickLink2` | `82..120`, `127` | Network（铁路时代）：选第 2 条路线或 `done` |
| `6` | `kPhaseDevelopPick1` | `76..81` | Develop：选第 1 个研发工业 |
| `7` | `kPhaseDevelopPick2` | `76..81`, `127` | Develop：选第 2 个研发工业或 `done` |
| `8` | `kPhaseSellPickTile` | `27..75`, `127` | Sell：选可售工业格（已售 ≥1 块后可选 `done`） |
| `9` | `kPhaseSellPickMerchant` | `121..125` | Sell：选目标商人槽位 |
| `10` | `kPhaseScoutPickCard` | `7..26` | Scout：按非递减 `card_kind` 顺序选择 3 张弃牌 |
| `11` | `kPhaseDiscardFuelCard` | `7..26` | Network / Develop / Sell / Loan / Pass：选择弃掉的燃料牌 |
| `12` | `kPhasePickCoalSource` | `27..75` | 等距煤矿消歧：选择消耗哪座煤矿 |
| `13` | `kPhasePickIronSource` | `27..75` | 多座未翻面铁厂时选择消耗哪座铁厂 |
| `14` | `kPhasePickBeerSource` | `27..75`, `126` | 选择啤酒来源（酿酒厂格位或商人啤酒 `126`） |
| `15` | `kPhaseMerchantFreeDev` | `76..81` | Gloucester 商人啤酒奖励：免费研发 1 次 |
| `16` | `kPhaseShortfallSell` | `27..75` | 负收入资金不足：选择卖掉自己的工业板块（原价 ≥2）折半抵债 |

---

## 公开快照与可见性边界

`BrassState::schema()` 将所有状态字段分为三类：

- **`all_public`**：`era`, `round`, `turn_order`, `turn_pos`, `actions_left`, `current_player`, `terminal`, `winner`, `ply`、所有 `phase / resume_kind / pending_*` 子状态字段、双方 `money / spent / income_space / vp / links_left / hand_count / wild_loc_in_hand / wild_ind_in_hand / mat_counts`、5 项分项得分（`score_canal_link`, `score_canal_ind`, `score_rail_link`, `score_rail_ind`, `score_merchant_vp`, `score_debt_penalty`）、49 个建造位、39 条路线、5 个商人槽位、煤/铁市场、百搭牌池、`deck_size`、`has_face_down_discard`、`public_discard[40]`。
- **`owner_only_first_axis`**：`hand_cards[2][40]`（每个视角只读自己的 40 位手牌向量，对手手牌在 masked state 中为 placeholder）。
- **`all_hidden`**：`deck[40]`、`face_down_discard[2]`（永不进入视角哈希、快照或特征编码）。

---

## 公开事件与自回归信念追踪

`extract_events_brass` 纯粹从公开状态差分产出 4 类事件供 `BrassBeliefTracker` 更新时代记忆（`EraMemory`）：

| 事件 `kind` | 触发时机 | 关键载荷字段 | 用途 |
| --- | --- | --- | --- |
| `era_changed` | 运河时代切换至铁路时代 | `era` | 重置当前时代牌堆与行为记忆 |
| `card_action` | 任意玩家公开打出/弃置卡牌 | `actor`, `era`, `round`, `action_kind`, `card_kind`, `money_before`, `target_loc`, `target_ind`, `in_network`, `open_towns_mask` | 记录燃料弃牌、建造出牌、侦察弃牌、错失建造机会与近 24 步动作历史 |
| `tile_built` | 版图上建成/升级工业板块 | `actor`, `town`, `industry`, `in_network` | 记录网外建厂等手牌线索 |
| `link_built` | 放置运河/铁路路线 | `actor`, `link` | 记录连通后却未建造的城镇线索 |

- **信念特征与推理**：`BrassBeliefFeatureExtractor` 提取 `530` 维特征（40 位己方手牌 + 40 位公开弃牌 + 20×6 牌种统计 + 22×4 城镇线索 + 6×5 工业线索 + 24×8 动作历史 + 20 维全局标量），由自回归信念网络按序列逐张预测剩余未知牌中对手手牌分布（`40` 维 logits），在 `prepare_for_root` 中预先采样 `128` 份（`kBeliefSamples = 128`）合法 determinization 供 ISMCTS 复用。

---

## Token 编码与训练配置

### `BrassTokenEncoder`（图稀疏关系编码）

- **Token 维度**：`kTokenDim = 48`（4 维表头 `[valid, entity_id, anchor_id(1-based), token_type]` + 40 维特征 + 1 维 `rel_key` + 3 维 `rel_link`，`kRelMaxId = 34`）
- **8 种 Token 类型**（前 3 类为 Star-Global Hub，`global_token_types = 3`）：
  - `0: Global` (1) — 绑定顶层动作 `0..6`、`use_merchant_beer (126)`、`done (127)`（9 个指针头）
  - `1: Player` (2) — 己方在前、对手在后
  - `2: IndustryTrack` (6) — 绑定选工业 `76..81`
  - `3: Location` (27) — 20 城镇 + 2 农场酿酒厂 + 5 商人地点
  - `4: MerchantSlot` (5) — 绑定选商人 `121..125`
  - `5: BoardSlot` (49) — 绑定选建造格 `27..75`
  - `6: Link` (32..38) — 当前时代/已拥有路线，绑定选路线 `82..120`
  - `7: HandCard` (0..8) — 己方当前手牌去重牌种，绑定选牌 `7..26`

### 默认训练与搜索配置（`games/brass/config/train.json`）

- 网络：`token_transformer`（`d192, 6 layers, 6 heads, ffn 384, attention="fused", value_pool="type_pool"`）
- 辅助头：`score_head`（`weight=0.5, scale=40.0`）+ 5 项 `score_breakdown_head`（运河路线、运河工业、铁路路线、铁路工业、商人分减负债罚分，`weight=0.25, scale=30.0`）
- 自弈搜索：Gumbel AlphaZero（`M=16, c_visit=50.0, c_scale=0.25, rescale=false, world_cap=16`）+ Playout Cap（`192 / 48, p=0.25`）+ FP16 推理 + `rule_v1` 前期启发式引导

---

## 外部状态注入与差分测试

`load_brass_external` 支持两条外部状态命令，用于与参考实现（BrassBot）做逐局精确差分测试（见 `tests/brass/diff_test_brass.py`）：

- `setup <40 deck card ids> <5 merchant kinds> <2 turn_order> <reshuffle_seed>`：注入精确开局牌堆顺序、商人板块与先后手。
- `rail_deck <40 card ids>`：在运河→铁路换代后注入精确的铁路时代重洗牌堆与发牌顺序。
