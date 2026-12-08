# The Castles of Burgundy（勃艮第城堡）— AI 接入文档

## 概览

- **game_id**：`burgundy`
- **玩家数**：2 人（`kNumPlayers = 2`，严格按 2 人局规则与板块数量配置）
- **动作空间**：`135`（`0..134`，含两枚行动骰操作、黑市/银币购买、3 槽仓库弃置、船舶选库与嵌套奖励效果结算）
- **最大步数**：`max_game_plies = 450`（5 阶段 A–E × 每阶段 5 轮）
- **版图支持**：支持 10 张官方公国版图（`board_id: 0..9`，支持双方同板或异板 `player_board_id[2]`）
- **隐藏信息**：无玩家私有隐藏信息（`capabilities: ["snapshot"]`，`framework_whitelist: true`）。随机性全部来自公开可推导的摸袋剩余计数（`regular_bag`、`black_bag`、`goods_bag`）与每轮掷骰，严格遵循无隐藏牌序的即时抽样模型（`bag-draw.md`），无需 belief tracker。
- **网络与辅助头**：
  - **V2 默认主网络**：全连接六角图 Token Transformer（`BurgundyTokenEncoder`，80 维 8 字节对齐 FP16 友好，`d_model=192, num_layers=6, num_heads=6, ffn_dim=384, attention="fused", value_pool="type_pool", anchor_embedding=false, relative_position_radius=6`），配 `score_head` + 6 项分项得分头（`score_breakdown_head`）与样本对称增强（`symmetry_augmentation: true`）
  - **V1 教师模型**：`BurgundyTokenEncoderV1`（56 维图稀疏编码），仓库附带已训练教师权重 `games/burgundy/model/burgundy_v1_teacher.onnx`（可通过 `heuristic.json` 中的 `v1_teacher_mcts` 用于轻度启发式引导与评测基线）

---

## 动作编码（`0..134`）

| 动作 ID 范围 | 常量名 | 数量 | 说明 |
| --- | --- | ---: | --- |
| `0..11` | `kActTakeD0Base` | 12 | 使用第 0 枚骰子从 6 个编号仓库（每库 2 槽）拿取板块（`slot = action`） |
| `12..23` | `kActTakeD1Base` | 12 | 使用第 1 枚骰子从编号仓库拿取板块（`slot = action - 12`） |
| `24..29` | `kActSellD0Base` | 6 | 使用第 0 枚骰子卖出指定颜色货物（`color = action - 24`） |
| `30..35` | `kActSellD1Base` | 6 | 使用第 1 枚骰子卖出指定颜色货物（`color = action - 30`） |
| `36` | `kActWorkersD0` | 1 | 使用第 0 枚骰子换取 2 名工人 |
| `37` | `kActWorkersD1` | 1 | 使用第 1 枚骰子换取 2 名工人 |
| `38..40` | `kActPlaceSlotD0Base` | 3 | 选择仓库槽位 `0..2` 准备用第 0 枚骰子放置到公国 |
| `41..43` | `kActPlaceSlotD1Base` | 3 | 选择仓库槽位 `0..2` 准备用第 1 枚骰子放置到公国 |
| `44..80` | `kActPlaceHexBase` | 37 | 将选定板块放置到公国 37 格之一（`hex = action - 44`），亦用于开局选起始城堡 |
| `81..84` | `kActBuyBlackSilverBase` | 4 | 花费 2 银币购买黑市板块（`slot = action - 81`） |
| `85..96` | `kActBuyDepotSilverBase` | 12 | 凭知识 #6 花费 2 银币从编号仓库购买板块（`slot = action - 85`） |
| `97..112` | `kActBuyAnyWorkersBase` | 16 | 特殊买入或工人调整购买槽位（编号库 12 + 黑市 4） |
| `113..115` | `kActDiscardStorageBase` | 3 | 仓库满 3 格时弃置槽位 `0..2` 为新板块腾位 |
| `116..121` | `kActShipDepotBase` | 6 | 船舶效果：选择单个编号仓库（`depot = action - 116`）拿取全部货物 |
| `122..127` | `kActShipPairBase` | 6 | 知识 #5 船舶效果：选择相邻一对编号仓库拿取货物 |
| `128..133` | `kActShipKeepColorBase` | 6 | 货物槽位不足时选择保留/装入某颜色货物 |
| `134` | `kActSkipOrEnd` | 1 | 跳过可选子奖励效果或结束当前自由行动 |

---

## 嵌套待处理效果栈（`PendingKind`, 容量 `kPendingCap = 8`）

由于放置城堡 / 市政厅 / 船舶 / 市场 / 木匠 / 教堂 / 仓库会连续触发二次放置、拿取或卖货，状态机维护深度上限为 8 的 `pending` 栈：

| `PendingKind` | 枚举名 | 说明 |
| ---: | --- | --- |
| `0` | `kPendNone` | 正常回合主决策 |
| `1` | `kPendPlaceHex` | 已选仓库槽位 `param0` 与用骰模式 `param1`（`0=d0, 1=d1, 2=free/townhall`），选择目标公国六角格 `44..80` |
| `2` | `kPendDiscardForTile` | 仓库已满 3 格，选择弃置槽位 `113..115` 以收入 `param0` 新板块 |
| `3` | `kPendTownHall` | 市政厅奖励：选仓库槽位免费放置，或 `134` 跳过 |
| `4` | `kPendWarehouse` | 仓库建筑奖励：选货物颜色免费卖出，或 `134` 跳过 |
| `5` | `kPendBldTake` | 市场/木匠/教堂奖励：从符合颜色掩码 `param0` 的编号仓库免费拿取 1 块，或 `134` 跳过 |
| `6` | `kPendShipDepot` | 船舶奖励：选择仓库（或知识 #5 相邻对）拿取货物 |
| `7` | `kPendShipKeepColor` | 船舶拿货超出 3 色上限时选择装入哪种颜色货物 |
| `8` | `kPendChooseStartCastle` | 开局阶段选择起始城堡位置（支持全板随机开局） |

---

## 公开快照与 6 项分项得分

`serialize_burgundy` 输出完整公开快照字段：

- **局势与回合**：`board_id`, `board_number`, `player_board_id`, `current_player`, `is_terminal`, `winner`, `num_players`, `phase` (`0..4`), `round` (`0..4`), `turn_in_round`, `white_die`, `round_order`, `free_actions`, `bought_this_turn`, `pending_len`, `pending_kind`, `pending_param0`, `pending_param1`
- **中央版图与袋内余量**：`depot_tiles[12]`, `black_tiles[4]`, `depot_goods[6][6]`, `phase_round_goods[5]`, `color_bonus_claimed[6]`, `regular_bag`, `black_bag`, `goods_bag`
- **双方玩家状态**：`scores`, `duchy[37]`, `storage[3]`, `goods[6]`, `sold_goods[6]`, `knowledge_mask`, `silver`, `workers`, `bridge_pos`, `bridge_prio`, `mines_count`, `bonus_tiles_count`
- **6 项分项得分**（终局之和严格等于 `vp`，供 `score_breakdown_head` 监督）：
  0. 区域完成 + 阶段奖励分
  1. 同色全清奖励板块分（5 / 2）
  2. 牧场牲畜放置 + 知识 #7 加成
  3. 卖出货物得分（每块 2 分）
  4. 瞭望塔（+4）+ 终局剩余资源折分（未卖货物 + 银币 + 工人/2）
  5. 终局知识计分（#15–#26）

---

## Token 编码与训练配置

### `BurgundyTokenEncoder`（V2，80 维）

- **表头（7 维）**：`[valid, entity_id, anchor_id(1-based), token_type, grp, q, r]`，其中所有 74 个己方/敌方公国六角格统一设置 `entity_id = 0` 且 `anchor_embedding = false`，以 2D 轴向相对位置偏置（`relative_position_radius = 6`）实现 100% 跨版图泛化。
- **特征（69 维）+ 关系偏置（1 `rel_key` + 3 `rel_link`，`kRelMaxId = 64`）**：
  - 完整编码 26 张知识牌 #1–#26 身份、8 种建筑计数、4 种动物头数、6 项分项得分、仓库 3 槽位即时合法性/工人消耗/即时收益预览、区域建筑位掩码与对手抢牌威胁。
  - RelationBias 连接骰点/仓库（`1..6`）、板块颜色（`7..12`）、己方连通区（`13..36`）与敌方连通区（`37..60`）。
- **配置文件**：
  - `games/burgundy/config/train.json`：单卡 V2 训练配置（PUCT `world_cap=64`, `playout_cap` 192/48, `v1_teacher_mcts` 轻度引导 `hold_steps=10, steps=40`）
  - `games/burgundy/config/train_multigpu.json`：多卡高吞吐训练配置
  - `games/burgundy/config/mcts.json`：默认推理搜索配置（`world_cap=64, c_puct=1.0, fpu_reduction=0.2`；高模拟数无 belief 推理时可将 `world_cap` 调大或设为 `0` 以避免随机骰子方差地板，参见 `docs/experiments/gumbel_worldcap_q_fluctuation/README.md`）
