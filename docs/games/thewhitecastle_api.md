# The White Castle（姬路城 / `thewhitecastle`）— AI 接入与配置文档

## 概览与目标 BGA 规则设定

- **game_id**：`thewhitecastle`（`games/thewhitecastle/`）
- **注册变体**：
  - `thewhitecastle` / `thewhitecastle_2p`（2 人局，默认）
  - `thewhitecastle_3p`（3 人局）
  - `thewhitecastle_4p`（4 人局）
- **目标 BGA 规则基线**：
  - **无扩展**：仅基础版（不启用 Matcha 茶道扩展及 Promo 扩展）。
  - **隐藏即时计分**（Instant Scoring Disabled）：对局中隐藏总分汇总，仅保留公开已知组件，终局统一结算。
  - **Restricted 规则**：移除初始资源卡 `#4`（对应 `Seal` 卡背法令 `#2`，`kRestrictedRemovedResourceCardId = 4`）。
  - **人数差异**：
    - **2P**：移除全部 `♦` 标记卡牌（1F 管家 `#1,#3,#6,#8,#11,#14`；2F 外交官 `#1,#9,#12`），普通行动格限放 `1` 颗骰子（禁止叠放），每座桥 `3` 颗骰（`N + 1`）。
    - **3P / 4P**：保留全部卡牌，普通行动格允许叠放至多 `2` 颗骰子（后放者依序覆盖/结算差价），水井（`kSpaceWell`）容量无上限（至多容纳全回合 `15` 颗骰），每座桥 `4` / `5` 颗骰（`N + 1`）。
- **最大步数**：`max_game_plies = 200`（实测 2P 局均约 57 步 / 峰值约 110 步，4P 峰值约 157 步）。
- **动作空间**：`kActionSpace = 256`（活跃动作 ID `0..150`，共 **151 个**动作 ID）。
- **隐藏信息**：`capabilities: ["hidden_info", "snapshot", "tracker"]`，`framework_whitelist: true`。隐藏信息包括：1F 管家暗牌堆、2F 外交官暗牌堆、未翻开 3F 大名卡/未上场组件以及 BGA 残局接管时的未知卡背灯笼旧卡。

---

## 动作编码表（151 个活跃动作 ID：`0..150`）

总动作空间声明为 `256`（对齐编码指针与掩码），其中 `0..150` 为合法活跃动作 ID，`151..255` 恒不合法：

| 动作 ID 范围 | 常量名 | 数量 | 语义说明 |
| :---: | :--- | ---: | :--- |
| `0..4` | `kActDraftPickBase` | 5 | 开局轮选阶段选择第 `k` 对起始卡牌（资源卡 + 行动卡，`0 <= k < N + 1`） |
| `5..7` | `kActGainResourceBase` | 3 | 任意基础资源效果选 1：`5`=食物（Food），`6`=铁（Iron），`7`=珍珠母（Pearl） |
| `8..73` | `kActPlaceDieBase` | 66 | 拿桥端骰并放格：`8 + ((bridge * 2 + end_right) * 11 + space)`（3 桥 × 左/右端 × 11 行动格） |
| `74..76` | `kActChooseMatchingRowBase` | 3 | 放入 1F/2F 城堡骰位后在对应颜色行选择结算格（`row = 0..2`） |
| `77..79` | `kActChooseClanActionBase` | 3 | 城墙外（Outside the Walls）选择氏族主行动：`77`=朝臣，`78`=武士，`79`=园丁 |
| `80..81` | `kActYardOrderLeftFirst` / `RightFirst` | 2 | 5 铁训练场（Yard 0）双板块执行顺序：`80`=先左后右，`81`=先右后左 |
| `82..98` | `kActCourtierMoveBase` | 17 | 朝臣行动：`82`=进入城门（Gate）；`83..98`=16 条攀登转移边（Gate→1F/2F、1F→2F/3F、2F→3F） |
| `99..101` | `kActChooseLightBlockBase` | 3 | 拿取新房间卡后在卡面浅色（Light）奖励块中择一触发（`block_idx = 0..2`） |
| `102..104` | `kActChooseDaimyoSlotBase` | 3 | 朝臣升入 3F 大名室后选择空的奖励槽位（`slot = 0..2`） |
| `105..107` | `kActAssignWarriorBase` | 3 | 派遣武士进入 3 个训练场（`yard = 0..2`，分别消耗 `5 / 3 / 1` 铁，终局权重 `2x / 1x / 1x`） |
| `108..113` | `kActAssignGardenerBase` | 6 | 派遣园丁进入 6 处庭院槽位（3 桥 × `[Rock, Plant]`） |
| `114..115` | `kActPlantGardenPay` / `Skip` | 2 | 植物庭院（Plant）是否额外支付金币触发卡面效果：`114`=支付触发，`115`=跳过 |
| `116..118` | `kActBonusPersonalDomainBase` | 3 | 奖励行动：激活个人领域红/黑/白行（`row = 0..2`，受每回合防循环锁定约束） |
| `119..131` | `kActChooseCastleDieTileBase` | 13 | 奖励行动：激活城堡中指定骰子板块（`slot_idx = 0..12`，对应 BGA `-3..-1, 1..10`） |
| `132..139` | `kActChooseAnyLightBlockBase` | 8 | 奖励行动：激活城堡中任意房间卡的浅色块（`0..5`=1F 3 张卡 × 2 浅色；`6..7`=2F 2 张卡 × 1 浅色） |
| `140..143` | `kActPassageStop` .. `Pay3Seals` | 4 | 时间轨跨季关口选择：`140`=停在关口前，`141..143`=分别支付 `1 / 2 / 3` 家纹跨季 |
| `144..148` | `kActSealExchangeBase` .. `Confirm` | 5 | 大名家纹自由兑换：`144`=1 纹换 1 金，`145..147`=2 纹换 1 食物/铁/珍珠母，`148`=确认结束兑换 |
| `149..150` | `kActSkipSealAction` / `PaySeal` | 2 | 1F 管家深色（Dark）主行动是否支付 1 枚大名家纹确认：`149`=跳过，`150`=支付家纹发动 |

---

## 公开快照协议与 6 类分项得分

### `serialize_thewhitecastle_state` & `load_thewhitecastle_external`

- **全局与局势字段**：`current_player`, `first_player`, `game_first_player`, `is_terminal`, `terminal`, `winner`, `num_players`, `restrict_res4`, `phase`（`0=draft, 1=main_turn, 2=end_of_round, 3=game_over`）, `phase_name`, `round`（`1..3`）, `turns_taken_in_round`, `draft_step`, `turn_order[N]`, `eor_bridge_idx`, `eor_garden_sub`, `eor_turn_idx`。
- **版图与卡牌公开状态**：`draft_pairs[5]`（`res_card_id`, `act_card_id`, `taken_by`）, `bridge_dice[3]`（升序排列）, `action_space_dice[7]`, `well_dice`, `steward_slots[3]`, `steward_deck_len`, `diplomat_slots[2]`, `diplomat_deck_len`, `daimyo_card_id`, `daimyo_slot_owner[3]`, `courtiers_in_room[7][N]`, `die_tile_ids[15]`, `yard_tile_ids[4]`, `yard_tile_sides[4]`, `yard_warriors[3][N]`, `garden_card_ids[6]`, `garden_occupants[6]`。
- **待处理栈**：`pending_len`, `pending`（`kind`, `player`, `params[3]`，深度上限 `kMaxPendingFrames = 24`）。
- **玩家字段（`players[0..N-1]`）**：
  - 基础资源：`food`, `iron`, `pearl`, `seals`, `coins`, `vp_during_game`, `total_score`, `courtiers_supply`, `gardeners_supply`, `warriors_supply`
  - 个人板块与行状态：`action_card_kind`, `action_card_id`, `decree_mask`, `domain_dice[3]`, `domain_row_used_die[3]`, `domain_row_used_bonus[3]`, `passage_pos`, `passage_prio`, `seal_exchange_flags`, `seals_exchanged_this_turn`
  - 灯笼与残局信念：`lantern_counts[7]`, `lantern_card_count`, `unknown_lantern_by_group[6]`, `lantern_public_cards[16]`（`0..37` 已知类，`-2..-7` 未知卡背组 `G0..G5`，`-1` 空）
  - 外部接管支持 `hidden_fill_seed` 对未知牌堆/暗扣卡按合法约束随机补全；`_test_all_deck_ids` 由 `get_public_state_dict` 自动剥离，严禁进入 AI 观测路径。

### 6 类分项得分（`score_breakdown_categories`）

`GameBundle` 注册 `score_breakdown_categories = 6`（对应 `score_breakdown_head` 辅助价值头，终局之和严格等于 `final_vp`）：

1. `instant_and_lantern`：对局即时得分与灯笼产出 VP
2. `courtiers`：城堡朝臣位置分（Gate `1` / 1F `3` / 2F `6` / 3F `10`）
3. `gardeners`：已占领庭院卡终局 VP 之和
4. `warriors_mult`：城内朝臣数（`1F~3F`，不含 Gate）× 训练场加权武士数（`2*Yard0 + 1*Yard1 + 1*Yard2`）
5. `time_track`：时间轨终局区间分（`0..5→0`, `6..10→3`, `11..14→6`, `15..20→10..15`）
6. `leftover_resources`：终局剩余资源折分（`floor((coins + seals) / 5)` + 食物/铁/珍珠母按 `3..6→1, 7→2`）

---

## 主网络编码与防 `type_pool` Value Hacking 设计

### `TheWhiteCastleEncoder`（变长 Token Transformer，FP16 8 对齐）

- **布局常量**：`variable_tokens = true`（`feature_dim() = 0`），`token_positions = false`，`kHeader = 4`（`[valid, entity_id, anchor_id(1-based), token_type]`），`kFeatures = 87`（cols `4..90`），`kRelKeyCol = 91`，`kRelLinkCol = 92..95`（`kRelLinkCount = 4`），`kRelMaxId = 64` → **`kTokenDim = 96`**。
- **10 类 Token（`kNumTokenTypes = 10`）**：
  - `0: Global`（1），`1: SelfPlayer`（1，与敌方隔离供 `type_pool` 聚合），`2: OppPlayer`（1..3），`3: BridgeDie`（9/12/15），`4: CastleRoom`（7），`5: CastleDieSlot`（10），`6: Garden`（6），`7: YardAndBoardSpace`（6），`8: PersonalDomainRow`（6..12），`9: PersonalActionAndDraftPair`。
- **指针头与关系边**：`kNumAnchors = 40` × `kNumPointerHeads = 11`；同质槽位统一设 `entity_id = 0` 与 `anchor_embedding = false` 杜绝槽位记忆；`RelationBias`（ID `1..20`）编码骰色（`1..3`）、桥归属（`4..6`）、城堡房间攀登拓扑（`7..13`）、三大氏族（`14..16`）与玩家归属（`17..20`）。
- **网络规格（M 档 ~8M 参数）**：`type: "token_transformer"`, `d_model: 288`, `num_layers: 8`, `num_heads: 6`, `ffn_dim: 672`, `attention: "fused"`, **`value_pool: "type_pool"`**, `anchor_embedding: false`。

### 三层分离编码与防 `type_pool` Value Hacking 设计

由于 `value_pool = "type_pool"` 会对同类实体特征做均值/池化聚合，若在同一列上既承担 Policy 局部动作可行性又承担 Value 收益估计，两者会产生结构性冲突：仅用贪心去重会蒙蔽 Policy 对落选候选的感知，而仅用独立特征又会引发残局同一份资源被跨 Token 重复加总（Value Hacking）。为此，`TheWhiteCastleEncoder` 对 `kTokenDim = 96`（`header` 4 列：`col[0]=valid, col[1]=entity_id, col[2]=anchor_id, col[3]=token_type`）严格实施**三层语义分离**与**槽位顺序无关**（canonical tie-break，按卡牌/建筑静态 ID 而非槽位下标判优，且 `T_rem == 0` 无待处理动作时 L2/L3 强制归 `0.0`）：

1. **Layer 1（独立客观事实）**：不受贪心规划与 `T_rem` 屏蔽，如实反映每个候选自身的静态资源/规则可达性，供 Policy 与 Attention 精确辨识全部合法去向。
2. **Layer 2（`in_budget_plan` 预算内独占选中）**：`compute_greedy_realizable_plan` 在 `max_actions = pending_quota + t_rem` 与共享 `VirtualBudget`（含 `1 家纹 = 1 金`、`2 家纹 = 1 任意资源`）约束下独占分配预算并标记选中目标（竞争条件下总和封顶 `<= 1.0`）。
3. **Layer 3（去重可实现净收益 `planned_net_vp`）**：仅被 Layer 2 选中的实体写入扣除机会成本（`raw_vp - lost_leftover_vp`）后的净收益，落选实体归零，确保 `type_pool` 汇总绝不因竞争候选数 `1 -> 2 -> 4` 翻倍虚涨。

#### 各 `TokenType` 三层精确列号表（`col` 为 0-based 特征列下标）

| `TokenType`（ID） | Layer 1（独立客观事实） | Layer 2（`in_budget_plan`） | Layer 3（去重净收益） |
| :--- | :--- | :--- | :--- |
| `Self/OppPlayer` (`1/2`) | `78` (`passage_gate_fact`), `79` (`rem_round_dice/3`) | `31` (`passage_cross`) | `43` (`future_lantern`), `55..59` (`W/C/G/P/EOR`), `76` (`total_net_vp/20`), `77` (`alloc/9`) |
| `BridgeDie` (`3`) | `15` (`left`), `16` (`right`), `18` (`takable`), `24..28` (`coin_fact[0..4]`), `29..33` (`liq_fact[0..4]`), `37..38` (`eor_garden`) | `40` | `39` (`die_planned_lantern_vp`) |
| `CastleRoom` (`4`) | `9` (`enter/climb_cp_fact`), `21` (`enter/climb_seals_fact`), `18..20` (`dark_clan`), `22..23` (`die_coin/liq_fact`), `87` (`cap`), `88` (`w_war_synergy`), `89` (`match_bridge`) | `16` (`room`), `17` (`die_space`) | `90` (`room_planned_net_vp/10`) |
| `CastleDieSlot` (`5`) | `63` (`left_coin`), `64` (`right_coin`), `65` (`left_liq`), `66` (`right_liq`) | `16` (`L`), `17` (`R`), `67` (`any`) | `68` (`slot_planned_lantern_vp`) |
| `Garden` (`6`) | `37` (`eor_bridge_has_die`), `38` (`self_occ_eor`), `41` (`gardener_food`), `42` (`gardener_seals`), `43..44` (`plant_coin/liq`) | `35` (`garden`), `36` (`plant_pay`) | `40` (`garden_planned_net_vp/10`) |
| `YardAndBoardSpace` (`7`) | `64` (`yard_iron`), `65` (`yard_seals`), `66` (`space_coin`), `67` (`space_liq`) | `13` (`yard`), `60` (`space`), `68` (`unified`) | `14` (`yard_planned_net_vp/12`) |
| `PersonalDomainRow` (`8`) | `57` (`die_coin_fact`), `58` (`die_liq_fact`) | `17` | `—` |
| `DraftPair` (`9`) | `74` (`is_untaken_pair_fact`), `87` (`static_yield_fact`) | `86` | `75` (`draft_planned_yield`) |

---

## 自回归信念网络与确定化不变量

### `TheWhiteCastleBeliefFeatureExtractor`（`56 × 40 = 2240`）

- **`BeliefSequenceLayout`**：`classes = 38`, `segments = 16`, `class_groups = 6`（`prefix_dim = 662`）：
  - **38 类划分**：`0..14`（1F 管家 `#1..#15`，金背）、`15..26`（2F 外交官 `#1..#12`，分背）、`27..29`（珍珠母背初始资源 `#1..#3`）、`30..31`（铁背初始资源 `#5..#6`，已移除 `#4`）、`32..34`（食物背初始资源 `#7..#9`）、`35..37`（时间轨背初始行动 `#1..#3`）。
  - **56 个输入 Token（`token_dim = 40`）**：`[0..37]` 38 张卡牌池与曝光特征、`[38]` 全局轮次与牌库余量、`[39..43]` 5 张公开城堡房间卡、`[44..47]` 4 席相对视角玩家摘要、`[48..55]` 最近 8 条公共事件环（`kMaxEventHistory = 8`）。
  - **双模无缝切换**：常规开局（含完整历史）时所有已入灯笼区的卡均已知正面 ID，`Seg 4..15` 为空并由 `skip_filled_segments` 跳过，自回归网络仅预测 `Seg 0..3`（1F/2F 牌库顶前 2 张待翻卡牌）；BGA 中途残局接管时，若存在未知卡背灯笼旧卡，`Seg 4..15` 自动激活并在 `class_groups` 与剩余 `pool` 约束下联合反推暗扣卡与牌库分布。
- **M 档自回归信念配置（`games/thewhitecastle/config/belief.json`）**：
  - `type: "autoregressive"`, `backbone: "token_transformer"`, `card_tokens: 38`, `num_tokens: 56`, `token_dim: 40`, `prefix_card_pool: true`, `d_model: 288`, `num_layers: 8`, `num_heads: 6`, `ffn_dim: 672`, `head: [288, 288]`, `activation: "relu"`, `training.loss: "sequence_nll"`（`learning_rate = 0.00018`, `ema.decay = 0.99`, `belief_target_replay_ratio = 0.8` 继承自训练配置）。
- **`randomize_unseen` 与缓存**：`prepare_for_root` 树外批量采样 `kBeliefSamples = 128` 份合法联合填充缓存复用至 `world_cap = 64`；`randomize_unseen` 严格保持公开牌、当前桥骰与 2P `♦` 过滤不变，仅重排未见牌库与残局暗扣未知卡。

---

## 三段式训练与搜索部署配置（`games/thewhitecastle/config/`）

| 文件 | 用途 | 关键参数与硬性约束 |
| :--- | :--- | :--- |
| `game.json` | 游戏元数据与变体 | 支持 `2~4P`，`max_game_plies = 200`，4 变体均声明 `feature_dim=0, action_space=256, belief_feature_dim=2240, belief_logit_count=38` |
| `heuristic.json` | 启发式注册表 | 默认 `"rule_v1"`（`TheWhiteCastleRuleHeuristic`）与 `"random"` |
| `mcts.json` | 默认 PUCT 基线 | `simulations=400, world_cap=64, c_puct=1.4, fpu_reduction=0.2, opponent_selection="puct", tail_solve_enabled=false, search={}` |
| `web.json` | Web 对战配置 | 严格锁定 `simulations=100` 单叶纯 `PUCT`（`search={}`，`tail_solve_enabled=false`） |
| `online_search.json` | `3.0s` 线上部署参考 | 覆盖 `2p`/`3p`/`4p`：`bga_{2,3,4}p`（默认 `PUCT` 守门基线）与 `bga_{2,3,4}p_gumbel_tuned_ref`（`world_cap=64, leaf_batch_size=64`）；未出货 ONNX 前 `model/belief_model` 置 `null` 并记录目标 `model_path` |
| `belief.json` | M 档信念网络 | `TokenTransformerAutoregressiveBeliefNet`（`38/56/40`, `d_model=288, L=8, H=6, ffn=672`, `sequence_nll`） |
| `train.json` | **Stage 0** PUCT 热启动 | `steps=100`, `algorithm="alphazero"`, `klent_q_warmstart: {"loss_weight": 1.0, "zero_init_q": true}`, `mcts_selfplay_overrides` 纯 `PUCT`（`simulations=256, world_cap=16`），轻量 `rule_v1` 引导（`hold_steps=25, steps=60` 快速衰减至 0），`Muon`, `lr=1.8e-4`, `ema=0.99`, `target_replay_ratio=0.8` |
| `train_cpo_klent.json` | **Stage 1** 无搜索主训 | `steps=5000`, `algorithm="klent"`, `Muon`, `lr: 1.8e-4 -> 1e-5`（`start_step=101`）, `alpha: 0.042 -> 0.016`（`hold_steps=300`）, `beta=1.5`, `CPO`（`num_followers=3, kl_to_leader=0.09, ess_target=0.88, follower_alpha_scales=[0.5, 1.35, 2.2], off_policy_weight=0.75, diversity_coef=0.02`），`opening_exploration` + `midgame_start`（`min_plies=18, max_plies=115`），`opponent_pool_self_ratio=0.80`, `mcts_eval_overrides`（`simulations=3000, world_cap=64`），`evaluator.batch_size=2048`；训练/推理推荐设置 `DINO_PREFER_FP16=1` 与 `DINO_EVAL_CACHE_MAX=6` |
| `train_puct800_finetune.json` | **Stage 2** 5:1 搜索微调 | `--resume` 接 Stage 1（`steps=6000`, `5001..6000`），`algorithm="alphazero"`（纯 `PUCT-800`, `world_cap=32, dirichlet_total_alpha=10.0, dirichlet_shaped=true, root_policy_temperature=1.15`），`lr: 1e-5 -> 2.5e-6`, `target_replay_ratio=0.85`, `replay_buffer_size=1310720` |

> **训练规范红线**：全阶段主网络固定 M 档 `token_transformer` + `value_pool="type_pool"`（严禁退回 `"cls"`），严禁 TD(λ)/GAE 自举（只用终局真实回报 `z`），严禁在训练自弈阶段使用 `selfplay_search: gumbel`。
