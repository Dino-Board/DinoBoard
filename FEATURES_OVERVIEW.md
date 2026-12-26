# DinoBoard — 功能概览

给开发者的速查地图。算法见 [ALGORITHM_OVERVIEW.md](ALGORITHM_OVERVIEW.md)。

---

## 核心组件

一个完整的游戏 = `state.cpp` + `rules.cpp` + `net_adapter.cpp` +
`register.cpp` + 一组 `config/*.json`（以及建议配套的 `web/`）。

| 文件 | 接口 | 职责 |
|------|-----|------|
| `<game>_state.cpp` | `IGameState` | 状态 + visibility schema（hash / encoder / snapshot 的单一事实源） |
| `<game>_rules.cpp` | `IGameRules` | 合法动作、`do_action_fast`（含 viz 维护） |
| `<game>_net_adapter.cpp` | `IFeatureEncoder` + `IBeliefTracker` | 特征编码（入参锁 masked_state）+ belief tracker（隐藏信息游戏） |
| `<game>_register.cpp` | `GameBundle` | 组件打包注册 |
| `config/*.json` | — | game / mcts / train / heuristic / 可选 web、belief |
| `web/<game>.js` | `createApp(...)` | 玩家交互界面（建议；通过 API 接入外部测试平台时可选） |

---

## 架构：GT 推进 + AI session 各自独立

- **GT 端**持真值 state，每步产出公开消息流（events + public_snapshot）
- **AI session**（每 perspective 一份）只吃消息流，public 字段整张覆盖，hidden 槽位不维护
- **MCTS / encoder** 在 selfplay / web / API 三条路径下都吃 AI session state，结构性不读真值

详见 [ALGORITHM_OVERVIEW.md](ALGORITHM_OVERVIEW.md)。

---

## 搜索：ISMCTS over DAG

神经网络引导 MCTS，原生 2-4 人。Root 采样 determinization，DAG 共享节点，UCT2，step counter 防环。没有 chance node——物理随机统一由 root determinization 处理。

隐藏信息 + bluff 游戏需要额外机制（"四板斧"）：

| 机制 | 解决什么 | 哪些游戏用 |
|------|---------|-----------|
| 信念网络 | uniform 采样退化（隐藏手牌/诈唬信号被一抹平） | Coup, Liar's Dice, 6 nimmt!, Maskmen, Splendor (V2), Ark Nova, Brass: Birmingham / Lancashire, Forest Shuffle, 7 Wonders Duel, Ticket to Ride, Sea Salt & Paper, Wingspan, Terraforming Mars, Lost Ruins of Arnak, The White Castle |
| 冻结对手 | 对手全知化（sim 内 opp 太强） | Coup, 6 nimmt!, Liar's Dice |
| 对手池 | mirror selfplay 策略坍缩 | Coup |
| 世界容量 | 隐藏空间大导致 bandit 深度=0 | 6 nimmt!, Liar's Dice |

算法详解见 [ALGORITHM_OVERVIEW.md](ALGORITHM_OVERVIEW.md)。

---

## 现有游戏（25 款）

| 游戏 | 类型 | 特点 |
|------|------|------|
| TicTacToe | 完全信息 | 最小闭环参考 |
| Quoridor | 完全信息 | tail solver + 启发式全配齐 |
| Azul | 对称随机 | 无 tracker，物理随机由 sim_rng 在 do_action_fast 里即时处理 |
| Splendor | 对称随机 + 轻量隐藏 | 2–4 人全人数模型 + 4p 2v2 组队变体（`splendor_tok_v2_4p_2v2`）+ Token Transformer 与暗压牌信念网络 |
| Love Letter | 非对称隐藏 | viz reveal 范例——规则多写 reveal_slot_to 可显著提升 AI 强度 |
| Coup | bluff | 2–4 人四板斧范例（信念网络 + 冻结对手 + 对手池） |
| 6 nimmt! | 同时行动 | 同时行动范式 + 世界容量 |
| Liar's Dice | bluff | 四板斧范例（信念网络 + 世界容量） |
| Harmonies | 对称随机 | A/B 双面混合与脉动变体（`harmonies_mix` / `harmonies_pulse`）+ 六角轴坐标与 RelationBias Token Transformer |
| Jaipur | 随机 + 隐藏手牌 | 集市交易与奖励代币随机堆 + 手牌追踪 tracker |
| Carcassonne | 随机 + 隐藏信息 | 拼图旋转/米宝部署 + 2D 相对位置偏置 Token Transformer（`carcassonne_rtok_v2`）+ 终局精确求解器（exact endgame solver） |
| Maskmen | 隐藏信息 | 3–4 人强弱关系推导 + 信念网络 |
| Ark Nova | 随机 + 隐藏手牌 | 基础 + 海洋世界（`arknova_mw`）与 BGA 地图包 + 三层 `type_pool` 变长 Token 编码器 + 自回归 Transformer 信念网络 |
| Brass: Birmingham | 随机 + 隐藏手牌 | 17 阶段分解式动作机 + 图稀疏关系 Token Transformer + 自回归信念网络（530→40）+ 5 项分项得分头 |
| The Castles of Burgundy | 随机（骰子 + 摸袋） | 2019 版与 2011 初版双版本通用六角图编码（`burgundy_v2_fix`，80 维全连接 + RelationBias）+ 6 项分项得分头 |
| Forest Shuffle | 随机 + 隐藏手牌 | 基础/高山/林缘双扩自由开关与混合（`forestshuffle_mix`，233 张牌 / 682 动作）+ Token Transformer + 自回归信念网络 |
| 7 Wonders Duel | 随机 + 隐藏信息 | 基础/万神殿/议会多扩混合（`sevenwondersduel_mix`，542 原子动作）+ 2D 金字塔 Token Transformer/RelationBias + 自回归信念网络 + 内置 Web 前端 |
| Ticket to Ride | 随机 + 隐藏信息 | 美国基础版 36 城/90 路线 + 64 维全连接 Token Transformer/RelationBias（158 指针动作）+ 车票自回归信念网络 + 内置 Web 前端 |
| Sea Salt & Paper | 随机 + 隐藏信息 | 基础/海盐/胡椒双扩自由组合（`base`/`salt`/`pepper`/`full`，554 动作）+ 64 维 Token Transformer/RelationBias + 手牌信念网络 |
| Wingspan | 随机 + 隐藏手牌 | BGA 竞技版与全 180 鸟卡（`wingspan_full180`，283 动作）+ 112 维栖息地隔离 Token Transformer/RelationBias + 自回归信念网络 |
| Brass: Lancashire | 随机 + 隐藏手牌 | 2–4 人全人数模型 + 三层 `type_pool` 80 维全连接 Token Transformer/RelationBias（128 动作）+ 自回归手牌信念网络 |
| Castle Combo | 随机 + 隐藏信息 | 基础 + 走出密林扩展（Out of the Woods，118 动作）+ 3×3 九宫格 88 维变长 Token Transformer/RelationBias |
| Terraforming Mars | 随机 + 隐藏手牌 | 基础 + 公司时代 + 前序（215 项目卡 / 4 张 64 格地图 / 1360 动作）+ 变长 Token Transformer 与信念网络就绪（待训模型） |
| Lost Ruins of Arnak | 随机 + 隐藏手牌 | 鸟神庙 / 蛇神庙双版图（348 动作）+ 96 维变长 Token Transformer/RelationBias + 自回归手牌信念网络 |
| The White Castle | 随机 + 隐藏信息 | 2–4 人骰子工放与连携动作机（256 动作）+ 96 维主客隔离 `type_pool` Token Transformer/RelationBias 与信念网络就绪（待训模型） |

---

## 训练与推理优化

`selfplay → 收集样本 → SGD → ONNX export → benchmark eval → 循环`

全流程 C++（selfplay / 搜索 / eval），Python 只做训练循环和 SGD。配置驱动，不改代码调参。

支持三种训练算法（`training.algorithm`）：`alphazero`（MCTS 自弈 PUCT/Gumbel + 回放池，默认）、`ppo`（无搜索策略采样 + 纯终局优势裁剪策略梯度，支持多卡/AMP/异步自弈）与 `klent`（无搜索改进策略采样 + 解析逆向 KL/熵正则 + 显式 Q 头，ICML 2026）；`klent`/`ppo` 均支持 **CPO（Coupled Policy Optimization）** 耦合多策略扩展，优化器可选 `adamw` 或 `muon`。完整配置与调参指南见 [docs/TRAINING_ALGORITHMS.md](docs/TRAINING_ALGORITHMS.md)，可复现实验包归档于 [docs/experiments/](docs/experiments/README.md)。

Value head N 维 perspective-relative（`values[0]`=当前玩家）。网络可选 MLP、实体 token 的 set transformer（含 `MaskBuilder` / `BiasBuilder` / `ReadoutHead` 正交组件）或通过 `register_network()` 注册自定义结构；搜索算法通过 `ISearchAlgorithm` 注册表（`puct` / `gumbel` / `turn_gumbel` / `turn_puct` / `turn_beam` / `exact_bag` / `rollout`）统一服务训练与推理，详见 [docs/EXTENDING_NETWORK_AND_SEARCH.md](docs/EXTENDING_NETWORK_AND_SEARCH.md)。KataGo 式可选项（playout cap、FPU、分差/分项得分辅助头、EMA）、防策略锁死的 selfplay 探索选项（随机开局、根先验温度、按合法动作数缩放的 Dirichlet 噪声、训练日志里的策略多样性指标）和吞吐调优见 `/training` 技能。

推理与算子优化：ONNX 导出统一使用 **opset 17**（原生 `LayerNormalization`）、`attention="fused"` 融合多头注意力（偏置 `.expand()` 外提至层循环外）与 `RelationBias` 单次切片转换；C++ `BatchedPolicyValueEvaluator` 开启 `ORT_ENABLE_ALL`、固定显存 `IoBinding`、每会话独立非阻塞 CUDA 流 + 锁页内存、2 的幂分桶 **CUDA Graphs**（进程级读写锁保护并发捕获，单卡默认开启提速 1.9–4.4×，多卡自动关闭）、`DINO_PREFER_FP16=1` 透明 FP16 sidecar 查找及 TensorRT FP16，详见 [docs/INFERENCE_OPTIMIZATION.md](docs/INFERENCE_OPTIMIZATION.md)。Selfplay 用叶子批处理 + 多线程批量推理，可跨多张 GPU（`--devices`）；启发式引导可按步数衰减或按胜率提前退出。

---

## Web 前端与浏览器本地 WASM 部署

内置可玩的 `web/` 前端为**建议配置**（非强制）——人类实战对局是验证 AI 行为可信度的最终标尺。除本地 FastAPI 服务外，`scripts/build_gh_pages.py` 可将 C++ 引擎（Emscripten WASM）与自托管 `onnxruntime-web` 打包为纯静态站点，在浏览器内零后端运行全部带前端的游戏。若游戏已通过 `GameSession` API 接入外部测试平台（目前多款中重策游戏如 Ark Nova、Brass: Birmingham、Forest Shuffle 均无内置前端），可直接依托外部平台完成对战验收，无需重复开发前端。

设计原则（编写内置前端时）：自然交互（不要每动作一按钮）、空间锚定、动作动画、视觉可辨。

---

## 外部接入

外部平台直接用引擎的 `GameSession`：`apply_initial_observation` 从公开快照（加 tracker 初始化）建起 AI 视角的局面，`apply_observation` 逐步喂动作，`get_ai_action` 决策。AI 只见公开信息，隐藏部分由 belief tracker 采样。每款游戏的动作编码、快照字段与可见性规范见 `docs/games/*.md`（含 `arknova_api.md`、`brass_api.md`、`burgundy_api.md`、`forestshuffle_api.md`、`sevenwondersduel_api.md`、`tickettoride_api.md`、`thewhitecastle_api.md` 等）。

---

## 框架局限性

### 结构性矛盾（范式硬冲突）

1. **精确混合均衡**（德州扑克）— AlphaZero / ISMCTS 训确定性策略，无法收敛精确 Nash 混合均衡；近似混合（Coup / Liar's Dice 的 bluff）在框架范围内
2. **闭眼环节**（狼人杀夜晚）— `viz` 是上帝视角下的确定性规则函数，无法表达"不知道对手是否获得了信息"的高阶不确定性
