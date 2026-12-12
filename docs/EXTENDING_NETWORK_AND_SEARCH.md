# 网络架构与统一搜索扩展指南

本文档说明 DinoBoard 重构后的两大核心扩展点，以及一条**不可违背的价值目标红线**：

1. **网络模块化与外部注册表**（`training/model.py`）：在不修改框架主干的前提下，正交组合注意力机制，或以插件形式注册全新网络结构。
2. **统一训练/推理的可插拔搜索框架**（`engine/search/search_algorithm.h` + `training/search_schema.py`）：同一套搜索算法通过不透明参数包 `SearchAlgorithmSpec` 贯穿自弈训练（`selfplay`）、评测对战（`arena` / `eval_vs_heuristic`）与在线推理（`GameSession.get_ai_action` / Web），彻底消除 7 层字段透传。
3. **红线警示**：为什么严禁在任何桌游自弈中重新引入 `TD(λ)` 或自举 `V_search` 价值目标。

---

## 一、红线警示：严禁使用 `TD(λ)` / 自举价值目标

> **ABSOLUTE RED LINE**：DinoBoard 所有桌游自弈的价值监督目标**必须永远使用纯终局真实结果 `z`（Monte Carlo）**。
> `value_target_td_lambda` 已在 Python schema、pybind11 绑定与 C++ `selfplay_runner` 中**彻底删除并显式报错拦截**，严禁重新引入或以任何混合 `V_search` 自举形式替代终局 `z`。

### 惨痛教训与根因

- DinoBoard 的主力桌游多为 **60–150+ ply 的长回合、终局集中计分** 博弈（如卡卡颂 ~142 ply、自然和弦 ~130 ply）。
- 在长局中设置 `TD(λ) < 1`（例如 `λ = 0.85` 或 `0.90`）时，终局信号的半衰期仅 **4–7 步**；回传到开局和中盘时，真实终局胜负 `z` 的权重衰减到 \(0.85^{130} < 10^{-9}\)，价值头实际上几乎完全在拟合**自己上一步的搜索预测**。
- **实测后果（`carcassonne_rtok_v2` 线上事故）**：训练日志里的 `v_loss` 从 `0.07` 一路"漂亮地"假跌到 `0.0305`，但在独立 held-out 1,704 个真实终局盘面上，真实 `v_MSE` 反而恶化（`0.850 -> 0.873`），价值相关性 `v_corr` 下降（`0.390 -> 0.364`）——典型的**自举价值塌缩（Bootstrap Value Collapse）**。
- 正确降低长局价值方差的方法是：使用**分差辅助头**（`score_head` / `score_breakdown_head`，监督真实终局分差）、**对称增强**、**控制回放池 sample reuse `< 1.0`**，以及使用更高质量的搜索生成更好的对局，而非用自举污染价值标签。

---

## 二、网络模块化架构与外部注册表（`training/model.py`）

### 2.1 `TokenTransformerPVNet` 正交组件拆分

`TokenTransformerPVNet` 不再把稠密/稀疏注意力、相对位置偏置、显式图关系偏置和池化读出揉死在同一个大循环里，而是拆为三组正交模块，由 `_TransformerBlock` 统一消费 `(x, attn_mask, attn_bias)` 接口：

| 抽象基类 | 内置实现 | 对应配置 / `token_layout` 字段 | 职责 |
|---|---|---|---|
| `MaskBuilder` | `DenseValidMaskBuilder`、`GraphSparseMaskBuilder` | `token_layout.graph_sparse_mask`、`global_token_types`、`graph_sparse_hex_radius` | 生成注意力可见性掩码 `attn_mask: [B, 1, N, N]`（bool，`True` 表示允许关注） |
| `BiasBuilder` | `RelativePositionBias`、`RelationBias`、`CompositeBiasBuilder` | `network.relative_position_radius`、`token_layout.relation_key_column` | 生成可学习多头注意力偏置 `attn_bias: [B, H, N, N]`（float），多种偏置可自由叠加 |
| `ReadoutHead` | `ClsReadout`、`TypePoolReadout` | `network.value_pool` (`"cls"` / `"type_pool"`) | 将编码后的 token 序列聚合成全局表征，供 policy/value/score 辅助头使用 |

> **Checkpoint 向下兼容**：`TokenTransformerPVNet._load_from_state_dict` 内置了自动键名重映射（旧键 `rel_pos_bias` / `relation_bias` / `pool_proj` 自动映射到新的 `bias_builder.*` / `readout_head.*`），既有 `.pt` 权重无需转换即可直接 `load_state_dict(..., strict=True)` 加载。

### 2.2 注册自定义网络结构（外部扩展）

如果你需要试验全新骨干网络（例如纯 CNN、GNN、Mamba、Cross-Attention 等），**无需修改 `create_model_from_config()` 的分支逻辑**，直接通过注册表挂载：

```python
import torch
import torch.nn as nn
from training.model import register_network, create_model_from_config

class MyCustomPVNet(nn.Module):
    def __init__(self, input_dim: int, policy_dim: int, num_players: int, width: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.policy_dim = policy_dim
        self.num_players = num_players
        self.trunk = nn.Sequential(nn.Linear(input_dim, width), nn.GELU())
        self.pol = nn.Linear(width, policy_dim)
        self.val = nn.Linear(width, num_players)

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        return self.pol(h), torch.tanh(self.val(h))

def build_my_net(net_cfg, *, input_dim, policy_dim, num_players, **kwargs):
    return MyCustomPVNet(
        input_dim=input_dim,
        policy_dim=policy_dim,
        num_players=num_players,
        width=int(net_cfg.get("width", 128)),
    )

register_network("my_custom_net", build_my_net)
```

随后在 `train.json` 中直接写 `"network": {"type": "my_custom_net", "width": 256}` 即可进入完整的训练、ONNX 导出与推理链路。可用 `registered_networks()` 查看已注册网络列表，测试中可用 `unregister_network(name)` 清理。

---

## 三、统一训练/推理的可插拔搜索框架

### 3.1 设计目标：消灭 7 层字段透传

重构前，每新增一个搜索算法（如 `gumbel` / `rollout` / `exact_bag`）或哪怕只加一个超参，都必须手改 7 层：
`net_mcts.h` → `net_mcts.cpp` → `selfplay_runner.h/.cpp` → `arena_runner.h/.cpp` → `bindings/py_common.h` → `bindings/py_*.cpp` → `training/config.py` & `training/mcts_profile.py`。

重构后，所有中间层**完全不知道具体搜索算法的参数名**，只透传同一个不透明结构 `SearchAlgorithmSpec`：

```
train.json / mcts.json / eval_model.py / GameSession.get_ai_action
   │  (统一由 training/search_schema.py 校验)
   ▼
bindings/py_common.h::parse_search_algorithm_args()
   │  将 algorithm + params_json + 其余扁平键值不透明打包进 SearchAlgorithmSpec
   ▼
SelfplayConfig.search_spec / ArenaPlayerConfig.search_spec / NetMctsConfig.search_spec
   │  (selfplay 每步仅设置 explore_noise = full_search, allow_deep = full_search)
   ▼
NetMcts::search_root()
   │  共享前置：belief hook → tail solver → root expansion → forced-move shortcut
   ▼
get_search_algorithm(cfg_.search_spec.algorithm).search(ctx)
   ├── "puct"        (engine/search/net_mcts.cpp)         训练 + 推理
   ├── "gumbel"      (engine/search/net_mcts.cpp)         训练 + 推理
   ├── "turn_gumbel" (engine/search/net_mcts.cpp)         训练 + 推理（多步连续确定性回合）
   ├── "turn_puct"   (engine/search/net_mcts.cpp)         训练 + 推理（多步连续确定性回合 + 实时 DAG 共享 + CRN + 墙钟控时）
   ├── "turn_beam"   (engine/search/turn_beam_search.cpp) 仅推理 (supports_selfplay()=false)
   ├── "exact_bag"   (engine/search/exact_bag_search.cpp) 训练 + 推理
   └── "rollout"     (engine/search/rollout_search.cpp)   仅推理 (supports_selfplay()=false)
```

### 3.2 训练与推理统一契约

同一个 `ISearchAlgorithm` 实现**天然同时服务训练与推理**：

- **接口契约**（`engine/search/search_algorithm.h`）：
  - `name()`：唯一算法名（如 `"puct"`, `"gumbel"`, `"turn_gumbel"`, `"turn_puct"`, `"turn_beam"`, `"exact_bag"`, `"rollout"`）。
  - `supports_selfplay()`：是否允许用于自弈训练（例如需要产出完整根节点策略分布 `root_policy_target` 或 `root_action_visits`）。
  - `validate(cfg, spec)`：解析并严格校验自有参数；任何未知键（`validate_allowed_search_keys`）或非法值立即抛 `std::invalid_argument`。
  - `search(ctx)`：接收已完成 belief hook、tail solver 与根节点评估的 `SearchContext`，写入 `ctx.stats`（含 `selected_action`、`root_policy_target` / `root_action_visits`、`root_values`、`network_evaluations` 等）并返回落子 `ActionId`。
- **训练 vs 推理的唯一差异通过上下文标志注入**：
  - 训练（`selfplay_runner.cpp`）：在全搜索步设 `spec.explore_noise = true, spec.allow_deep = true`，在 playout-cap 快速步设 `spec.explore_noise = false, spec.allow_deep = false`。
  - 推理（`arena_runner.cpp` / `py_session.cpp` / `eval_vs_heuristic`）：默认 `spec.explore_noise = false, spec.allow_deep = true`。
- **两种传参方式等价**：
  - 扁平键（推荐日常配置）：`{"algorithm": "exact_bag", "exact_bag_tile_k": 12, ...}`
  - JSON 参数包（适合动态脚本/网格搜索）：`{"algorithm": "exact_bag", "params_json": "{\"exact_bag_tile_k\": 12}"}`
  - 两者在 C++ `spec.resolved_params()` 中合并（扁平键覆盖 `params_json` 同名键），行为逐比特一致。

### 3.3 如何新增一个特化搜索算法（仅需 2 步）

假设你要新增一个可用于训练与推理的新搜索算法 `"my_search"`：

#### 第 1 步：新建 C++ 实现文件（例如 `engine/search/my_search.cpp`）

1. 实现 `ISearchAlgorithm` 子类：
   - 定义参数结构体与 `parse_my_search_params(const SearchAlgorithmSpec& spec)`（使用 `spec.resolved_params()`、`validate_allowed_search_keys()`、`get_search_int/float/bool/string()`）。
   - 若算法可用于自弈训练，返回 `supports_selfplay() = true`，并在 `search(ctx)` 中填充 `stats->selected_action` 与 `stats->root_policy_target`（或 `stats->root_action_visits`），并根据 `ctx.cfg.search_spec.explore_noise` / `allow_deep` 决定是否加探索噪声或跳深层搜索。
2. 在 `detail::register_my_search()` 中调用 `register_search_algorithm(std::make_shared<MySearchAlgorithm>())`，并在 `engine/search/search_algorithm.cpp` 的 `ensure_builtin_algorithms_registered()` 中调用一次；把新 `.cpp` 加入 `setup.py`、`engine/CMakeLists.txt` 与 **`scripts/build_gh_pages.py`（`compile_wasm()`）**（否则 GitHub Pages WASM 构建会链接失败）。
3. **完全不需要改动** `net_mcts.h`、`net_mcts.cpp`、`selfplay_runner.*`、`arena_runner.*`、`bindings/py_*.cpp`！

#### 第 2 步：在 Python 唯一真源 `training/search_schema.py` 注册参数 Schema

在 `training/search_schema.py` 中调用 `register_search_schema(...)`（`training/config.py` 和 `training/mcts_profile.py` 会自动读取它）：

```python
register_search_schema(
    SearchAlgorithmSchema(
        name="my_search",
        supports_selfplay=True,
        params={
            "my_search_width": SearchParamSpec("int", min_value=1, required_in_selfplay=True),
            "my_search_temp": SearchParamSpec("float", min_value=0.0, strict_min=True),
        },
    )
)
```

重新编译 `.venv-train/bin/python setup.py build_ext --inplace` 后，`"my_search"` 立即同时支持：
- `train.json` 中的 `training.selfplay_search`（自弈训练）
- `mcts.json` / `scripts/eval_model.py` / `scripts/search_arena.py`（模型对战与启发式评测）
- `dinoboard_engine.run_arena_match` / `run_concurrent_arena_batch`
- `dinoboard_engine.GameSession.get_ai_action`（Web / GitHub Pages WASM / 外部平台在线对弈）
- 可通过 `dinoboard_engine.list_search_algorithms()` 查询当前 C++ 已注册的全部搜索算法。

---

## 四、相关文件索引

| 文件 | 职责 |
|---|---|
| `training/model.py` | `MaskBuilder` / `BiasBuilder` / `ReadoutHead` 模块化组件与 `register_network()` 注册表 |
| `training/search_schema.py` | Python 侧搜索参数唯一真源（`register_search_schema` / `validate_search_dict`，封禁 `value_target_td_lambda`） |
| `engine/search/search_algorithm.h/.cpp` | `SearchAlgorithmSpec`、`ISearchAlgorithm`、全局注册表、JSON 解析与公共批处理工具 |
| `engine/search/net_mcts.h/.cpp` | 共享搜索前置（belief / tail solver / root eval / forced move）+ 内置 `"puct"` / `"gumbel"` / `"turn_gumbel"` / `"turn_puct"` |
| `engine/search/turn_beam_search.cpp` | 内置 `"turn_beam"` 多步确定性整回合去重波束 + CRN 多世界重排搜索 |
| `engine/search/exact_bag_search.cpp` | 内置 `"exact_bag"` 精确袋子枚举 Expectimax 搜索 |
| `engine/search/rollout_search.cpp` | 内置 `"rollout"` Ataraxos-style 推理期 rollout 搜索 |
| `tests/framework/test_framework_refactor.py` | 网络注册表、组件兼容、统一 `SearchAlgorithmSpec` 与 TD(λ) 禁令端到端回归测试 |
