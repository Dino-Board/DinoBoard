# 训练算法配置指南（AlphaZero / PPO / KLENT）

DinoBoard 的统一训练入口 `python -m training.cli` 支持三种训练算法，通过 `train.json` 中的 `training.algorithm` 字段切换：

- **`"alphazero"`**（默认）：MCTS 搜索自弈（PUCT 或 Gumbel）+ 经验回放池监督训练
- **`"ppo"`**：无搜索纯策略采样自弈 + On-Policy GAE 裁剪策略梯度（支持多卡、bf16 AMP、异步 1-step lag 自弈）
- **`"klent"`**：无搜索改进策略采样自弈 + On-Policy 解析逆向 KL/熵正则 + 显式动作价值头 \(Q(s, a)\)（ICML 2026，[arXiv:2602.10894](https://arxiv.org/abs/2602.10894)）

三种算法共享同一套网络结构（MLP / `token_transformer` / 通过 `register_network()` 注册的自定义网络）、对手池（`opponent_pool`）、优化器（`adamw` / `muon`）、分差辅助头（`score_head`）以及推理导出格式 `models/model_latest.onnx`，训练产物均可在测试/上线时无缝配合 **PUCT / Gumbel / ExactBag / Rollout** 或任意已注册的 `ISearchAlgorithm` 搜索使用（扩展方式见 `docs/EXTENDING_NETWORK_AND_SEARCH.md`）。

> **严禁自举价值目标（TD(λ) 禁令）**：在 AlphaZero 自弈训练中，价值头**必须始终监督纯终局真实胜负 `z`**。`value_target_td_lambda` 已在框架中被彻底删除并显式拦截——在 60–150+ ply 的长局桌游中，任何 `TD(λ) < 1` 都会导致开局终局权重衰减至 `<0.1%`，引发严重的**自举价值塌缩**（训练 `v_loss` 假跌、独立终局 `v_MSE` 与相关性恶化）。详见 `docs/EXTENDING_NETWORK_AND_SEARCH.md`。

> **搜索选型与 `world_cap` / `gumbel_c_scale` 规则**：训练期定期评测默认用零调参 **`PUCT (c_puct=1.4, fpu_reduction=0.2)`**（随机游戏 `world_cap ≈ √S_bench`，每 12h 测 200 局占 ~1% 耗时）。AlphaZero 自弈可通过 `scripts/search_arena.py` 在目标模拟预算下实测对比 **PUCT** 与 **Gumbel / `turn_gumbel`**（片内对齐 CRN 修复后 `world_cap` 按 **`K ∝ √sims`** 缩放，严禁对随机游戏设 `world_cap=1`；低模拟数 Gumbel 自弈时 **`gumbel_c_scale` 务必保持 `~1.0` 防止熵坍缩**）。发版大预算部署（`3.0s/步`）默认锁死**裸 `gumbel`**（`gumbel_batch_slices=true`、`gumbel_rescale_values=false`、`turn_dag_share=false`，以 `gumbel_c_scale ≈ 1.0` 为通用标尺在 `1.0s` 档单变量调优并在 `3.0s` 终审对照 `puct=1.4`；`0.1–0.3` 仅适用于 `~100` sim 网页推理）。详见 `new-game-playbook` Step 7 与 [`docs/experiments/crn_gumbel_4games_tuning/README.md`](experiments/crn_gumbel_4games_tuning/README.md)。

---

## 一、三种训练算法总览与选型

| 维度 | `alphazero`（默认） | `ppo` | `klent` |
|---|---|---|---|
| 自弈方式 | C++ 树搜索（PUCT / Gumbel） | C++ 无搜索策略采样（`policy_sampling`） | C++ 无搜索改进策略采样 \(\pi' \propto \exp((\beta\ell + Q)/(\alpha+\beta))\) |
| 数据使用 | Off-Policy 回放池（`replay_buffer`） | 纯 On-Policy（当步数据跑 `epochs` 轮后丢弃） | 纯 On-Policy（当步数据跑 `epochs` 轮后丢弃） |
| 采样吞吐（Splendor 参考） | ~150（PUCT）~ 4,200（Gumbel）smp/s | ~53,000 smp/s | ~57,000 smp/s |
| 策略更新机制 | 拟合搜索访问分布 / Gumbel 改进策略；价值头**严禁 TD(λ)**，只拟合纯终局 `z` | 裁剪重要性采样比率 + 纯终局 Monte Carlo 优势 \(A_t = z - V(s_t)\) + 熵奖励（**禁用 TD/GAE 自举**） | 闭式解析目标 \(\pi'\) 交叉熵 + \(Q(s,a)\) / \(V(s)\) 拟合纯终局 `z`（**禁用 TD/λ 自举**） |
| 策略熵稳定性 | 依赖 Dirichlet / 温度 / 探索选项 | 长训易熵坍缩（需精细调 `entropy_coef` / `magnet`） | 稳态满足 \(\ln \pi^* = Q/\alpha + C\)，**天然抗熵坍缩** |
| 兼容辅助能力 | 全支持（`playout_cap`、`ema`、`symmetry`、`tail_solve`、`score_breakdown_head`） | 支持 `score_head`、`midgame_start`、`opening_exploration`、多卡/AMP/异步自弈 | 支持 `score_head`、`ema`、`midgame_start`、`opening_exploration` |
| 推荐场景 | 强战术精确计算、小步数深博弈、或作为冷启动热身 | 吞吐优先的大规模无搜索强化学习（多卡长训） | **综合首选**：无搜索高吞吐 + 高稳态熵 + 强价值估计，配 Gumbel 推理最强 |

> **Splendor 1 小时同热启动对照参考**（复现包见 [docs/experiments/splendor_klent_1h/](experiments/splendor_klent_1h/README.md)；同一 `warmstart/checkpoint.pt` + `TokenTransformerPVNet 128×4`，推理统一 1.0 秒/步 Gumbel，200 局/对）：
> - `klent`（`combo + Muon`）：4 产物车轮战 **+327.2 Elo**（第一，vs `ppo` 112–88，vs 线上长训模型 `prod` 22.5%，末期熵 `1.30`）
> - `ppo`（`nomagnet + Muon`）：**+298.1 Elo**（vs `prod` 17.2%，末期熵 `0.50`）
> - `alphazero` PUCT（`sims400 + Muon`）：**+0.0 Elo**（基准，vs `prod` 3.5%）
> - `alphazero` Gumbel（`n200`）：**-57.3 Elo**（vs `prod` 3.0%）
>
> **Splendor 12 小时耐力赛对照参考**（复现包见 [docs/experiments/splendor_klent_12h/](experiments/splendor_klent_12h/README.md)；同热启动起点，单卡 12h 训练后 5.0 秒/步 Gumbel 三方车轮战，500 局/对）：
> - `klent_12h`（Step 3896，末期熵 `1.224`，代理 `vs_pv512 = 83.5%`）：vs 线上长训 MCTS 生产模型 `prod` 打出 **50.6%**（W252 L246 D2，追平并微超），正面 vs `ppo_12h` 打出 **55.0%**（W109 L89 D2）
> - `ppo_12h`（Step 2914，末期熵 `0.319`，代理 `vs_pv512 = 79.8%`）：vs `prod` 为 **42.6%**（W211 L285 D4）

---

## 二、配置方式 1：`alphazero`（MCTS 自弈，默认）

不写 `training.algorithm` 或设为 `"alphazero"` 即走标准 AlphaZero 流程。自弈默认使用 PUCT，也可通过 `training.selfplay_search` 切换为 **Gumbel MuZero 自弈**。

### 2.1 PUCT 自弈（含 KataGo 常用稳定项）

```json
{
  "network": {
    "type": "token_transformer",
    "d_model": 128,
    "num_layers": 4,
    "num_heads": 4,
    "ffn_dim": 256
  },
  "training": {
    "algorithm": "alphazero",
    "steps": 2000,
    "episodes_per_step": 400,
    "batch_size": 1024,
    "learning_rate": 0.0005,
    "lr_schedule": { "type": "cosine", "lr_min": 5e-05 },
    "grad_clip_norm": 1.0,
    "weight_decay": 0.0002,
    "train_batches_per_step": 20,
    "replay_buffer_size": 300000,
    "compact_replay": { "features_dtype": "float16" },
    "playout_cap": {
      "full_simulations": 400,
      "fast_simulations": 80,
      "full_search_prob": 0.25
    },
    "score_head": { "loss_weight": 0.5, "scale": 15.0 },
    "ema": { "decay": 0.995 },
    "opponent_pool_enabled": true,
    "opponent_pool_self_ratio": 0.75,
    "inference_precision": "fp16",
    "optimizer": { "type": "muon", "momentum": 0.95, "ns_steps": 5 },
    "selfplay_concurrency": {
      "enabled": true,
      "leaf_batch_size": 32,
      "opponent_pool_max_distinct": 4,
      "evaluator": {
        "batch_size": 1024,
        "batch_timeout_us": 30,
        "max_queue_size": 1048576,
        "intra_op_num_threads": 1,
        "num_inference_threads": 2
      }
    }
  },
  "heuristic_guidance": {
    "name": "rule_v1",
    "hold_steps": 30,
    "steps": 150,
    "initial_ratio": 1.0,
    "temperature": 0.5
  },
  "runtime": {
    "workers": 400,
    "eval_every": 25,
    "eval_games": 100,
    "save_every": 20,
    "seed": 20260101
  }
}
```

### 2.2 切换为 Gumbel / `turn_gumbel` 自弈（`training.selfplay_search`）

在目标自弈模拟预算下经 `scripts/search_arena.py` 验证优于 PUCT 时，可在 `training` 下增加 `selfplay_search` 与 `mcts_selfplay_overrides`（并关闭 `playout_cap`）：

```json
"training": {
  "algorithm": "alphazero",
  "mcts_selfplay_overrides": {
    "simulations": 200
  },
  "selfplay_search": {
    "algorithm": "gumbel",
    "gumbel_num_considered": 16,
    "gumbel_c_visit": 50.0,
    "gumbel_c_scale": 1.0,
    "gumbel_rescale_values": false
  },
  "selfplay_concurrency": {
    "enabled": true,
    "leaf_batch_size": 64,
    "evaluator": { "batch_size": 1024, "batch_timeout_us": 30, "max_queue_size": 1048576 }
  }
}
```

- Gumbel 自弈会在根节点加入 Gumbel 噪声执行 Sequential Halving，并以改进策略 \(\pi_{\text{improved}}\) 作为浮点策略监督目标。
- **经验规则（`gumbel_c_scale` 训练 vs 推理分化）**：**训练阶段 `gumbel_c_scale` 不要太小**（低模拟数自弈下建议保持 `~1.0`；若降到 `0.5` 或 `0.1`，搜索纠偏信号 `policy_kl` 会大幅缩水，引发网络自锐化 / 熵坍缩与强度回退）。而在**高模拟数推理/部署阶段**，`gumbel_c_scale` 可以调小（甚至 `0.1`），避免 `max_n` 很大时 `(c_visit + max_n) * c_scale` 过度放大早期 Q 噪声。
- 关键防过拟合/防锁死旋钮（`opening_exploration`、`midgame_start`、指数半衰期温度、shaped Dirichlet 噪声等）详见 `.agents/skills/training/exploration.md` 与 `katago-techniques.md`。

---

## 三、配置方式 2：`ppo`（无搜索策略采样 + GAE 裁剪策略梯度）

设 `training.algorithm = "ppo"` 并提供**完整且精确键集**的 `training.ppo` 块（共 8 个必填键 + 可选的 `cpo` 块，详见 [4.4 节](#44-cpo-耦合多策略扩展trainingklentcpo--trainingppocpo)；已禁用 `gae_lambda` 自举，统一用纯终局 `z` 监督）。

### 3.1 推荐配置模板（Splendor 实测最优 `nomagnet + Muon`）

```json
{
  "network": {
    "type": "token_transformer",
    "d_model": 128,
    "num_layers": 4,
    "num_heads": 4,
    "ffn_dim": 256
  },
  "training": {
    "algorithm": "ppo",
    "ppo": {
      "clip": 0.2,
      "epochs": 3,
      "minibatch_size": 4096,
      "value_loss_weight": 1.0,
      "entropy_coef": 0.003,
      "magnet": {
        "policy": "init",
        "coef_initial": 0.0,
        "coef_final": 0.0
      },
      "policy_temperature": 1.0,
      "target_kl": 0.03
    },
    "steps": 5000,
    "episodes_per_step": 2048,
    "learning_rate": 0.0001,
    "lr_schedule": { "type": "cosine", "lr_min": 4e-06 },
    "grad_clip_norm": 1.0,
    "weight_decay": 0.0002,
    "score_head": { "loss_weight": 0.5, "scale": 15.0 },
    "opponent_pool_enabled": true,
    "opponent_pool_self_ratio": 0.8,
    "inference_precision": "fp16",
    "selfplay_concurrency": {
      "enabled": true,
      "leaf_batch_size": 1,
      "opponent_pool_max_distinct": 4,
      "evaluator": {
        "batch_size": 1024,
        "batch_timeout_us": 30,
        "max_queue_size": 1048576,
        "intra_op_num_threads": 1,
        "num_inference_threads": 2
      }
    },
    "optimizer": { "type": "muon", "momentum": 0.95, "ns_steps": 5 }
  },
  "heuristic_guidance": {
    "name": "rule_v1",
    "hold_steps": 0,
    "steps": 0,
    "initial_ratio": 0.0,
    "temperature": 0.0
  },
  "runtime": {
    "workers": 1024,
    "eval_every": 0,
    "eval_games": 100,
    "save_every": 20,
    "seed": 20260101
  }
}
```

### 3.2 `training.ppo` 字段说明

| 字段 | 含义 | 推荐值 |
|---|---|---|
| `clip` | PPO 策略比率裁剪阈值 \(\epsilon\) | `0.2` |
| `epochs` | 每步当批数据的最大训练轮数 | `3` |
| `minibatch_size` | 逻辑 minibatch 大小（优势标准化与梯度更新粒度） | `4096` |
| `value_loss_weight` | 价值头 MSE 损失权重 | `1.0` |
| `entropy_coef` | 策略熵正则系数 | `0.003` ~ `0.01` |
| `magnet` | 磁力 KL 正则（`policy`: `"init"` 或 `"uniform"`，`coef_initial` / `coef_final` 线性退火；设为 `0.0` 关闭） | 关闭（`0.0`）或微弱锚定 |
| `policy_temperature` | 自弈采样温度 | `1.0` |
| `target_kl` | 单步近似 KL 早停阈值（`0` 表示不早停） | `0.03` |

### 3.3 PPO 专属高性能选项（可选，放在 `training` 顶层）

- `ppo_amp`：`"auto"`（默认，CUDA 上开启 bf16 autocast，softmax/ratio/loss 保持 fp32）、`"bf16"`、`"fp32"`。
- `ppo_microbatch_size`：变长 token 网络（如 Carcassonne / Ark Nova）按长度分桶的 microbatch 上限，默认 `512`（减少 padding 浪费且保持逻辑 minibatch 梯度完全等价）。
- `ppo_async_selfplay`：`true` 时在多卡下拆分训练卡与自弈卡（自动给自弈分 1 张卡，或显式通过 `training.train_devices` 指定），实现 1-step lag 异步重叠自弈与训练。

### 3.4 PPO 约束与不支持项

- 必须开启 `selfplay_concurrency.enabled = true`（`leaf_batch_size` 设 `1`）。
- 不可与 `selfplay_search`、`playout_cap`、`ema`、`score_breakdown_head`、`symmetry_augmentation`、`tail_solve_enabled` 同时启用。
- 若使用 `heuristic_guidance` 做内置热启动，必须一步退出（`steps == hold_steps + 1`，且不能用 `until_win_rate`）；推荐直接用 `--init-from <warmstart>/checkpoint.pt` 并设 `initial_ratio: 0.0`。
- 对 `TokenTransformerPVNet`，PPO 对学习率较敏感，建议 **`learning_rate: 1e-4`**（`3e-4` 易震荡退化）。

---

## 四、配置方式 3：`klent`（解析逆向 KL/熵正则 + 显式 Q 头）

设 `training.algorithm = "klent"` 并提供**完整且精确键集**的 `training.klent` 块（共 7 个必填键 + 可选的 `cpo` 块，详见 [4.4 节](#44-cpo-耦合多策略扩展trainingklentcpo--trainingppocpo)；已禁用 `tau`/`lambda` 自举，统一用纯终局 `z` 监督）。

KLENT 在主干上附加一个与 policy head 同构的动作价值头 \(Q_\theta(s, a) \in [-1, 1]\)（`tanh` 输出，默认全零初始化），每步按闭式解析公式构造改进策略：

\[
\pi'(a \mid s) = \mathrm{softmax}_{\text{legal}}\!\left(\frac{\beta \cdot \text{logits}_\theta(s, a) + Q_\theta(s, a)}{\alpha + \beta}\right)
\]

- **双 ONNX 导出**：
  - `models/model_klent_selfplay.onnx`：输出 `(improved_logits, value)`，供 C++ `policy_sampling` 直接按 \(\pi'\) 高吞吐采样；
  - `models/model_latest.onnx`：标准 `(policy_logits, value)` 模型（其中独立状态价值头 \(V_\theta(s)\) 在 KLENT on-policy 循环内同步拟合席位旋转后的纯终局 `z`），**测试/上线时直接兼容 PUCT / Gumbel / Rollout 搜索**。
- **目标构造**：严格使用纯终局回报 `z`（`terminal_z[player]`）作为 \(Q_\theta(s_t, a_t)\) 与 \(V_\theta(s_t)\) 的回归监督目标，不使用任何 \(\lambda\)-return / TD 自举（避免长步数棋牌上 \(Q\) 初始坍缩或自举偏差放大）。

### 4.1 推荐配置模板（Splendor 实测最强 `combo + Muon`）

```json
{
  "network": {
    "type": "token_transformer",
    "d_model": 128,
    "num_layers": 4,
    "num_heads": 4,
    "ffn_dim": 256
  },
  "training": {
    "algorithm": "klent",
    "klent": {
      "alpha": 0.03,
      "beta": 0.3,
      "epochs": 2,
      "minibatch_size": 4096,
      "q_loss_weight": 1.0,
      "value_loss_weight": 0.5,
      "zero_init_q": true
    },
    "steps": 5000,
    "episodes_per_step": 2048,
    "learning_rate": 0.0003,
    "lr_schedule": { "type": "cosine", "lr_min": 4e-06 },
    "grad_clip_norm": 1.0,
    "weight_decay": 0.0002,
    "score_head": { "loss_weight": 0.5, "scale": 15.0 },
    "opponent_pool_enabled": true,
    "opponent_pool_self_ratio": 0.8,
    "inference_precision": "fp16",
    "selfplay_concurrency": {
      "enabled": true,
      "leaf_batch_size": 1,
      "opponent_pool_max_distinct": 4,
      "evaluator": {
        "batch_size": 4096,
        "batch_timeout_us": 30,
        "max_queue_size": 1048576,
        "intra_op_num_threads": 1,
        "num_inference_threads": 2
      }
    },
    "optimizer": { "type": "muon", "momentum": 0.95, "ns_steps": 5 }
  },
  "heuristic_guidance": {
    "name": "rule_v1",
    "hold_steps": 0,
    "steps": 0,
    "initial_ratio": 0.0,
    "temperature": 0.0
  },
  "runtime": {
    "workers": 2048,
    "eval_every": 0,
    "eval_games": 100,
    "save_every": 20,
    "seed": 20260101
  }
}
```

### 4.2 `training.klent` 字段说明

| 字段 | 含义 | 推荐值 |
|---|---|---|
| `alpha` | 熵正则强度（决定稳态策略锐度 \(\ln\pi^* = Q/\alpha + C\)） | `0.03`（不要低于 `0.01`，过小会降熵并拖长对局） |
| `beta` | 逆向 KL 信任域强度（控制单步策略更新幅度 \(\beta/(\alpha+\beta)\)） | **`0.3`**（显著优于 `0.1`，可将单步 KL 稳定在 ~`0.0015`） |
| `epochs` | 每步当批样本的监督拟合轮数 | **`2`**（让 policy head 和 Q-head 充分吃透当步目标） |
| `minibatch_size` | 每轮 SGD 的 minibatch 大小 | `4096` |
| `q_loss_weight` | 动作价值头 \(Q(s_t, a_t)\) 对纯终局回报 `z` 的 MSE 权重 | `1.0` |
| `value_loss_weight` | 状态价值头 \(V_\theta(s_t)\) 对席位旋转纯终局回报 `z` 的 MSE 权重 | `0.5` |
| `zero_init_q` | 是否将 `klent_q_head` 初始化为全零 | **`true`**（防止热启动初期随机 Q 破坏策略） |

### 4.3 KLENT 关键调参经验与避坑清单

1. **`beta=0.3` + `lr=3e-4` + `epochs=2` + `muon` 必须组合使用**：
   - 在 Splendor 1h 消融中，`lr=1e-4, beta=0.1, epochs=1` 基线很弱（`vs_pv512 = 0.075`）；
   - 将 `beta` 提到 `0.3` 收紧信任域（单步 KL 从 `0.007` 降至 `0.0014`）后，配合更高监督拟合力度 `lr=3e-4` + `epochs=2` + `Muon`，`vs_pv512` 直接飙升至 **`0.425`**（近 6 倍提升）。
2. **大批量纯 On-Policy + 对手池**：
   - 保持 `episodes_per_step = 2048`（每步 ~13 万样本）、`opponent_pool_enabled: true`、`opponent_pool_self_ratio: 0.8`；在对手池对局中框架自动只对 learner 席位样本计算损失。
3. **健康日志指标自检**（训练日志中的 `klent:` 段）：
   - `kl`：正常稳定在 **`0.0012 ~ 0.0020`**（若 `> 0.01` 说明 `beta` 过小或 Q 震荡；若接近 `0` 说明 Q 未学起）；
   - `q_ev`：50–100 步后应稳定在 **`0.78 ~ 0.85`**；
   - `ent0` / `ent1`：稳定在 **`1.20 ~ 1.35`**，无明显坍缩趋势。
4. **约束与不支持项**：
   - 必须开启 `selfplay_concurrency.enabled = true`（`leaf_batch_size: 1`）。
   - 不可与 `selfplay_search`、`playout_cap`、`score_breakdown_head`、`symmetry_augmentation`、`tail_solve_enabled` 同时启用（但**支持 `ema`**，会自动同步平滑 `ema_klent_q_head`）。
   - `heuristic_guidance` 同样要求一步退出或设为 `0` 并配合 `--init-from`。

### 4.4 CPO 耦合多策略扩展（`training.klent.cpo` / `training.ppo.cpo`）

`klent` 与 `ppo` 均支持在各自配置块内添加可选的 **`cpo`** 对象（实现见 `training/cpo.py`），将 **CPO（Coupled Policy Optimization，ICLR 2026，[arXiv:2603.01741](https://arxiv.org/abs/2603.01741)）** 的 Leader-Follower 耦合多策略探索机制接入 DinoBoard 离散动作桌游自弈：

- **共享主干 + 置换等变 FiLM 条件头（`CpoFollowerHeads`）**：
  - 1 个 Leader 与 `K = num_followers` 个 Follower 共享同一主干（`PVNet` 或 `TokenTransformerPVNet` 固定/变长 token 架构）；每个 Follower 持有独立的 per-channel FiLM 缩放/偏移向量与轻量级 policy head + Q/V head，**单次主干前向即可并行算出 Leader 与全部 `K` 个 Follower 输出**，对 `TokenTransformerPVNet` 严格保持指针头置换等变性。
  - 初始化时克隆 Leader 当前策略头并注入 `init_noise_std` 对称破缺微扰，使 Follower 从第 1 步即位于 Leader 的高 ESS 邻域内。
- **解析双 KL 耦合与分层探索（`klent` 模式）**：
  - 每个 Follower \(i\) 获得线性分布的熵系数 \(\alpha_i = \alpha \cdot s_i\)（\(s_i \in [\texttt{follower\_alpha\_min\_scale}, \texttt{follower\_alpha\_max\_scale}]\)），并带逆向 KL 锚定到自身旧策略（\(\beta\)）与 Leader（\(\gamma = \texttt{kl\_to\_leader}\)），其闭式改进策略为：
    \[
    \pi'_{F_i}(a \mid s) = \mathrm{softmax}_{\text{legal}}\!\left(\frac{\beta \cdot \text{logits}_{F_i}(s, a) + \gamma \cdot \text{logits}_L(s, a) + Q_{F_i}(s, a)}{\alpha_i + \beta + \gamma}\right)
    \]
  - `ppo` 模式下同样为每个 Follower 配置独立探索熵系数（乘以 \(s_i\)），并在策略损失中对 Follower 施加到 Leader 的解析 KL 惩罚 `kl_to_leader * D_KL(pi_{F_i} || stop_grad(pi_L))`。
- **Leader Off-Policy 数据复用与离散 JSD 多样性**：
  - Leader 在自身 On-Policy 样本（权重 `1.0`）之外复用 Follower 轨迹：
    - `klent` 模式下，Leader 的全动作策略蒸馏损失 `policy_loss_l` 按**状态级常数权重** `off_policy_weight` 加权（不乘单动作 IS 比率 \(\rho_t\)，避免无去偏效果的额外方差）；动作/终局相关损失（`q_loss_l`、`value_loss_l`、`score_loss`）使用截断 IS 权重 `off_policy_weight * clip(rho_t, 0, is_clip)`。
    - `ppo` 模式下，Leader 在 Follower 样本上使用截断重要性比率执行 off-policy 裁剪策略梯度与价值回归。
  - 若 `diversity_coef > 0`（且 `num_followers >= 2`），在 **detach 共享主干** 的前提下对 Follower 策略头最大化精确离散 Jensen-Shannon 散度 \(I(A; Y \mid S)\)，零额外判别器网络、不改变胜负奖励且不污染 Leader 表征。
- **ONNX 导出与推理零开销**：
  - 训练期为每个 Follower 导出 `models/model_cpo_follower_{i}.onnx`，直接复用于 C++ `policy_sampling`（零 C++ 改动，兼容 `ema`、`async_selfplay` ping-pong 槽位及 `--resume` 断点续训）；
  - 最终部署产物 `models/model_latest.onnx` 仍是纯粹的 Leader `(policy_logits, value)` 模型，**测试期与线上搜索（PUCT / Gumbel / Rollout）零额外参数与延迟开销**。

#### 4.4.1 配置示例

可直接参考仓库现成模板：`games/burgundy/config/train_klent_cpo.json` 与 `games/burgundy/config/train_ppo_cpo.json`。在 `training.klent`（或 `training.ppo`）中加入完整 13 键的 `cpo` 块即可开启：

```json
"cpo": {
  "num_followers": 4,
  "kl_to_leader": 0.5,
  "leader_episode_ratio": 0.3,
  "matchup_mode": "vs_leader",
  "follower_self_ratio": 0.0,
  "off_policy_weight": 0.5,
  "is_clip": 2.0,
  "follower_loss_weight": 1.0,
  "follower_on_leader_weight": 0.25,
  "follower_alpha_min_scale": 0.5,
  "follower_alpha_max_scale": 2.0,
  "diversity_coef": 0.0,
  "init_noise_std": 0.02
}
```

#### 4.4.2 `cpo` 全部 13 个字段说明（严格键集校验）

| 字段 | 类型 / 约束 | 含义 | 推荐起点 |
|---|---|---|---|
| `num_followers` | `int >= 1` | Follower 策略数量 \(K\)（需满足 `episodes_per_step >= 1 + num_followers`） | `3` 或 `4` |
| `kl_to_leader` | `float > 0` | Follower 向 Leader 耦合的 KL 强度 \(\gamma\)（越大越贴近 Leader、ESS 越高） | KLENT `0.5`；PPO `0.2` |
| `leader_episode_ratio` | `float in (0, 1)` | 每步总对局中分配给 Leader 自弈/对手池的比例，其余均分给各 Follower | `0.3` |
| `matchup_mode` | `"vs_leader" \| "mirror" \| "mixed"` | Follower 采样对局模式：`vs_leader`（全打当前 Leader，推荐）、`mirror`（各自镜像）、`mixed`（混合） | **`"vs_leader"`** |
| `follower_self_ratio` | `float in [0, 1]` | Follower 镜像对局占比（硬约束：`vs_leader` 须为 `0.0`、`mirror` 须为 `1.0`、`mixed` 须在 `(0, 1)`） | `0.0`（配 `vs_leader`） |
| `off_policy_weight` | `float >= 0` | Leader 复用 Follower 样本的全局权重（`0.0` 即不复用，仅用作探索对手） | `0.5 ~ 1.0` |
| `is_clip` | `float >= 1.0` | Leader 复用 Follower 样本时的单步 IS 比率 \(\rho_t\) 上界截断 | `2.0` |
| `follower_loss_weight` | `float > 0` | Follower 总损失相对 Leader 损失的权重 | `1.0` |
| `follower_on_leader_weight` | `float >= 0` | Follower 在 Leader 轨迹上做策略蒸馏/对齐的附加权重 | `0.25` |
| `follower_alpha_min_scale` | `float > 0` | 最保守 Follower 相对基础熵系数 \(\alpha\)（或 `entropy_coef`）的倍率下界 | `0.5` |
| `follower_alpha_max_scale` | `float >= min_scale` | 最激进 Follower 的熵倍率上界（多个 Follower 在 `[min, max]` 间线性插值） | `2.0` |
| `diversity_coef` | `float >= 0` | 精确离散 JSD 多样性正则系数（`0.0` 关闭；仅在确认 Follower 坍缩时开启） | 首测 `0.0`，消融 `0.02` |
| `init_noise_std` | `float >= 0` | 初始化 Follower 策略头与 FiLM 向量时的对称破缺高斯微扰标准差 | `0.02` |

#### 4.4.3 CPO 日志指标自检与调参建议

训练日志会在 `klent:` / `ppo:` 之后追加 `cpo:` 诊断段，重点监控：

- **`ess`（Normalized ESS Rate \(\in (0, 1]\)）**：建议维持在 **`0.60 ~ 0.90`**。若持续 `< 0.5`，说明 Follower 偏离 Leader 过远，应调大 `kl_to_leader` 或适当下调 `off_policy_weight`；
- **`is_dev`（Mean \(|1 - \rho_t|\)）**：衡量 Follower 与 Leader 策略偏离度，配合 `ess` 观察；
- **`kl_fl`（\(\mathbb{E}[D_{\text{KL}}(\pi'_{F_i} \| \pi'_L)]\)）**：应稳定在合理正值区间，既不爆炸也不完全归零；
- **`jsd`（Follower 间离散 JSD）**：衡量多 Follower 实际行为分化程度；若 `jsd` 快速趋近 0 说明出现策略坍缩，可拉大 `[follower_alpha_min_scale, follower_alpha_max_scale]` 或启用 `diversity_coef = 0.02`；
- **`f_wr`（`vs_leader` 模式下 Follower 对当前 Leader 胜率）**：正常在 `0.40 ~ 0.52` 附近波动，说明 Follower 既具探索性又不至于过弱污染样本；
- **建议优先用 `matchup_mode = "vs_leader"`**：所有 Follower 与 Leader 共享一致的“对手 = Leader”转移分布，避免 `mirror` 模式下双边同时 off-policy 带来的转移分布偏移。

---

## 五、通用配套配置

### 5.1 热启动（强烈推荐用于 `ppo` 与 `klent`）

无搜索算法（`ppo` / `klent`）从纯随机网络起步前期对局很长、奖励稀疏。推荐两阶段启动：

1. 先用 `alphazero`（PUCT + `heuristic_guidance`）跑十几分钟热启动，拿到基础棋力 checkpoint（如对基础启发式胜率 ≥ 90%）；
2. 用 `--init-from <warmstart_dir>/checkpoint.pt` 启动 `ppo` 或 `klent`（只加载网络权重，重置优化器状态，并自动全新零初始化 `klent_q_head`）：

```bash
source ~/DinoBoard/.venv-train/bin/activate
source scripts/gpu_env.sh
python -m training.cli \
  --game splendor_tok \
  --output runs/splendor_klent \
  --train-config games/splendor/config/train_klent.json \
  --init-from runs/splendor_warmstart/checkpoint.pt \
  --providers cuda,cpu
```

中断后继续训练时改用 `--resume runs/splendor_klent`（会恢复网络、优化器、`klent_q_head` / `ppo_state` 及当前步数；AlphaZero 离线回放算法还会按需恢复优雅停训时保存的 replay buffer，详见 5.6 节）。

### 5.2 优化器：`adamw` vs `muon`

在 `training.optimizer` 中选择：

```json
// 默认 AdamW（不写 optimizer 块等价于此）
"optimizer": { "type": "adamw" }

// Muon + AdamW 混合（强烈推荐用于 TokenTransformer）
"optimizer": { "type": "muon", "momentum": 0.95, "ns_steps": 5 }
```

- `muon` 自动对主干 2D 矩阵权重使用 `torch.optim.Muon(..., adjust_lr_fn="match_rms_adamw")`，对 1D 参数、embedding、输出头以及 `score_head` / `klent_q_head` 仍使用 `AdamW`，两者共享同一个 `learning_rate`。
- 在 Splendor 的 PUCT / PPO / KLENT 对比中，`muon` 均带来稳定正收益（其中 KLENT 综合分从 `0.655` 提升至 `0.713`）。
- 注意：`--resume` 要求优化器类型与 checkpoint 一致；切换优化器请使用 `--init-from`。

### 5.3 推理搜索推荐（部署 / 评测）

无论模型由哪种算法训练，测试时均推荐使用 **Gumbel** 搜索（`gumbel_rescale_values: false` 为引擎默认值，务必保持 `false`）：

- **AlphaZero / PPO 产物（较低熵策略）**：
  - Splendor（CRN Gumbel 实测最优，见 [`docs/experiments/crn_gumbel_4games_tuning/`](experiments/crn_gumbel_4games_tuning/README.md)）：`gumbel_num_considered=16, gumbel_c_visit=50.0, gumbel_c_scale=0.1, world_cap=100, leaf_batch_size=16`
  - Carcassonne（变长 token，CRN Gumbel 实测较旧 `m=8, c_scale=0.3, world_cap=100` 高 **+88.7 Elo**）：`gumbel_num_considered=16, gumbel_c_visit=50.0, gumbel_c_scale=0.1, world_cap=0, leaf_batch_size=32`
  - 多步连续确定性回合游戏（Harmonies / Burgundy，见 [`docs/experiments/harmonies_multi_action_search/`](experiments/harmonies_multi_action_search/README.md) 与 [`docs/INFERENCE_OPTIMIZATION.md`](INFERENCE_OPTIMIZATION.md) 第五节）：优先使用 **`turn_gumbel`**（`turn_batch_slices=true, turn_dag_share=true`）。注意**高低预算参数反转**：低预算（`~1000` sims）宜压窄 `gumbel_num_considered=4`，但高预算线上推理（`>=4000` sims，如 Burgundy）应放宽至 `m=6` 并显式设 `world_cap > 0`（如 `32`–`64`，切忌盲目设 `0`）且与等时间 `puct` 正面验收；仍禁止强 Softmax-Max（`mix=1.0, tau=8`）。
- **KLENT 产物（高稳态熵策略，`ent ≈ 1.3`）**：
  - 建议调高 **`gumbel_c_scale=1.0`**（让搜索更充分信任 Q 值，如 `gumbel_num_considered=16, gumbel_c_visit=50.0, gumbel_c_scale=1.0, leaf_batch_size=64`）。


### 5.4 共享 On-Policy 运行时（PPO 与 KLENT 通用）

`ppo` 与 `klent` 共享 `training/on_policy_runtime.py` 执行层，均支持单进程多卡数据并行、变长 token 长度分桶、CUDA bf16 AMP 与 1-step lag 异步自弈：

```json
"training": {
  "algorithm": "klent",
  "train_devices": [0, 1],
  "on_policy_amp": "auto",
  "on_policy_microbatch_size": 512,
  "async_selfplay": true
}
```

- `train_devices`：可选 CUDA GPU 索引列表（默认自动使用 `selfplay_concurrency.evaluator.devices`；启用 `async_selfplay: true` 且未显式指定时自动分配 `N-1` 张卡训练、最后 1 张卡后台自弈）。
- `on_policy_amp`（兼容旧字段 `ppo_amp` / `klent_amp`）：`"auto"`（默认，CUDA 支持 bf16 时启用）/ `"bf16"` / `"fp32"`。主干前向走 bf16，softmax / KL / ratio / MSE 损失保持 fp32。
- `on_policy_microbatch_size`（兼容旧字段 `ppo_microbatch_size` / `klent_microbatch_size`）：默认 `512`。对变长 token 编码器（如 `carcassonne_rtok`），每个逻辑 minibatch 会按 token 长度排序、切分微批并用 `O(B * S^2)` LPT 负载均衡到各卡，保持与全量 minibatch 数学等价的梯度。
- `async_selfplay`（兼容旧字段 `ppo_async_selfplay`）：`true` 时开启 1-step lag 异步自弈，通过独立 ping-pong 槽位（`slot_0/1` 与 `klent_slot_0/1`）并发导出推理模型，训练与自弈零等待重叠。

### 5.5 在 MCTS Profile 中直接配置 `search` 算法

`games/<g>/config/mcts.json`（基线）、`train.json` 的 `mcts.<selfplay|eval>`、以及 `web.json` 的 `<web_expert|web_casual>` 均支持可选的 `search` 块（默认 `{}` = PUCT），自动透传至训练评测、`platform/` Web AI 与 `profile_to_seat_config`：

```json
"eval": {
  "simulations": 800,
  "search": {
    "algorithm": "gumbel",
    "gumbel_num_considered": 16,
    "gumbel_c_visit": 50.0,
    "gumbel_c_scale": 1.0,
    "gumbel_rescale_values": false
  }
}
```

- 合法 `algorithm`：`"puct"` / `"gumbel"` / `"turn_gumbel"` / `"turn_puct"` / `"turn_beam"` / `"exact_bag"` / `"rollout"`；其余合法键统一由 `training/search_schema.py` 校验（含 `gumbel_*`、`turn_*`、`turn_beam_*`、`exact_bag_*`、`rollout_*`；未知键或非法类型启动即报错，不做静默降级）。
- 评测与对局工具共享 `scripts/arena_utils.py`（批量并发对局、单步时间校准、paired bootstrap 95% CI、Bradley-Terry Elo、原子写盘）。

### 5.6 优雅停训与 Replay Buffer 持久化续训

对使用离线回放池的 AlphaZero 训练（及启用的 belief 网络），向训练进程发送 `SIGTERM`（推荐 `kill <pid>`）或 `SIGINT` 触发优雅停训时，流程会：

1. 完成当前 step 的自弈、训练、评测与 `checkpoint.pt`（及 `belief_checkpoint.pt`）原子保存；
2. 仅在优雅停训退出前，原子写入 `<output>/replay_buffer.npz`（启用 belief 时同时写入 `<output>/belief_buffer.npz`），**正常训练步零额外落盘开销**；
3. 采用非压缩连续 NumPy 数组 + bit-packed legal mask + CSR 变长/稀疏存储，避免 pickle 膨胀并兼顾读写速度。

续训时可通过 `--resume-buffer` / `--no-resume-buffer` 控制是否复用已保存的回放池：

```bash
# 默认（--resume-buffer）：复用优雅停训保存的 replay_buffer.npz / belief_buffer.npz，
# 避免续训前几步在空 buffer 上反复刷少量新样本导致过拟合震荡
python -m training.cli \
  --game <game_id> \
  --output runs/<run_name> \
  --resume runs/<run_name> \
  --providers cuda,cpu

# 丢弃旧 buffer（--no-resume-buffer）：修完规则/搜索 bug 或切换采样分布后续训时使用
python -m training.cli \
  --game <game_id> \
  --output runs/<run_name> \
  --resume runs/<run_name> \
  --no-resume-buffer \
  --providers cuda,cpu
```

安全保护机制：
- **步数一致性校验**：仅当 `replay_buffer.npz` 记录的 `step` 与 `checkpoint.pt` 的 `step` 完全一致时才会加载；若后续某次运行异常崩溃（未触发优雅停训），过期的旧 buffer 会被自动忽略并打印 warning。
- **结构兼容性校验**：若续训时修改了 `game_id`、`feature_dim`、`variable_token_dim`、`action_space`、`compact_replay`、`score_head` 或 `score_breakdown_head`，会打印 warning 并退回空 buffer，避免 shape 报错。
- **容量自动裁剪**：若续训时调小了 `replay_buffer_size`，自动保留最新的 `maxlen` 条样本。
- **On-policy 算法（`ppo` / `klent`）**：不使用 replay buffer，停训与续训时自动跳过。
