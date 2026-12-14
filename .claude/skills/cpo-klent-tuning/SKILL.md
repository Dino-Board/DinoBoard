---
name: cpo-klent-tuning
description: DinoBoard 无搜索耦合多策略强化学习 CPO-KLENT 超参调优与数学理论手册 — 涵盖 KLENT 闭式不动点解耦、alpha 物理量纲与三档桌游标度律、CPO Follower 双 KL 有效温度坍缩陷阱与 Rényi-2 ESS 对偶自适应耦合、Off-Policy Retrace c_k<=1 收缩回传防 v_loss 爆炸、耦合 JSD/Muon/对手池/单波融合自弈协同及日志症状排障。凡涉及配置或调优 train_klent.json、设定 alpha/beta/kl_to_leader/ess_target、衔接 Gumbel SFT/3.0s 搜索或排查 KLENT/CPO 训练异常时使用。
---

# DinoBoard CPO-KLENT 超参调优与核心原理速查

CPO-KLENT 将 **KLENT 解析逆向 KL/熵正则** 与 **CPO Leader-Follower 耦合多策略探索** 统一于离散动作桌游纯终局回报 $z \in [-1, 1]$ 自弈（严禁 TD/$\lambda$ 自举）。推理仅导出零额外开销的纯粹 Leader 模型 `model_latest.onnx`。完整数学推导与证明见 [reference.md](reference.md)。

## 1. 四大核心公式与调参第一性原理

1. **Leader 闭式更新与不动点解耦（`alpha` 定上限，`beta` 管步长）**：
   $$\pi'_L(a\mid s) \propto \pi_L(a\mid s)^{\frac{\beta}{\alpha_L+\beta}}\exp\!\left(\frac{Q_L(s,a)}{\alpha_L+\beta}\right) \;\Longrightarrow\; \pi^*_L(a\mid s) \propto \exp\!\left(\frac{Q^*(s,a)}{\alpha_L}\right)$$
   - 不动点处 $\pi'_L = \pi_L = \pi^*_L$，**信任域系数 $\beta$ 完全抵消**！`beta` 仅控制单步更新阻尼（平滑 MC 价值噪声，将单步 `kl` 压在 `0.001~0.002`），**`alpha` 唯一决定渐近量化响应均衡（QRE）的策略锐度与熵地板**。
2. **`alpha` 的物理量纲与跨游戏标度上下界**：
   - `alpha` 与动作价值差 $\Delta Q(s) = Q^*(s,a^*) - Q^*(s,a_2) \in [0, 2]$（**单步次优动作造成的终局胜率折损**，$z\in\{-1,+1\}$ 下 $1\%$ 胜率差对应 $\Delta Q = 0.02$）同量纲。要求最优动作在稳态中占优且早期不过拟合 MC 噪声 $\sigma_Q$，必须满足：
     $$\sigma_Q < \alpha_L \lesssim \frac{\Delta Q}{2 + \ln |\mathcal{A}_{\text{eff}}(s)|}$$
   - **CPO 降熵红利**：多 Follower 承担高温探索并通过 Off-Policy 喂给 Leader，Leader 无需靠自身高熵防锁死，其 `alpha` **可比单策略 KLENT 压低 ~30%**。
   - **推理部署二分法与 Gumbel `c_scale` 量纲耦合（关键避坑）**：
     - **指数锐化真相**：KLENT 不动点 $\pi^*_L \propto \exp(Q^*/\alpha_L)$ 是**指数玻尔兹曼分布**（$\alpha_L=0.02 \Rightarrow \text{Logit} \approx 50\,Q^*$），比蒸馏多项式访问计数 $N \propto P/(1+\Delta Q)$ 的传统 MCTS 网络**尖锐得多**（璀璨宝石 2,383 局面实测：$\alpha_L=0.02$ 新网中盘中位熵仅 `0.61`、Top-1 达 `74%`、`Logit(max-med)=12.7`，远尖于 MCTS 旧网的熵 `1.35`、`Logit(max-med)=4.8`；注意训练日志 `ent0` 混有探索步与残局，比实际标准中盘高 ~30%）。
     - **按目标搜索预算定 `alpha`**：**① 裸网直出 (`sims=1`) 或中小搜索 (`100~2,000` sims)** 需偏锐利的 `alpha`（`0.012 ~ 0.020`）防浅树浪费模拟；**② 上线 `3.0s` 大预算深树搜索 (`3 万 ~ 12 万+` sims) 切忌把 `alpha` 压得过低（更无需做降熵锐化 SFT）**——过尖先验会把冷门妙手压至 $P \sim 10^{-6}$，导致大预算 `PUCT` 被 `fpu_reduction` 永久锁死（实测 `120k` PUCT 反亏 `-48 Elo`）。面向大搜索上线应**保持略温和的 `alpha`（中分支 `0.022 ~ 0.030`、大分支重策 `0.015 ~ 0.022`，或推理期对先验 Logit 除温度 $T \approx 1.3\text{--}1.8$）**，并**强制搭配裸 `gumbel`（top-$m=16$ 直接按原始 Logit 取候选强制分配访问，相对 PUCT 可追回 `+40 Elo`）**。
     - **`c_scale` 自动对齐**：在 $c_{\text{visit}}=50$ 下，CPO-KLENT $\text{Logit} \approx Q^*/\alpha_L$ 使 $\alpha_L \approx 0.02$ 天然与 **`gumbel_c_scale = 1.0`** 满足 $\alpha_L \cdot c_{\text{visit}} \cdot c_{\text{scale}} \approx 1$ 的 1:1 量纲匹配（而高熵 MCTS 旧网 Logit 跨度减半，往往需配 `c_scale = 0.5`）。
3. **Follower 双 KL 有效温度坍缩陷阱与 ESS 对偶自适应**：
   - Follower $i$（温度 $\alpha_i = s_i \alpha_L$，向 Leader 耦合强度 $\gamma = \texttt{kl\_to\_leader}$）在 $Q^*_{F_i}=Q^*$ 下的稳态不动点满足 $\pi^*_{F_i}(a\mid s) \propto \exp(Q^*(s,a)/\alpha_{i,\text{eff}})$，其**真实有效温度**为：
     $$\alpha_{i,\text{eff}} = \alpha_L \cdot \frac{\alpha_i + \gamma}{\alpha_L + \gamma} = \alpha_L \cdot \frac{s_i + \gamma/\alpha_L}{1 + \gamma/\alpha_L}$$
   - **坍缩铁律**：$\gamma$ **必须与 $\alpha_L$ 同量纲**（初值取 **`1.5× ~ 2.5× alpha`**，如 `0.04 ~ 0.06`）！旧配置误取 $\gamma=0.5, \alpha_L=0.03$（$\gamma/\alpha_L = 16.7$）会把名义倍率 `[0.5x, 2.0x]` 压扁成 **`[0.972x, 1.057x]`**，导致 `jsd=0.0007, ess=0.998` 全员退化为 Leader 克隆体。
   - **自适应对偶控制**：利用 $\text{ESS} = \exp(-D_2(\pi'_L \| \pi'_{F_i}))$，启用乘法对偶更新 $\gamma_{t+1} = \mathrm{clip}\big(\gamma_t \exp(\eta_\gamma(\text{ESS}_{\text{target}} - \widehat{\text{ESS}}_t)), \gamma_{\min}, \gamma_{\max}\big)$，锁死 **`ess_target: 0.85~0.90`**、**`kl_to_leader_lr: 0.02`**（禁设 `0.10`，防延迟反馈下慢周期超调震荡）；`follower_alpha_scales` 取非对称列表如 **`[0.5, 1.35, 2.2]`**（**严禁含 `1.0`** 与 Leader 重合）。
4. **Off-Policy Retrace $c_k \le 1$ 收缩定理（严禁 `is_clip=2.0` 回传）**：
   - 单步 $\rho_t (Q_L(s_t,a_t) - z_T)^2$ 既未修正未来步 $t'>t$ 的 Follower 动作偏差（拉偏 Leader 不动点），又因 $\rho_t \ll 1$ 掐断了 Follower 新发现好棋的梯度。
   - 正确做法：采样时记录精确 `behavior_logp`，沿轨迹反向做 **Retrace 收缩截断 $c_k = \min(1.0, \rho_k)$**（令 $q^{\text{ret}}_k = v_{k+1}$，$v_k = \bar{V}_L(s_k) + c_k(v_{k+1} - \bar{V}_L(s_k))$），且当前步 `q_loss_l` 保持不乘 $\rho_t$ 的常数 `off_policy_weight`。**严禁**在反向递推中用 `min(2.0, rho_k)`：高温 Follower 连续走常规步时 $\rho_k \in (1, 2]$ 会令 $(1-c_k) < 0$，残差按 $2^m$ 指数放大冲出 $[-1,1]$，引发 `v_loss > 2.0` 剧烈尖峰！

## 2. 三档桌游超参分类推荐表

按 **① 单局步数与单步容错 $\Delta Q$**、**② 有效分支数 $\ln|\mathcal{A}_{\text{eff}}|$**、**③ 随机发牌/骰子方差 $\sigma_Q$** 对号入座：

| 桌游档位与典型代表 | 特征画像（步数 / 分支 / 随机度） | 裸网 / 中小搜索 (`≤2k` sims) `alpha`（退火 / 固定） | `3.0s` 大预算深搜 (`30k~120k` sims) 推荐 `alpha` | 推荐 `beta` / `epochs` | 推荐 `kl_to_leader` 初值（配 `ess_target`） |
|---|---|---|---|---|---|
| **I. 短局强随机小分支**<br>牛头王 `6nimmit` / 海盐折纸 `seasalt` / 政变 `coup` | `10~35` 步，战术暴击 $\Delta Q$ 大，分支 `3~12`，暗牌/盲抽方差高 | `0.040 → 0.015`<br>（固定 `0.022 ~ 0.028`） | **`0.028 ~ 0.035`** | `beta: 1.0 ~ 1.5`<br>`epochs: 1` | `0.06`（`ess_target: 0.88`） |
| **II. 中局战术中分支**<br>璀璨宝石 `splendor` / 花砖物语 `azul` / 七大奇迹对决 `sevenwondersduel` | `40~70` 步，中度容错，分支 `15~45`，公开市场微随机 | `0.030 → 0.012`<br>（固定 `0.018 ~ 0.020`） | **`0.022 ~ 0.030`** | `beta: 0.3 ~ 0.6`<br>`epochs: 2` | `0.045`（`ess_target: 0.88`） |
| **III. 长局大分支刷分重策**<br>勃艮第 `burgundy` / 森林混洗 `forestshuffle` / 工业革命 `brass` / 卡卡颂 `carcassonne` / 自然和弦 `harmonies` / 车票之旅 `tickettoride` / 方舟动物园 `arknova` | `80~200+` 步，单步微利累积 $\Delta Q \sim 0.02\text{--}0.05$，分支 `40~300+`（$\ln|\mathcal{A}|$ 稀释强） | `0.022 → 0.008`<br>（固定 `0.012 ~ 0.015`） | **`0.015 ~ 0.022`** | `beta: 0.5 ~ 1.5`<br>`epochs: 1 ~ 2` | `0.030`（`ess_target: 0.85`） |

> **工程注记**：当前 `KlentConfig` 为标量 `alpha` 时，优先取上表「固定单值 `alpha` 参考」，或在训练中后程通过 `--resume` 分两段按「初值 → 终值」阶梯退火（同步将 `kl_to_leader_min` 设为 `~0.25× alpha_final`）。启动前务必设环境变量 `export DINO_PREFER_FP16=1 DINO_EVAL_CACHE_MAX=128`。

## 3. 标准 CPO-KLENT 生产配置模板（`train_klent.json`）

```json
{
  "network": {
    "type": "token_transformer",
    "d_model": 192,
    "num_layers": 6,
    "num_heads": 6,
    "ffn_dim": 384,
    "attention": "fused",
    "value_pool": "type_pool",
    "anchor_embedding": false
  },
  "training": {
    "algorithm": "klent",
    "klent": {
      "alpha": 0.018,
      "beta": 0.5,
      "epochs": 2,
      "minibatch_size": 4096,
      "q_loss_weight": 1.0,
      "value_loss_weight": 0.5,
      "zero_init_q": true,
      "cpo": {
        "num_followers": 3,
        "kl_to_leader": 0.04,
        "ess_target": 0.88,
        "kl_to_leader_lr": 0.02,
        "kl_to_leader_min": 0.005,
        "kl_to_leader_max": 0.5,
        "leader_episode_ratio": 0.34,
        "matchup_mode": "vs_leader",
        "follower_self_ratio": 0.0,
        "off_policy_weight": 0.75,
        "is_clip": 2.0,
        "follower_loss_weight": 1.0,
        "follower_on_leader_weight": 0.25,
        "follower_alpha_min_scale": 0.5,
        "follower_alpha_max_scale": 2.2,
        "follower_alpha_scales": [0.5, 1.35, 2.2],
        "diversity_coef": 0.02,
        "init_noise_std": 0.02
      }
    },
    "optimizer": { "type": "muon", "momentum": 0.95, "ns_steps": 5 },
    "steps": 5000,
    "episodes_per_step": 1024,
    "batch_size": 4096,
    "learning_rate": 0.0003,
    "lr_schedule": { "type": "cosine", "lr_min": 1e-05, "warmup_steps": 30 },
    "grad_clip_norm": 1.0,
    "weight_decay": 0.0001,
    "compact_replay": { "features_dtype": "float16" },
    "opening_exploration": { "episode_ratio": 0.20, "min_plies": 4, "max_plies": 16, "temperature": 1.25, "uniform_mix": 0.15 },
    "midgame_start": { "episode_ratio": 0.15, "min_plies": 20, "max_plies": 80, "temperature": 0.75, "fork_min_choices": 3, "fork_max_choices": 8 },
    "score_head": { "loss_weight": 0.5, "scale": 30.0 },
    "ema": { "decay": 0.99 },
    "opponent_pool_enabled": true,
    "opponent_pool_self_ratio": 0.80,
    "opponent_pool_size": 24,
    "opponent_pool_target_score": 0.55,
    "inference_precision": "fp16",
    "mcts_eval_overrides": { "simulations": 1000, "c_puct": 1.4, "fpu_reduction": 0.2, "world_cap": 32, "search": {} },
    "selfplay_concurrency": {
      "enabled": true,
      "leaf_batch_size": 1,
      "opponent_pool_max_distinct": 4,
      "evaluator": { "batch_size": 2048, "batch_timeout_us": 30, "max_queue_size": 65536, "intra_op_num_threads": 1, "num_inference_threads": 4 }
    }
  },
  "heuristic_guidance": { "name": "rule_v1", "initial_ratio": 0.0, "hold_steps": 0, "steps": 0, "temperature": 0.0 },
  "runtime": { "workers": 1024, "eval_every": 100, "eval_games": 200, "save_every": 50, "seed": 20261214 }
}
```

## 4. 训练日志症状 → 根因 → 处置速查表

| 日志症状（`klent:` / `cpo:` 段） | 核心数学/工程根因 | 立即处置方案 |
|---|---|---|
| `ent0/ent1` 高位横盘（`>1.8`），`PUCT` 评测 Elo 停滞，棋风软弱不封口 | **撞 QRE 熵地板**：$\alpha_L$ 相对单步胜率差 $\Delta Q / \ln|\mathcal{A}|$ 偏大，次优分支在 $\exp(Q/\alpha_L)$ 下持续分流概率 | 按第 2 节档位将 `alpha` 下调 `30%~50%`（如 `0.03 → 0.015`），或接短程 `c_scale=1.0` Gumbel SFT 破除熵地板 |
| 前 200 步 `ent` 断崖跌破 `0.4`、开局套路锁死，`kl > 0.01` | **早熟坍缩**：热启动不足或 `alpha < \sigma_Q` 过拟合早期噪声，且 `beta` 过小导致单步策略剧变 | 提高初值 `alpha`、`beta` 提至 `0.5~1.5`（配 `epochs: 1`），确认开启 `zero_init_q: true`、`opening_exploration` 与 `midgame_start` |
| `cpo: ess > 0.99`、`jsd < 0.002`、`is_dev < 0.03`，多 Follower 胜率几乎全等 | **Follower 克隆坍缩**：`kl_to_leader` ($\gamma$) 比 $\alpha_L$ 高一个数量级（如 `0.5 vs 0.03`），将 $\alpha_{i,\text{eff}}$ 全部压扁至 $\alpha_L$ | 将 `kl_to_leader` 降至 `1.5×~2.5× alpha`（`0.03~0.06`），开 `ess_target: 0.88` + 非对称 `follower_alpha_scales: [0.5, 1.35, 2.2]` + `diversity_coef: 0.02` |
| `cpo: ess < 0.55`、`f_wr < 0.35`、`is_dev > 0.6`，Leader `q_ev` 下滑 | **Follower 过度漂移**：高温倍率过大或 $\gamma$ 过小，Follower 沦为乱走喂招机器，污染 Off-Policy 分布 | 收紧 `ess_target` 至 `0.88~0.90`（或上调 `kl_to_leader_min`），将最高 `follower_alpha_scales` 从 `>2.5` 压回 `2.0~2.2`，`off_policy_weight` 降至 `0.5` |
| `v_loss` / `q_loss` 突发 `> 2.0` 巨型尖峰，甚至梯度 NaN | **反向递推指数爆炸**：Off-Policy 回传误用了 `min(is_clip=2.0, rho_k)`（$\rho_k \in (1,2]$ 时 $(1-c_k)<0$ 导致 $2^m$ 震荡出界）或 `behavior_logp` 不一致 | 核查回传算子必须严格截断为 **Retrace $c_k = \min(1.0, \rho_k)$** 并对 $v_k \in [-1,1]$ 做凸组合裁剪；确保采样导出与训练使用同一 `behavior_logp` |
| `cpo_gamma` 在 `[min, max]` 间呈数十步慢周期大幅正弦震荡 | **对偶步长超调**：Follower 策略滞后于 $\gamma$ 变化（需数步 SGD 才反映到自弈 `ess`），`kl_to_leader_lr >= 0.10` 在相位延迟下自激震荡 | 将 **`kl_to_leader_lr` 降至 `0.02`**（阻尼时间常数 ~50 步，彻底消除延迟反馈超调） |
| 自弈胜率虚高但 `PUCT` 基准周期性回退，或总抽到远古弱快照虐菜 | **对手池循环遗忘 / 均匀采样低效**：池太小或均匀采样早期菜鸡快照，缺乏针对当前短板的质量配权 | 设 `opponent_pool_size: 20~24`、开启 **`opponent_pool_target_score: 0.55`**（优先抽取对当前 Leader 胜率接近 45% 的高质量难缠历史对手） |
| `1k~2k` sims 评测大幅领先旧网，但 `10 万+` sims 大预算 `PUCT` 显著掉点 | **指数先验过尖锁死深层 PUCT**：$\exp(Q/\alpha_L)$ 将第 4~10 名妙手压至 $P \sim 10^{-6}$，跨不过 `fpu_reduction=0.2` | 上线搜索**必须切为裸 `gumbel`（`m=16, c_scale ≈ 1/(50·alpha)`）**绕开 softmax 压零；面向大搜索的新训任务将 `alpha` 适度放宽至第 2 节「`3.0s` 大预算深搜推荐 `alpha`」 |


## 5. 上线前关键工程协同检查清单

- [ ] **CPO 耦合防坍缩**：`kl_to_leader` 初值设为 `1.5×~2.5× alpha`，启用 `ess_target: 0.85~0.90` + `kl_to_leader_lr: 0.02`；`follower_alpha_scales` 采用非对称档位（如 `[0.5, 1.35, 2.2]`，严禁包含 `1.0`），`diversity_coef: 0.02`。
- [ ] **Retrace 收缩与对称增强顺序**：轨迹反向价值回传严格使用 `c_k = min(1.0, rho_k)`（`is_clip: 2.0` 仅限策略/前向统计，禁入反向递推），且 `behavior_logp` 必须在对称增强（`symmetry_augmentation`）**之前**由采样策略精确记录或同步置换。
- [ ] **Muon 优化器分组**：融合 QKV 投影拆分为 `3×[D, D]` 独立做 Newton-Schulz 正交化；所有 1D LayerNorm/bias 及 CPO `RoleConditionedFiLM` 条件调制层划归 **0 weight decay** 的 AdamW 组。
- [ ] **对手池与单波融合吞吐**：`opponent_pool_size: 20~24` 配 `opponent_pool_target_score: 0.55` 及 `opponent_pool_max_distinct: 4`；自弈评估器启用单波融合 `cpo_PlayWave` ONNX（`evaluator.batch_size` 取 2 的整次幂 + `DINO_PREFER_FP16=1`）。
- [ ] **完整数学推导与证明**：详见同目录 [reference.md](reference.md)（§1–§5）。
