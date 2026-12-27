---
name: cpo-klent-tuning
description: DinoBoard 无搜索耦合多策略强化学习 CPO-KLENT 超参调优与数学理论手册 — 涵盖 KLENT 闭式不动点解耦、Gumbel 内节点（depth>=1）有界 sigma(Q) 锁死定理与先验平滑度目标律、alpha 物理量纲与三档桌游标度表、CPO Follower 双 KL 有效温度坍缩陷阱与 Rényi-2 ESS 对偶自适应、Off-Policy Retrace c_k<=1 收缩回传防 v_loss 爆炸、耦合 JSD/Muon/对手池/单波融合自弈协同及日志排障。凡涉及配置或调优 train_klent.json、设定 alpha/beta/kl_to_leader/ess_target、衔接 Gumbel/MCTS 3.0s 搜索或排查 KLENT/CPO 训练异常时使用。
---

# DinoBoard CPO-KLENT 超参调优与核心原理速查

CPO-KLENT 将 **KLENT 解析逆向 KL/熵正则** 与 **CPO Leader-Follower 耦合多策略探索** 统一于离散动作桌游纯终局回报 $z \in [-1, 1]$ 自弈（严禁 TD/$\lambda$ 自举）。推理仅导出零额外开销的纯粹 Leader 模型 `model_latest.onnx`。完整数学推导与证明见 [reference.md](reference.md)。

## 1. 四大核心公式与调参第一性原理

1. **Leader 闭式更新与不动点解耦（`alpha` 定上限，`beta` 管步长）**：
   $$\pi'_L(a\mid s) \propto \pi_L(a\mid s)^{\frac{\beta}{\alpha_L+\beta}}\exp\!\left(\frac{Q_L(s,a)}{\alpha_L+\beta}\right) \;\Longrightarrow\; \pi^*_L(a\mid s) \propto \exp\!\left(\frac{Q^*(s,a)}{\alpha_L}\right)$$
   - 不动点处 $\pi'_L = \pi_L = \pi^*_L$，**信任域系数 $\beta$ 完全抵消**！`beta` 仅控制单步更新阻尼（平滑 MC 价值噪声，将单步 `kl` 压在 `0.001~0.002`），**`alpha` 唯一决定渐近量化响应均衡（QRE）的策略锐度与熵地板**。但在有限步训练期，**`beta` 不可盲目拉高**——过高 `beta`（如 `>=1.5`）会将单步策略目标压至 `TARGET_KL ~ 1e-4`，使共享主干上的 `policy_loss` 梯度（`~0.035`）被高方差 MC `q_loss / value_loss / score_loss` 梯度（`~2.5–3.8`）淹没百倍。
2. **`alpha` 的物理量纲与跨游戏标度上下界**：
   - `alpha` 与动作价值差 $\Delta Q(s) = Q^*(s,a^*) - Q^*(s,a_2) \in [0, 2]$（**单步次优动作造成的终局胜率折损**，$z\in\{-1,+1\}$ 下 $1\%$ 胜率差对应 $\Delta Q = 0.02$）同量纲。要求最优动作在稳态中占优且早期不过拟合 MC 噪声 $\sigma_Q$，必须满足：
     $$\sigma_Q < \alpha_L \lesssim \frac{\Delta Q}{2 + \ln |\mathcal{A}_{\text{eff}}(s)|}$$
   - **CPO 降熵红利**：多 Follower 承担高温探索并通过 Off-Policy 喂给 Leader，Leader 无需靠自身高熵防锁死，其 `alpha` **可比单策略 KLENT 压低 ~30%**。
   - **Gumbel 内节点（`depth >= 1`）有界 $\sigma(\hat{Q})$ 锁死定理（`engine/search/net_mcts.cpp`: `gumbel_sigma_q`, `gumbel_interior_edge`）**：
     - **指数锐化与根节点幻觉**：KLENT 不动点 $\pi^*_L \propto \exp(Q^*/\alpha_L)$ 是**指数玻尔兹曼分布**（比蒸馏多项式访问计数 $N \propto P/(1+\Delta Q)$ 的传统 MCTS 网络尖锐得多）。需注意日志全局 `ent0` 存在**双向掩蔽**：既可能因混入探索前缀与高熵残局而偏高（标准单步游戏中盘比 `ent0` 更尖 ~30%），**也可能在含大量窄分支辅助子步（如选支付方式、微步确认、弃牌等仅 1–3 个合法动作）的游戏中被子阶段大幅拉低**（例如全局 `ent0 ≈ 1.26` 看似收敛，实则中盘主行动阶段 `H(mid) > 2.0` 仍处高熵未收敛态）。裸 Gumbel 的 `top-m` Sequential Halving **仅在根节点（`depth = 0`）** 绕开了尖锐 softmax 先验！
     - **内节点 $(1+N_1)$ 抵消与有界抬升**：在**所有内节点（`depth >= 1`，含对手反击与第 2 层起后续变化）**，`gumbel_interior_edge` 确定性追踪 $\pi' = \operatorname{softmax}(\log \pi_0 + \sigma(\hat{Q}))$（选 $\arg\max_a [\pi'(a) - N(a)/(1+\sum N)]$）。当仅主分支 $a_1$ 被访问 $N_1$ 次时，未访问分支的混合价值差 $v_{\text{mix}} - q(a_1) = \frac{V_{\text{raw}} - q(a_1)}{1 + N_1}$ 以 $1/(N_1+1)$ 衰减，与 $\sigma(\hat{Q})$ 的 $(c_{\text{visit}} + N_1)$ 放大因子**精确抵消**：
       $$\lim_{N_1 \to \infty} \left[\sigma(\hat{Q}_{\text{unvisited}}) - \sigma(\hat{Q}_{a_1})\right] = \frac{c_{\text{scale}}}{2}\bigl(V_{\text{raw}} - q(a_1)\bigr) \in [-c_{\text{scale}}, +c_{\text{scale}}]$$
       不同于 PUCT 无上界的 $\sqrt{N}$ 奖励，Gumbel 对内节点未访问防守/后续手段的抬升**渐近有界（$c_{\text{scale}}=1.0$ 时至多 `~0.5–1.0` logit）**！同时在自弈训练期，过低 `alpha`（$\le 0.020$）也会饿死 `#2..#5` 候选的在策采样（$\pi(a_{3..5}) < 10^{-3}$），导致次优分支 $Q(s,a)$ 欠校准。
     - **实证铁证（Splendor & Burgundy）**：
       - **璀璨宝石 `splendor`**：`alpha = 0.020` 收敛至 `Logit(max - med) = 12.71, Top-1 = 74.0%, H = 0.869`（MCTS 基准网为 `Logit(max - med) = 4.78, H = 1.350`）。在 A-B-B-A 对抗 MCTS 基准中，KLENT (`0.020`) 在 **`1 sim` 胜率 `52.5%`**、**`200 sims` 升至 `54.5%`**（根节点 `m=16` 主导），但 **`2,000 sims` 跌回 `50.0%`**、**`111,000 sims` 反跌至 `48.75%`**——因内节点需 $10^4+$ 次访问才能展开 `#3..#4` 战术反击（$\pi' \sim 10^{-4}$）！
       - **勃艮第城堡 `burgundy`**（`N=1,060` 真实局面）：MCTS 基准 `burgundy_2p.onnx` 为 `H_med = 1.416, Top-1 = 48.0%, Logit(max - med) = 1.58`（内节点仅需 `5–15` 次访问即展开 `#2..#5` 应手）；而 `alpha = 0.020` 仅训至 `Step 1,500`（`7.5%` 进度）便已锐化 `2.0×`（`Logit(max - med) = 3.11, Top-1 = 62.2%`），`1 -> 1,000` PUCT sims 零增益！
     - **目标先验平滑度铁律与 `c_scale` 对齐**：凡需挂载 MCTS/Gumbel 搜索（`1k ~ 120k` sims）部署的模型，设定 `alpha` 必须使收敛态满足 **`Logit(max - med) ∈ [1.8, 4.8]`** 且 **`Top-1` 均值 `∈ [45%, 60%]`**（对齐 MCTS 先验平滑度；若试训前中期发现 `Logit(max - med)` 已突破 `2.8 ~ 3.5`，立即按线性标度 $\alpha_{\text{new}} \approx \alpha_{\text{old}} \cdot \frac{\text{max-med}_{\text{cur}}}{\text{max-med}_{\text{target}}}$ 等比上调 `alpha` 并 `--resume`）。搜索期配裸 `gumbel`（`m=16`），按量纲式 $\alpha_L \cdot c_{\text{visit}} \cdot c_{\text{scale}} \approx 1$（$c_{\text{visit}}=50$）设置 `gumbel_c_scale ≈ 0.4 ~ 0.6`（`1-sim` 低 `alpha≈0.02` 模型则配 `c_scale = 1.0`）。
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

| 桌游档位与典型代表 | 特征画像（步数 / 分支 / 随机度） | `1-sim` 裸网直出专用 `alpha` | `3.0s` 大预算深搜部署推荐 `alpha`（目标 `Logit(max-med) ∈ [1.8, 4.8]`） | 推荐 `beta` / `epochs` | 推荐 `kl_to_leader` 初值（配 `ess_target`） |
|---|---|---|---|---|---|
| **I. 短局强随机小分支**<br>牛头王 `6nimmit` / 海盐折纸 `seasalt` / 政变 `coup` | `10~35` 步，战术暴击 $\Delta Q$ 大，分支 `3~12`，暗牌/盲抽方差高 | `0.025 ~ 0.035` | **`0.045 ~ 0.060`** | `beta: 1.5 ~ 2.5`<br>`epochs: 1` | `0.10`（`~2.0× alpha`，`ess_target: 0.88`） |
| **II. 中局战术中分支**<br>璀璨宝石 `splendor` / 花砖物语 `azul` / 七大奇迹对决 `sevenwondersduel` | `40~70` 步，中度容错，分支 `15~45`，公开市场微随机 | `0.020 ~ 0.028` | **`0.036 ~ 0.050`** | **`beta: 0.6 ~ 0.85`**（`<=4M` 小网可取 `0.8~1.2`，`8M/12M/16M` 无论是否带对称增强一律锁 `0.6~0.85` 防策略梯度被淹没）<br>`epochs: 1` | `0.08 ~ 0.09`（`ess_target: 0.88`） |
| **III. 长局重策刷分**<br>勃艮第 `burgundy` / 卡卡颂 `carcassonne` / 自然和弦 `harmonies` / 森林混洗 `forestshuffle` / 工业革命 `brass` / 方舟动物园 `arknova` | `80~450+` 步，单步微利累积 $\Delta Q \sim 0.02\text{--}0.05$，分支 `40~300+` | `0.018 ~ 0.025` | **`0.038 ~ 0.045`**（推荐 `0.04→0.02` 余弦退火） | **`beta: 0.6 ~ 0.85`**（`<=4M` 小网可取 `0.8~1.2`，`8M/12M/16M` 无论是否带对称增强一律锁 `0.6~0.85` 防策略梯度被淹没）<br>`epochs: 1` | `0.08 ~ 0.10`（`ess_target: 0.86 ~ 0.88`） |

> **工程注记**：
> 1. **`alpha_schedule` 原生余弦退火、三段式微调与线上 `PUCT=1.4` 守门铁律（推荐主战路线）**：高 `alpha`（如 `0.040 ~ 0.045`）利于早期防锁死但会把稳态 QRE 上限卡死在噪声平台，因此长训推荐直接开启原生 `alpha_schedule`（例如 `"alpha": 0.040, "alpha_schedule": {"type": "cosine", "alpha_min": 0.015, "hold_steps": 300}`，或中途 `--resume` 用 `"start_step": S0, "end_step": S1` 从当前 `0.030` 余弦退火至底噪 **`alpha_min ≈ 0.015 ~ 0.018`**——**切忌退火到 `0`**，需留非零底噪维持次优动作 $Q$ 校准与 Follower Retrace `ESS`）；退火收官后可直接对原目录原生 `--resume` 切换 `"algorithm": "alphazero"` 接 **~4 `4090 * 天`（`4 * 4090` 下 ~1 天，按 `KLENT : 微调 = 5 : 1` 算力配比）全卡串行 `PUCT-800` 搜索微调**（**严禁在微调或任何 MCTS 训练中设 `selfplay_search: gumbel`，必须固定用带 `root_policy_temperature` + `dirichlet_shaped` 的纯 `PUCT`！** `MuonAdamW` 自动按组名卸载 `klent_q_head` / `cpo_heads` 并完整继承主干动量，配 `"mcts_selfplay_overrides": {"simulations": 800, ...}`、`"target_replay_ratio": 1.2 ~ 1.5` 与 `"lr_schedule": {"type": "cosine", "lr_min": ..., "start_step": S_ft}`），把先验与值头对齐树搜索分布；**最后上线 `3.0s` 搜索调优时，切忌只看 Gumbel 内部扫 `c/m/w` 涨分就直接上线，必须用全新留出种子与等墙钟满配 `PUCT (c_puct=1.4, w_3s*, lb_puct*)` 硬碰硬守门——唯有击败/战平 `PUCT=1.4` 才上 `gumbel`，否则一律由升级了 `w_3s*` / `lb_puct*` 的 `PUCT=1.4` 守门上线！**
> 2. **周期测评深搜铁律（严禁用 `PUCT-64` 浅搜盯 CPO-KLENT 进度）**：
>    - **机理与实证（勃艮第 `Step 14,400 → 19,200` 同种子 200 局配对审计）**：CPO-KLENT 退火中后期的核心增益来自主干表征与长局 Value Head 精细校准；浅搜（`PUCT-64, w=8`）被 1–2 层先验与骰子运气噪声掩盖，在 `16,200 → 17,200 → 18,000` 呈现 **`43.0% → 42.0% → 41.5%` 假横盘/假倒退**（直至 `19,200` 才跳至 `50.0%`），而同一组种子切到 **`PUCT-1000 (w=32)`** 立即展现强劲单调跃升（**`48.0% → 54.5% → 53.0% → 60.5%`**，`+74 Elo`）！加之训练日志周期测评每轮换不同种子（`200` 局 `95% CI ≈ ±7%`），浅搜+换种子极易把真实进步误判为退化。
>    - **配置准则**：重策/随机桌游周期测评 `mcts_eval_overrides` 必须给足搜索量（推荐 **`simulations: 2000 ~ 4000, world_cap: 64`**），并在 `selfplay_concurrency` 中配 **`"eval_leaf_batch_size": 16`**——框架在 `eval_every` 步会自动暂停异步自博弈、吃满 `evaluator.devices` 配置的**全部 GPU**（不受 `3+1` 分卡限制），且局部栈 `EvaluatorPool` 在测评返回时立即析构释放临时 ORT 显存；凡怀疑退步，必须固定**同一组种子 + 大搜索（`≥ 1000~3000 sims`）**跨里程碑回测。
> 3. **显存与 ORT 缓存铁律（`DINO_EVAL_CACHE_MAX`）**：启动前设 `export DINO_PREFER_FP16=1`，但**切忌在 $T \ge 100$ tokens、带 2D `RelationBias` 且 `evaluator.batch_size >= 1024` 的重策大模型上盲目设 `DINO_EVAL_CACHE_MAX=128`**——每个缓存的 ORT Session 会独占 `~1.5–2.0 GiB` 的 `BFCArena` 显存池导致 OOM！应严格按 **`DINO_EVAL_CACHE_MAX = opponent_pool_max_distinct + 2`** 设置（例如 `6` 或保持默认 `8`）。
> 4. **Muon 四档经验基线、EMA 单位与调参诊断顺序**：网络四档默认参数统一以 `dinoboard-new-game-playbook/SKILL.md` 为唯一真源（`epochs: 1` + `minibatch_size: 4096`，`mb ~ 20–30`）。
>    - **EMA 半衰期单位是 `optimizer.step()`（每个 minibatch 更新一次）**：`decay = 0.99 / 0.995 / 0.997` 分别对应 `69 / 138 / 231` 次梯度更新（每轮 21 个 minibatch 时约 `3.3 / 6.6 / 11.0` 轮自弈；因 `ema_net` 直接导出用于下一轮 On-Policy 自弈采样，严禁配 `0.9995+` 导致采样策略严重滞后离线）。
>    - **日志 `ent0 / ent1 / kl` 真实语义与排障顺序**：原生日志 `ent0 = H(pi_old)`、`ent1 = H(pi_imp)`、`kl = KL(pi_imp || pi_old)` **均在当轮拟合前计算**（日志不含拟合后的 `ACTUAL_KL` 或 `POST_KL`，故 `ent1 < ent0` 仅说明解析目标更尖，不代表网络实际已学到）：
>      1. 日志 `kl` 极小（如 `< 2e-4`）且 Q 选招明显强于 Policy 头 → **优先降低 `beta`**（`8M/12M/16M` 取 `0.6~0.85`）拉开解析目标与旧策略距离；
>      2. 日志 `kl` 合理但策略长期学不到 → 抽固定局面做专项诊断重算拟合后 `POST_KL = KL(pi_imp || pi_new)`，若更新后残余距离反而持续变大则**降低 `lr`**，并检查 `score_head.scale` 是否偏小放大了 `s_loss` 主干梯度；
>      3. 多子步游戏全局 `ent0` 看似正常但棋力停滞 → 按动作数分桶单查中盘高分支主行动阶段 `H(mid)` 与 `Top-1`。

## 3. 标准 CPO-KLENT 生产配置模板（`train_klent.json`）

> **注意**：下表参数对应 **S 档（`<=4M`）小网**；8M / 12M / 16M 大网络务必按 §2 注记 4 同步压低 `learning_rate`、提高 `ema.decay` 并匹配游戏真实 `score_head.scale`。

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
      "alpha": 0.040,
      "alpha_schedule": { "type": "cosine", "alpha_min": 0.015, "hold_steps": 300 },
      "beta": 1.0,
      "epochs": 1,
      "minibatch_size": 4096,
      "q_loss_weight": 1.0,
      "value_loss_weight": 0.5,
      "zero_init_q": true,
      "cpo": {
        "num_followers": 3,
        "kl_to_leader": 0.09,
        "ess_target": 0.88,
        "kl_to_leader_lr": 0.02,
        "kl_to_leader_min": 0.01,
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
    "learning_rate": 0.00025,
    "lr_schedule": { "type": "cosine", "lr_min": 1e-05 },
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
    "mcts_eval_overrides": { "simulations": 3000, "c_puct": 1.4, "fpu_reduction": 0.2, "world_cap": 64, "search": {} },
    "selfplay_concurrency": {
      "enabled": true,
      "leaf_batch_size": 1,
      "eval_leaf_batch_size": 16,
      "opponent_pool_max_distinct": 4,
      "evaluator": { "batch_size": 2048, "batch_timeout_us": 30, "max_queue_size": 65536, "intra_op_num_threads": 1, "num_inference_threads": 4 }
    }
  },
  "heuristic_guidance": { "name": "rule_v1", "initial_ratio": 0.0, "hold_steps": 0, "steps": 0, "temperature": 0.0 },
  "runtime": { "workers": 1024, "eval_every": 100, "eval_games": 200, "save_every": 50, "seed": 20261214 }
}
```

> **对手池缓存防爆显存（`opponent_pool_max_distinct` × `evaluator.batch_size` × `DINO_EVAL_CACHE_MAX`）**：
> - **爆显存机理**：C++ `SharedEvaluatorCache` 会为历史对手池中的每个快照缓存独立的 ONNX Runtime `InferenceSession` 及其 `BFCArena` 显存池（`opponent_pool_max_distinct` 仅限制**单步**抽样的不同对手数，跨步旧会话仍驻留于进程级 LRU 缓存）。
> - **大模型单会话开销**：对于 `T >= 100` + 二维 `RelationBias` + 大 `evaluator.batch_size`（如 `1024~2048`，典型如勃艮第 `T=105, batch=2048`）的模型，**单个缓存会话即可常驻 `~1.5–2.0 GiB` 显存**；若照搬小模型的 `DINO_EVAL_CACHE_MAX=128`，当对手池快照累积到 10+ 个（`|P| >= 11`）时会直接撑爆 24GB 自博弈卡（`BFCArena::AllocateRawInternal Failed to allocate memory`）。
> - **配置准则**：在 `selfplay_concurrency` 中设 `opponent_pool_max_distinct: 4`，并将启动环境变量设为 **`DINO_EVAL_CACHE_MAX = opponent_pool_max_distinct + 2`**（例如 `opponent_pool_max_distinct: 4` 时设 **`DINO_EVAL_CACHE_MAX=6`** 或保持默认 `8`），既保证当步活跃的融合 CPO 模型 + 4 个对手池模型 + 周期评测模型 100% 命中缓存，又能通过 LRU 及时淘汰释放旧对手的 `BFCArena` 显存。

## 4. 训练日志症状 → 根因 → 处置速查表

| 日志症状（`klent:` / `cpo:` 段） | 核心数学/工程根因 | 立即处置方案 |
|---|---|---|
| `ent0/ent1` 持续虚高（`>2.2`）且真实局面 `Logit(max-med) < 1.5`、`Top-1 < 40%`，棋风软弱不封口 | **撞 QRE 熵地板**：$\alpha_L$ 偏大（如 `>0.07`），次优分支在 $\exp(Q/\alpha_L)$ 下过度分流概率 | 按第 2 节档位将 `alpha` 适度下调 `20%~35%` 至目标区间（锁定 `Logit(max-med) ∈ [1.8, 4.8]`），若仅需 `1-sim` 裸网部署可压至 `0.020~0.030` |
| 前 200 步 `ent` 断崖跌破 `0.4`、开局套路锁死，`kl > 0.01` | **早熟坍缩**：热启动不足或 `alpha < \sigma_Q` 过拟合早期噪声，且 `beta` 过小导致单步策略剧变 | 提高 `alpha` 至第 2 节深搜档位（`0.04~0.05`）、`beta` 提至 `1.0~2.5`（配 `epochs: 1`），确认开启 `zero_init_q: true`、`opening_exploration` 与 `midgame_start` |
| 中后期 `d_ent_ema > 0` 正熵漂移、对池胜率骤跌（即使 `ent0` 未跌） | **Muon 小批低 SNR 噪声放大**：`minibatch_size <= 2048` 时梯度噪声被 NS 正交化放大到单位谱范数，`ACT_KL` 飙升（如 `>5e-3`） | 保持 `epochs: 1`，将 `minibatch_size` 调至黄金甜点 **`4096`**（`mb ~ 20–30`），且若缩批 $k\times$ 务必按 `~1/sqrt(k)`–`1/k` 同步下调 `lr` 控 `ACTUAL_KL ~ 1e-3..2e-3` |
| 每步 `ent1 < ent0` 但全局 `ent0` 长期横盘/缓升（如 `~1.25`）、对手池 Elo 死锁、纯 Q 头胜率显著高于 Policy 头 | **主干 Policy 梯度被淹没 + 辅助子步掩蔽**：大网络高 `lr` + 高 `beta`（`>=1.5`）+ 小 `score_scale` 致 Policy 梯度被 Value/Q 淹没，`POST_KL >> TARGET_KL` 反向过冲；且低分支辅助子步拉低全局 `ent0` 掩盖中盘 `H(mid) > 2.0` | 按 $1/\sqrt{N}$ 压低 `lr` 至 `1.0e-4~1.2e-4`、`ema.decay` 提至 `0.995~0.997`、`beta` 降至 `0.6~1.0`、`score_head.scale` 对齐真实分差，盯中盘 `H(mid)` 确保 `POST_KL < TARGET_KL` |
| `cpo: ess > 0.99`、`jsd < 0.002`、`is_dev < 0.03`，多 Follower 胜率几乎全等 | **Follower 克隆坍缩**：`kl_to_leader` ($\gamma$) 比 $\alpha_L$ 高一个数量级（如 `0.5 vs 0.03`），将 $\alpha_{i,\text{eff}}$ 全部压扁至 $\alpha_L$ | 将 `kl_to_leader` 降至 `1.5×~2.5× alpha`（如 `0.08~0.10`），开 `ess_target: 0.88` + 非对称 `follower_alpha_scales: [0.5, 1.35, 2.2]` + `diversity_coef: 0.02` |
| `cpo: ess < 0.55`、`f_wr < 0.35`、`is_dev > 0.6`，Leader `q_ev` 下滑 | **Follower 过度漂移**：高温倍率过大或 $\gamma$ 过小，Follower 沦为乱走喂招机器，污染 Off-Policy 分布 | 收紧 `ess_target` 至 `0.88~0.90`（或上调 `kl_to_leader_min`），将最高 `follower_alpha_scales` 从 `>2.5` 压回 `2.0~2.2`，`off_policy_weight` 降至 `0.5` |
| `v_loss` / `q_loss` 突发 `> 2.0` 巨型尖峰，甚至梯度 NaN | **反向递推指数爆炸**：Off-Policy 回传误用了 `min(is_clip=2.0, rho_k)`（$\rho_k \in (1,2]$ 时 $(1-c_k)<0$ 导致 $2^m$ 震荡出界）或 `behavior_logp` 不一致 | 核查回传算子必须严格截断为 **Retrace $c_k = \min(1.0, \rho_k)$** 并对 $v_k \in [-1,1]$ 做凸组合裁剪；确保采样导出与训练使用同一 `behavior_logp` |
| `cpo_gamma` 在 `[min, max]` 间呈数十步慢周期大幅正弦震荡 | **对偶步长超调**：Follower 策略滞后于 $\gamma$ 变化（需数步 SGD 才反映到自弈 `ess`），`kl_to_leader_lr >= 0.10` 在相位延迟下自激震荡 | 将 **`kl_to_leader_lr` 降至 `0.02`**（阻尼时间常数 ~50 步，彻底消除延迟反馈超调） |
| 自弈胜率虚高但 `PUCT` 基准周期性回退，或总抽到远古弱快照虐菜 | **对手池循环遗忘 / 均匀采样低效**：池太小或均匀采样早期菜鸡快照，缺乏针对当前短板的质量配权 | 设 `opponent_pool_size: 20~24`、开启 **`opponent_pool_target_score: 0.55`**（优先抽取对当前 Leader 胜率接近 45% 的高质量难缠历史对手） |
| 退火中后期 `q_ev/v_loss` 正常，但周期 `eval` 胜率看似横盘或微跌（如 `57% → 53% → 51.5%`） | **评测搜索过浅 + 周期换种子采样方差**：浅搜（如 `PUCT-64`）被 1–2 层先验与骰子噪声主导掩盖了 Value Head 深层进步，且周期测评每步更换种子（`200` 局 `95% CI ≈ ±7%`） | 将 `mcts_eval_overrides` 提至 **`simulations: 2000~4000, world_cap: 64`** 并设 `selfplay_concurrency.eval_leaf_batch_size: 16`（原生全卡加速）；排查真伪退步必须用**固定同一组种子 + 大搜索**跨里程碑配对回测 |
| `1~200` sims 胜率领先，但 `2k ~ 11 万+` sims 大搜索（含 Gumbel / PUCT）增益停滞甚至反输高熵旧网 | **内节点有界 $\sigma(\hat{Q})$ 锁死 & 过尖先验（$\alpha_L \le 0.02$）**：Gumbel `top-m` 仅解救根节点；`depth >= 1` 内节点 $\sigma(\hat{Q})$ 抬升渐近有界 $\le c_{\text{scale}}$（`~0.5–1.0` logit），`Logit(max-med) > 6` 时 `#3..#5` 战术反击需 $10^4+$ 访问才展开，且训练期次优分支 $Q$ 欠采样 | 按 $\alpha_{\text{new}} \approx \alpha_{\text{old}} \cdot \frac{\text{max-med}_{\text{cur}}}{\text{max-med}_{\text{target}}}$ 将 `alpha` 上调至第 2 节深搜档位（**`0.038 ~ 0.060`**，使收敛 `Logit(max-med) ∈ [1.8, 4.8]`、`Top-1 ∈ [45%, 60%]`）；对存量过尖模型推理期对先验 Logit 除温度 $T \approx 2.0\text{--}2.5$ 并配裸 `gumbel` |


## 5. 上线前关键工程协同检查清单

- [ ] **CPO 耦合防坍缩**：`kl_to_leader` 初值设为 `1.5×~2.5× alpha`，启用 `ess_target: 0.85~0.90` + `kl_to_leader_lr: 0.02`；`follower_alpha_scales` 采用非对称档位（如 `[0.5, 1.35, 2.2]`，严禁包含 `1.0`），`diversity_coef: 0.02`。
- [ ] **Retrace 收缩与对称增强顺序**：轨迹反向价值回传严格使用 `c_k = min(1.0, rho_k)`（`is_clip: 2.0` 仅限策略/前向统计，禁入反向递推），且 `behavior_logp` 必须在对称增强（`symmetry_augmentation`）**之前**由采样策略精确记录或同步置换。
- [ ] **Muon 优化器分组**：融合 QKV 投影拆分为 `3×[D, D]` 独立做 Newton-Schulz 正交化；所有 1D LayerNorm/bias 及 CPO `RoleConditionedFiLM` 条件调制层划归 **0 weight decay** 的 AdamW 组。
- [ ] **对手池、单波融合吞吐与 ORT 缓存上限**：`opponent_pool_size: 20~24` 配 `opponent_pool_target_score: 0.55` 及 `opponent_pool_max_distinct: 4`；自弈评估器启用单波融合 `cpo_PlayWave` ONNX（`evaluator.batch_size` 取 2 的整次幂 + `DINO_PREFER_FP16=1`）；`$T \ge 100$` + 2D `RelationBias` 大模型严禁设 `DINO_EVAL_CACHE_MAX=128`，锁定 `DINO_EVAL_CACHE_MAX = opponent_pool_max_distinct + 2`（如 `6` 或默认 `8`）防 `BFCArena` 撑爆显存。
- [ ] **完整数学推导与证明**：详见同目录 [reference.md](reference.md)（§1–§5）。
