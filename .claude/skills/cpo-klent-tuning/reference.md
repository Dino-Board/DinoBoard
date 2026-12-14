# CPO-KLENT 数学理论推导、动力学证明与工程协同详参

本文档为 `cpo-klent-tuning` 的理论与实现参考，严格对应 DinoBoard `training/klent.py`、`training/cpo.py`、`training/optimizer.py`、`training/opponent_pool.py` 与 C++ 单波融合自弈评估器实现。

---

## 原理 1：KLENT 闭式更新与 $(\alpha_L, \beta)$ 不动点解耦定理

在每个合法动作集 $\mathcal{A}(s)$ 上，Leader 每步求解带熵正则 $\alpha_L > 0$ 与逆向 KL 信任域 $\beta > 0$ 的闭式镜像下降子问题：
$$\pi'_L(\cdot \mid s) = \arg\max_{\pi' \in \Delta(\mathcal{A}(s))} \sum_{a \in \mathcal{A}(s)} \pi'(a \mid s)\, Q_L(s, a) + \alpha_L \mathcal{H}\big(\pi'(\cdot \mid s)\big) - \beta\, D_{\text{KL}}\!\big(\pi'(\cdot \mid s) \,\|\, \pi_L(\cdot \mid s)\big)$$

### 1.1 单步闭式解与不动点 $\beta$ 完全抵消证明
引入归一化拉格朗日乘子对 $\pi'(a \mid s)$ 求一阶驻点：
$$Q_L(s, a) - \alpha_L \big(\ln \pi'_L(a \mid s) + 1\big) - \beta \Big(\ln \frac{\pi'_L(a \mid s)}{\pi_L(a \mid s)} + 1\Big) - \lambda(s) = 0$$
合并 $\ln \pi'_L(a \mid s)$ 项（记网络原始对数几率 $\ell_L(s,a) = \ln \pi_L(a\mid s) + C(s)$），即得单步改进分布：
$$\pi'_L(a \mid s) \propto \pi_L(a \mid s)^{\frac{\beta}{\alpha_L + \beta}} \exp\!\left(\frac{Q_L(s, a)}{\alpha_L + \beta}\right) = \mathrm{softmax}_{\mathcal{A}(s)}\!\left(\frac{\beta\, \ell_L(s, a) + Q_L(s, a)}{\alpha_L + \beta}\right)$$
在对数策略空间中，单步迭代等价于**阻尼系数为 $\eta_{\text{step}} = \frac{\alpha_L}{\alpha_L + \beta}$ 的凸组合收缩映射**：
$$\ln \pi^{(t+1)}_L(a \mid s) = \left(1 - \frac{\alpha_L}{\alpha_L + \beta}\right) \ln \pi^{(t)}_L(a \mid s) + \frac{\alpha_L}{\alpha_L + \beta} \left(\frac{Q^{(t)}_L(s, a)}{\alpha_L}\right) - \ln Z^{(t)}(s)$$
当策略与动作价值收敛至稳态不动点（$\pi'_L = \pi_L = \pi^*_L,\; Q_L = Q^*$）时，两边同时消去 $\frac{\beta}{\alpha_L + \beta}\ln \pi^*_L(a \mid s)$：
$$\frac{\alpha_L}{\alpha_L + \beta} \ln \pi^*_L(a \mid s) = \frac{Q^*(s, a)}{\alpha_L + \beta} - \ln Z^*(s) \;\Longrightarrow\; \pi^*_L(a \mid s) = \frac{\exp\!\big(Q^*(s, a) / \alpha_L\big)}{\sum_{b \in \mathcal{A}(s)} \exp\!\big(Q^*(s, b) / \alpha_L\big)}$$

### 1.2 核心推论：`alpha` 定渐近上限，`beta` 控收敛稳定域
- **`alpha`（稳态温度 / QRE 熵地板）**：唯一决定收敛后的量化响应均衡（Quantal Response Equilibrium）锐度。$\alpha_L$ 偏大则次优动作永久占据不可消去的概率质量；$\alpha_L$ 过小则早期易坍缩。
- **`beta`（信任域阻尼 / 步长倒数）**：在不动点中**精确抵消为零**，完全不改变最终策略上限！但在两人零和博弈动力学中，Last-Iterate 单调收敛判据要求 $\alpha_L(\alpha_L + 2\beta) > \|R\|_2^2 / 4$：这意味着当我们需要压小 $\alpha_L$ 以追求更高渐近棋力时，只需**成比例调大 $\beta$（如 `0.3 → 1.0~1.5`）**即可维持单步策略 `kl` 在 `0.0012 ~ 0.0020` 的低方差稳定域内。

---

## 原理 2：`alpha` 的物理量纲与跨桌游标度律

DinoBoard 全程采用纯终局胜负回报 $z \in [-1, +1]$（胜 $+1$、负 $-1$、和 $0$）监督 $Q_L(s,a)$。因此：
- **`alpha` 的精确物理量纲**：等同于**单步走次优动作引起的终局期望回报折损** $\Delta Q(s) = Q^*(s, a^*) - Q^*(s, a_2) = 2\,\Delta \text{WR}(s) \in [0, 2]$（即单步掉 $1\%$ 胜率对应 $\Delta Q = 0.02$）。

### 2.1 上下界标度不等式推导
1. **稳态可辨识上界（防撞熵地板）**：设局面 $s$ 存在 $1$ 个最优动作 $a^*$ 及约 $|\mathcal{A}_{\text{eff}}(s)|$ 个价值落后 $\Delta Q$ 的近似有效竞争分支。若要求稳态下最优动作以高置信度胜出全体次优分支之和（取奇偶比 $\frac{\pi^*_L(a^*\mid s)}{\sum_{a\neq a^*}\pi^*_L(a\mid s)} \ge e^2 \approx 7.39$，即 $\pi^*_L(a^*\mid s) \gtrsim 88\%$）：
   $$\frac{\exp\big(Q^*(s,a^*)/\alpha_L\big)}{|\mathcal{A}_{\text{eff}}(s)| \exp\big((Q^*(s,a^*) - \Delta Q)/\alpha_L\big)} \ge e^2 \;\Longleftrightarrow\; \frac{\Delta Q}{\alpha_L} - \ln |\mathcal{A}_{\text{eff}}(s)| \ge 2 \;\Longleftrightarrow\; \alpha_L \lesssim \frac{\Delta Q}{2 + \ln |\mathcal{A}_{\text{eff}}(s)|}$$
2. **早期防噪锁死下界**：纯终局 MC 监督在训练前中期对动作价值的估计含不可约方差 $\sigma_Q(s,a)$。若 $\alpha_L \le \sigma_Q$，单次抽样幸运回报 $\varepsilon_Q \sim \sigma_Q$ 会被 $\exp(\varepsilon_Q/\alpha_L)$ 指数放大，引发自证预言式早熟坍缩。故可行窗口为：
   $$\sigma_Q < \alpha_L \lesssim \frac{\Delta Q}{2 + \ln |\mathcal{A}_{\text{eff}}(s)|}$$

### 2.2 三大桌游特征对 `alpha` 的定量塑形
1. **单局步数 $T$ 与单步容错率 $\Delta Q$**：短局战术博弈（牛头王/政变，$T \approx 15\text{--}30$）单步失误常直接暴毙（$\Delta Q \sim 0.15\text{--}0.40$），容许较大 $\alpha_L$（`0.025~0.040`）；而 `100~200` 步的刷分欧式重策（勃艮第/方舟/森林混洗/工业革命）胜负由几十次 $1\text{--}2$ 分微利累积而成，单步 $\Delta Q \sim 0.02\text{--}0.05$，若仍用 `0.03` 则 $\Delta Q / \alpha_L \approx 1$，模型永远学不会精细收官！
2. **有效分支数 $|\mathcal{A}_{\text{eff}}(s)|$ 的对数稀释**：当合法动作从 `6` 增至 `150` 时，分母 $2 + \ln|\mathcal{A}_{\text{eff}}|$ 从 `3.8` 膨胀至 `7.0`；相同 $\Delta Q$ 下大分支游戏必须把 `alpha` 额外压低约 `45%` 才能阻止概率质量被上百个平庸分支稀释。
3. **发牌/骰子随机度 $\sigma_Q$**：强随机暗牌游戏单局结果信噪比低（$\sigma_Q$ 高），需以较高初值 `alpha`（`0.035~0.040`）配合大 `beta`（`1.0~1.5`）起步，待 $Q$ 头与 `score_head` 表征成熟后再退火至终值。

### 2.3 CPO 压低 `alpha` 30% 的机制、指数先验锐度真相与下游搜索衔接
- **为何 CPO 允许更低 Leader `alpha`**：单策略 KLENT 中 $\pi_L$ 既要冲胜率又要自己维持高熵探索，压低 $\alpha_L$ 极易陷入局部套路锁死；CPO-KLENT 中高温 Follower（$s_i = 1.35, 2.2$）持续替 Leader 试探高熵变招，并通过 Off-Policy Retrace 更新 $Q_L$，使 Leader 可安全地将 `alpha` 比单策略基线压低 **~30%**。
- **指数玻尔兹曼先验 vs MCTS 多项式访问先验（实测反直觉避坑）**：
  - 传统 AlphaZero / PUCT 网络蒸馏的是搜索访问计数 $N(s,a) \propto P(s,a) / (1 + \Delta Q)$（对价值差呈**多项式缓降**，外加根节点噪声/温度），先验熵实际上相当高；而 CPO-KLENT 的不动点 $\pi^*_L(a\mid s) \propto \exp(Q^*(s,a)/\alpha_L)$ 是**指数锐化**（$\alpha_L = 0.02 \implies \text{Logit}(a) \approx 50\, Q^*(s,a)$）！
  - `splendor_tok` 2,383 个真实对局局面实测对比：MCTS 旧网全局平均熵 $H = 1.350$，$\Delta\text{Logit}_{1-2} = 1.31$，$\text{Logit}_{\max-\text{med}} = 4.78$；而 $\alpha_L = 0.02$ 的 CPO-KLENT 新网全局平均熵仅 **$H = 0.869$**（标准中盘中位熵低至 **`0.611`**，Top-1 概率达 **`74.0%`**，$\Delta\text{Logit}_{1-2} = 2.68$，$\text{Logit}_{\max-\text{med}} = 12.71$，次优候选先验概率被指数压至 $e^{-12.7} \approx 3\times 10^{-6}$）。注意训练日志里的 `ent0` 混入了开局/中盘随机探索前缀与高熵残局均值，标准中盘的真实先验比日志 `ent0` 还要尖锐约 `30%`。
- **与不同推理预算及 Gumbel `c_scale` 的精确衔接**：
  1. **裸网直出（`sims=1`）或中小搜索（`100 ~ 2,000` sims）**：浅树无法纠偏平缓先验，偏尖锐的 `alpha`（如中分支 `0.015~0.020`、大分支 `0.010~0.015`）能避免在平庸分支上浪费少量模拟数（实测 `alpha=0.02` 新网在 `2,000` sims 下对高熵 MCTS 旧网胜率达 `55%~60%`）。仅当高噪声游戏被迫用极高 `alpha`（`>0.035`）训练且最终需 `sims=1` 裸网部署时，才需考虑短程 Stage 2 Gumbel SFT（`c_scale=1.0`）锐化。
  2. **上线 `3.0s` 大预算深树搜索（`3 万 ~ 12 万+` sims）——切忌过度压低 `alpha`**：
     - **PUCT 锁死陷阱**：当 $\alpha_L \le 0.02$ 时，排名第 4~10 的深层战术妙手 softmax 概率仅 $10^{-4}\sim 10^{-6}$，哪怕给到 $N=120,000$（$\sqrt{N}\approx 346$），PUCT 探索项 $c_{\text{puct}} P \sqrt{N}$ 也跨不过 `fpu_reduction = 0.20` 的门槛，导致深树被过尖先验永久锁死（实测 `120k` PUCT 下新网反输高熵旧网 `-48.5 Elo`）。
     - **裸 Gumbel 解锁与推荐温度**：上线大搜索**必须采用裸 `gumbel`**——其根节点直接对**原始 Logit**（未经 softmax 指数压零）加 Gumbel 噪声取 top-$m$（`m=16`）做 Sequential Halving 强制分摊访问，实测在 `111k` sims 下相对 PUCT 直接追回 **`+40 Elo`**！同时，若训练目标就是配 `3.0s` 大搜索冲上限，**训练期应保持略温和的 `alpha`（中分支 `0.022 ~ 0.030`，大分支重策 `0.015 ~ 0.022`，不要再往 `<0.015` 压）**；对已训好的过尖模型，亦可在推理期对先验 Logit 除轻度温度 $T \approx 1.3\text{--}1.8$ 拓宽深层树视野。
  3. **`alpha` 与 Gumbel `c_scale` 的量纲恒等式（$\alpha_L \cdot c_{\text{visit}} \cdot c_{\text{scale}} \approx 1$）**：Gumbel 混合打分 $\text{logit}(a) + g(a) + (c_{\text{visit}} + N_{\max}) c_{\text{scale}} \hat{Q}(a)$ 要求价值项系数与网络 Logit 跨度 $1/\alpha_L$ 同量纲。在默认 $c_{\text{visit}}=50$ 下，$\alpha_L \approx 0.02$（$1/\alpha_L = 50$）天然与 **`gumbel_c_scale = 1.0`** 达成 1:1 量纲对齐（实测 `c ∈ [0.5, 2.0]` 呈极宽平顶）；而高熵 MCTS 训练网因 Logit 跨度仅约一半（$\Delta\text{Logit}_{1-2} = 1.31$ vs $2.68$，比值 `0.49`），上线裸 Gumbel 往往需配 **`gumbel_c_scale = 0.5`** 才不会让价值项淹没平缓先验。


---

## 原理 3：CPO Follower 双 KL 有效温度坍缩陷阱与 Rényi-2 ESS 自适应对偶

在 CPO-KLENT 中，第 $i$ 个 Follower（名义温度 $\alpha_i = s_i \alpha_L$，信任域 $\beta$，向 Leader 耦合系数 $\gamma = \texttt{kl\_to\_leader} > 0$）每步求解双 KL 正则优化问题：
$$\pi'_{F_i}(\cdot \mid s) = \arg\max_{\pi' \in \Delta(\mathcal{A}(s))} \sum_{a} \pi'(a \mid s)\, Q_{F_i}(s, a) + \alpha_i \mathcal{H}(\pi') - \beta\, D_{\text{KL}}(\pi' \,\|\, \pi_{F_i}) - \gamma\, D_{\text{KL}}(\pi' \,\|\, \pi'_L)$$

### 3.1 稳态有效温度精确推导（$\alpha_{i,\text{eff}}$ 定理）
对 $\pi'(a \mid s)$ 求一阶驻点，整理对数项即得单步闭式解：
$$\pi'_{F_i}(a \mid s) \propto \pi_{F_i}(a \mid s)^{\frac{\beta}{\alpha_i + \beta + \gamma}}\, \pi'_L(a \mid s)^{\frac{\gamma}{\alpha_i + \beta + \gamma}} \exp\!\left(\frac{Q_{F_i}(s, a)}{\alpha_i + \beta + \gamma}\right)$$
当系统进入稳态不动点（$\pi'_{F_i} = \pi_{F_i} = \pi^*_{F_i}$，且共享真实终局价值 $Q^*_{F_i} = Q^*_L = Q^*$，同时代入 Leader 稳态 $\ln \pi^*_L(a \mid s) = \frac{Q^*(s,a)}{\alpha_L} - \ln Z^*_L(s)$）时，两侧消去 $\frac{\beta}{\alpha_i + \beta + \gamma}\ln \pi^*_{F_i}(a \mid s)$（注意：**$\beta$ 再次精确抵消**）：
$$\frac{\alpha_i + \gamma}{\alpha_i + \beta + \gamma} \ln \pi^*_{F_i}(a \mid s) = \frac{1}{\alpha_i + \beta + \gamma}\left(1 + \frac{\gamma}{\alpha_L}\right) Q^*(s, a) + C(s)$$
两边同乘 $\frac{\alpha_i + \beta + \gamma}{\alpha_i + \gamma}$，得到玻尔兹曼分布 $\pi^*_{F_i}(a \mid s) \propto \exp\!\big(Q^*(s, a) / \alpha_{i,\text{eff}}\big)$，其中 **Follower 真实稳态有效温度** 为：
$$\alpha_{i,\text{eff}} = \alpha_L \cdot \frac{\alpha_i + \gamma}{\alpha_L + \gamma} = \alpha_L \cdot \frac{s_i + \gamma / \alpha_L}{1 + \gamma / \alpha_L}$$

### 3.2 克隆坍缩陷阱（为何旧版 `kl_to_leader = 0.5` 彻底失效）
由上式可见，无量纲比值 $r = \gamma / \alpha_L$ 直接支配了名义温度倍率 $s_i$ 向 $1.0$ 的压缩程度：
- **错误配置（量纲失配）**：若 $\alpha_L = 0.03$ 而沿用 $\gamma = 0.5$，则 $r = \gamma / \alpha_L = 16.67$。名义上跨度达 4 倍的探索谱 $s_i \in [0.5, 2.0]$，其真实有效温度倍率被压扁至：
  $$\frac{\alpha_{\text{eff}}}{\alpha_L} \in \left[\frac{0.5 + 16.67}{1 + 16.67},\; \frac{2.0 + 16.67}{1 + 16.67}\right] = \mathbf{[0.972,\; 1.057]}$$
  所有 Follower 与 Leader 的有效温度差不足 $6\%$！在有限采样噪声下迅速坍缩为同一策略（实测日志 `jsd = 0.0007`、`ess = 0.998`，完全丧失多策略耦合探索能力）。
- **正确配置（同量纲法则）**：**`kl_to_leader` 必须与 `alpha` 同量纲，初值设为 `1.5× ~ 2.5× alpha`（即 $r \approx 1.5\text{--}2.5$）**。例如 $\alpha_L = 0.02, \gamma = 0.04$（$r = 2.0$）时，配合非对称倍率 **`follower_alpha_scales = [0.5, 1.35, 2.2]`**（**严禁包含 `1.0`**，否则 $s_i=1$ 的 Follower 恒有 $\alpha_{i,\text{eff}} \equiv \alpha_L$ 纯浪费算力），真实有效倍率为 $[0.83\times, 1.12\times, 1.40\times]$，兼顾低温精算压榨与高温破局试探。

### 3.3 Rényi-2 散度、ESS 与慢阻尼对偶自适应（`kl_to_leader_lr = 0.02`）
为在不同游戏和不同训练阶段自动锁定理想探索半径，考察 Follower 采样分布 $\pi_{F_i}$ 对 Leader 目标分布 $\pi_L$ 的重要性权重 $w(a\mid s) = \frac{\pi_L(a\mid s)}{\pi_{F_i}(a\mid s)}$。其归一化有效样本量（Effective Sample Size）与 **Rényi-2 散度** $D_2(\pi_L \,\|\, \pi_{F_i}) = \ln \mathbb{E}_{a \sim \pi_{F_i}}[w(a\mid s)^2]$ 存在精确恒等关系：
$$\text{ESS}(\pi_L \,\|\, \pi_{F_i}) = \frac{\big(\mathbb{E}_{\pi_{F_i}}[w]\big)^2}{\mathbb{E}_{\pi_{F_i}}[w^2]} = \frac{1}{\sum_{a \in \mathcal{A}(s)} \frac{\pi_L(a\mid s)^2}{\pi_{F_i}(a\mid s)}} = \exp\!\big(-D_2(\pi_L \,\|\, \pi_{F_i})\big) \in (0, 1]$$
对偶控制器在每步训练后按实测批均 $\widehat{\text{ESS}}_t$ 对 $\gamma_t$ 做对数空间乘法积分反馈：
$$\gamma_{t+1} = \mathrm{clip}\!\Big(\gamma_t \cdot \exp\!\big(\eta_\gamma \, (\text{ESS}_{\text{target}} - \widehat{\text{ESS}}_t)\big),\; \gamma_{\min},\; \gamma_{\max}\Big)$$
- **目标水位 `ess_target: 0.85 ~ 0.90`**：对应 $D_2 \approx 0.105 \text{--} 0.163$，既保证 Off-Policy 样本有 $\ge 85\%$ 统计效率喂养 Leader，又留出显著变招空间。
- **为何阻尼步长必须取 `kl_to_leader_lr` ($\eta_\gamma$) `= 0.02`（严禁 `0.10`）**：$\gamma_t$ 改变的只是**当步目标分布 $\pi'_{F_i}$**，神经网络参数 $\theta_{F_i}$ 需经数步梯度更新、导出新 ONNX 并跑完下一轮自弈后才能体现在 $\widehat{\text{ESS}}_{t+\tau}$ 上（存在 $\tau \approx 3\text{--}8$ 步的一阶相位滞后）。线性化二阶延迟系统稳定性判据要求 $\eta_\gamma \cdot \tau \cdot |\partial \text{ESS}/\partial \ln \gamma| < \pi/2$；若取 $\eta_\gamma = 0.10$ 会产生周期约 $30\text{--}50$ 步的大幅欠阻尼自激震荡，而 **`0.02`**（特征时间常数 $\sim 50$ 步）可实现无超调单调锁定。


---

## 原理 4：Off-Policy Retrace $c_k \le 1$ 收缩定理、对称增强与耦合 JSD

### 4.1 为何单步 $\rho_t (Q_L(s_t, a_t) - z_T)^2$ 有偏且扼杀新招
若对 Follower 轨迹直接用终局回报 $z_T$ 做单步重要性加权回归 $\rho_t \big(Q_L(s_t, a_t) - z_T\big)^2$（其中 $\rho_t = \pi_L(a_t\mid s_t)/\mu(a_t\mid s_t)$），会同时犯下两个致命错误：
1. **未来轨迹分布有偏**：$Q_L(s_t, a_t)$ 的真实定义是「在 $s_t$ 走完 $a_t$ 后，**后续步 $k > t$ 按 $\pi_L$ 行棋**的期望回报」；但 $z_T$ 是后续步由高温 Follower $\mu$ 走出来的回报，单步 $\rho_t$ 根本没有修正 $k > t$ 的策略偏差，直接拉偏 Leader 不动点！
2. **低先验好棋梯度被 $\rho_t \ll 1$ 掐断**：当 Follower 发现一手 Leader 先验极低（$\pi_L(a_t\mid s_t) = 10^{-3}$）但实测制胜的妙手时，恰恰在 $t$ 步 $\rho_t \ll 1$，乘在当前步 $Q$ 损失外会把最宝贵的破局信号直接抹零！

### 4.2 Retrace $c_k = \min(1.0, \rho_k)$ 凸收缩证明 vs `min(2.0, rho_k)` 指数爆炸反例
正确的无折扣零和博弈轨迹回传（注意视角翻转符号 $\sigma_{k,k+1} \in \{+1, -1\}$）从终局 $v_T = z_T \in [-1, 1]$ 反向递推（记 $\bar{V}_L(s_k) = \sum_a \pi_L(a\mid s_k) Q_L(s_k, a) \in [-1, 1]$）：
$$q^{\text{ret}}_k = \sigma_{k,k+1}\, v_{k+1}, \qquad v_k = \bar{V}_L(s_k) + c_k \big(q^{\text{ret}}_k - \bar{V}_L(s_k)\big) = (1 - c_k)\bar{V}_L(s_k) + c_k\, q^{\text{ret}}_k$$
并在当前步用**不乘 $\rho_k$ 的常数权重 `off_policy_weight`** 监督 $\big(Q_L(s_k, a_k) - \mathrm{sg}(q^{\text{ret}}_k)\big)^2$（仅对未来步 $k' > k$ 做 $c_{k'}$ 截断修正）！
- **$c_k = \min(1.0, \rho_k) \in [0, 1]$ 严格有界收缩证明**：因 $0 \le c_k \le 1$，上式是 $\bar{V}_L(s_k) \in [-1, 1]$ 与 $q^{\text{ret}}_k \in [-1, 1]$ 的**严格凸组合**！由数学归纳法，$\forall k,\; |v_k| \le (1-c_k)|\bar{V}_L(s_k)| + c_k |v_{k+1}| \le 1$，算子 $\mathcal{R}$ 在 $L_\infty$ 范数下非扩张且向 $Q^{\pi_L}$ 单调收缩，永远不会越界。
- **`c_k = min(is_clip=2.0, rho_k)` 指数爆炸反例**：高温 Follower 在常规局面走主线好棋时，极易连续 $m$ 步出现 $\pi_L(a_k\mid s_k) > \mu(a_k\mid s_k)$ 即 $\rho_k \in (1, 2]$。一旦误用 $c_k = 2$，递推式变为**外推反相放大** $v_k = -\bar{V}_L(s_k) + 2 q^{\text{ret}}_k$（权重 $1 - c_k = -1 < 0$）！哪怕单步估值残差仅 $\delta = 0.05$，连续 $m = 8$ 步常规主线就会被放大 $2^8 = 256$ 倍（$|v_k| > 12$），瞬间制造 `v_loss > 2.0` 巨型尖峰并摧毁 Critic 表征！因此：**反向价值回传必须硬锁 $c_k = \min(1.0, \rho_k)$**（`is_clip = 2.0` 仅可用于单步前向策略比率诊断）。

### 4.3 对称增强前记录 `behavior_logp`、耦合 `logsumexp` JSD 与 FiLM 梯度隔离
1. **对称增强（`symmetry_augmentation`）与 `behavior_logp` 一致性**：采样器必须在自弈落子当刻记录所选动作 $a_t$ 的标量对数概率 $\ln \mu(a_t \mid s_t)$（标量在群变换 $g \in G$ 同步置换 $(s_t, \text{mask}_t, a_t) \mapsto (g\!\cdot\! s_t, g\!\cdot\! \text{mask}_t, g\!\cdot\! a_t)$ 下严格不变），且**必须在对轨迹状态做随机对称变换之前完成轨迹级 Retrace 回传**（或仅置换特征与动作索引而保留标量 `behavior_logp`），切忌在增强后的状态上用漂移后的当前网络重算分母 $\mu$。
2. **数值稳定耦合 JSD 与 FiLM 角色隔离**：多样性正则 $J_{\text{div}} = \text{JSD}(\pi'_L, \pi'_{F_1}, \dots, \pi'_{F_K}) = \mathcal{H}(\bar{\pi}) - \frac{1}{K+1}\sum_{j=0}^K \mathcal{H}(\pi'_j)$ 必须在对数域通过 `log_bar_pi = torch.logsumexp(stack_log_probs, dim=0) - math.log(K + 1)` 计算（避免非法动作 `-inf` 掩码在概率域 `0 * log 0` 产出 `NaN`）。同时：在计算 Follower 向 Leader 靠拢项 $D_{\text{KL}}(\pi'_{F_i} \,\|\, \mathrm{sg}(\pi'_L))$ 与多样性排斥项时，**必须对 Leader 分支做 `detach()`**，确保 `RoleConditionedFiLM`（为 role $0 \dots K$ 生成 $(\gamma_r, \beta_r)$ 仿射调制）仅驱使 Follower 围绕稳定的 Leader 主干散开，绝不反向把 Leader 推离最优均衡。

---

## 原理 5：Muon 优化器、质量加权对手池与单波融合吞吐协同

1. **Muon 优化器矩阵几何分组（`optimizer.type = "muon"`）**：
   - **融合 QKV 拆分正交化**：Transformer 融合投影权重 `in_proj_weight` 形状为 `[3D, D]`，若整体跑 Newton-Schulz 5 步迭代会把 $Q, K, V$ 三个不同子空间混在一起正交化；必须按行切分为 **`3 × [D, D]`** 三个独立方阵分别做谱归一化更新。
   - **1D 参数与 CPO FiLM 零权重衰减**：所有 1D 张量（LayerNorm/RMSNorm 缩放、bias、embedding 标量）以及 CPO 专有的 `RoleConditionedFiLM` 调制参数（初始化为单位恒等映射 $\Delta\gamma=0, \beta=0$）必须划入 **AdamW 且 `weight_decay = 0.0`** 分组，防止 L2 衰减把各 Follower 的角色差异化调制强行拉回零点。
2. **质量加权对手池（防循环遗忘与防虐菜浪费）**：
   - 无搜索自弈极易陷入石头剪刀布式的策略循环。开启 `opponent_pool_enabled: true`、`opponent_pool_self_ratio: 0.80`、**`opponent_pool_size: 20 ~ 24`**；
   - 配合 **`opponent_pool_target_score: 0.55`**：维护当前 Leader 对池内各历史快照的滑窗得分率 $s_j$，按高斯核 $\exp\!\big(-(s_j - 0.55)^2 / 2\sigma^2\big)$ 动态赋权抽样——自动淘汰已被打穿（胜率 $>85\%$）的远古菜鸡快照，集中火力复盘令当前 Leader 仅微胜 $55\%$（或克制当前套路）的高质量对手；同时设 `opponent_pool_max_distinct: 4` 限制单轮并发活跃的对手 ONNX 实例数以节省显存。
3. **单波融合 CPO ONNX 自弈吞吐（`cpo_PlayWave`）**：
   - 共享主干 + `RoleConditionedFiLM(role_id)` 架构允许将 Leader（`role_id=0`）与全部 $K$ 个 Follower（`role_id=1..K`）导出进**同一个融合 ONNX 图**（输入增加 `int64 role_id [B]`）。
   - C++ `BatchEvaluator` 在 `leaf_batch_size = 1`、`workers = 1024` 下将全桌不同角色的推理请求在**同一波 FP16 CUDA Graph 批次**（`evaluator.batch_size = 2048`，严格取 2 的整次幂，`DINO_PREFER_FP16=1`）内一次前向算完，避免切成 $K+1$ 个小 batch 串行调用 ORT，多角色耦合训练吞吐与单模型纯 KLENT 几乎持平；推理发版时固化 `role_id = 0` 折叠常量导出纯净 `model_latest.onnx`，实现**线上零参数、零延迟开销**。
