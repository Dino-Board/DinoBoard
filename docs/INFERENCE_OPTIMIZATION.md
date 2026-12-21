# 推理与算子优化指南（ONNX Export / CUDA Graphs / IoBinding / FP16）

本文档整理 DinoBoard 在神经网络导出（`training/model.py`）与 C++ 批量推理引擎（`engine/infer/batched_policy_value_evaluator.cpp`）侧的核心算子与执行层优化，适用于自弈训练、批量评测（`arena`）与在线服务（`GameSession`）。

---

## 一、ONNX 导出与算子级优化（`training/model.py`）

### 1. 升级至 ONNX Opset 17（原生 `LayerNormalization`）
- `export_onnx()` 与 `export_belief_onnx()` 均升级为 **`opset_version=17`**（此前为 opset 13）。
- Transformer 中的 `nn.LayerNorm` 直接导出为单个原生 `LayerNormalization` 算子，不再拆散为 `ReduceMean / Sub / Pow / Add / Sqrt / Div / Mul / Add` 算子链，大幅减少 CUDA kernel launch 次数并提升图融合率。
- `import_pv_onnx_state_dict()` 同步支持解析 PyTorch ONNX 导出器对相同权重生成的 `Identity` 别名节点，保证权重往返加载无损。

### 2. 融合多头注意力（`network.attention: "fused"`）
- 在配置中设置 `"attention": "fused"` 后，导出阶段通过自定义算子 `com.microsoft::MultiHeadAttention`（`custom_opsets={"com.microsoft": 1}`）触发 ORT CUDA 的 Memory-Efficient / Flash Attention 内核，避免物化 `[B, H, S, S]` 中间注意力矩阵。
- **FP16 8 对齐填充**：定长 token 模型自动将 `num_tokens + 1` 补齐至 8 的倍数（`seq_pad`，变长编码器在输入端对齐），满足 ORT FP16 融合注意力内核的对齐要求；填充位被完全 mask 掉且输出不参与读出。
- **4D 注意力偏置外提（Hoist）**：将 `combined_bias.expand(-1, -1, seq_len, -1)` 从 `_TransformerBlock` 逐层循环外提到 `TokenTransformerPVNet.forward()` 之前只执行一次，消除每层重复 `Expand` 算子。

### 3. `RelationBias` 索引转换合并
- 对图关系编码器（如 `harmonies_tok_v2`、`brass`），`RelationBias` 在导出路径中将连续列的 `relation_key` 与 `relation_links` 合并为**单次连续切片 + 单次 `Cast`**（原先为 `1 + K` 次独立 `Cast`），减少小算子开销。

---

## 二、C++ 推理引擎优化（`BatchedPolicyValueEvaluator`）

位于 `engine/infer/batched_policy_value_evaluator.cpp`，核心改进均针对 NVIDIA CUDA EP 且通过 `dlopen`/`dlsym` 动态解析 `libcudart.so`，**保持 CPU-only 与 macOS 零编译期 CUDA 依赖**。

### 1. `ORT_ENABLE_ALL` + CUDA EP V2 + 每会话独立非阻塞流
- 所有会话默认开启 `GraphOptimizationLevel::ORT_ENABLE_ALL`，充分利用 ORT 的算子融合（如 SkipLayerNorm、BiasGelu、Attention 融合）。
- 通过 `OrtApi` V2 注册 CUDA EP（`SessionOptionsAppendExecutionProvider_CUDA_V2`），每个推理线程持有独立 `SessionState` 与独立非阻塞 CUDA Stream（`cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`），并结合 `cudaHostAlloc` 锁页主机内存（pinned host staging）与 `cudaMemcpyAsync` 降低 H2D / D2H 拷贝延迟。

### 2. 固定显存 `IoBinding` + 分桶 CUDA Graphs
- **固定显存缓冲区**：每个 `SessionState` 按 `(max_batch, input_dim)` 一次性在 GPU 端分配固定的 `d_in / d_policy / d_value` 与对应锁页主机缓冲区，永不重分配，保证已捕获的 CUDA Graph 指针终身有效。
- **2 的幂分桶（Bucketed Batch Shapes）**：
  - `cuda_graph_batch_bucket(batch_n, max_batch)` 将实际批大小向上圆整到 `{4, 8, 16, 32, ..., max_batch}`（零填充开销不超过 2×）。
  - 既覆盖高并发自弈大 batch，也直接覆盖 Gumbel / 交互式在线对弈的小 batch（1, 2, 4, 8），避免退回普通 `Run()`。
- **热点形状触发与上限保护**：
  - 同一 `(bucket_batch, seq_len)` 命中 **`kCaptureAfterHits = 4`** 次后才触发 CUDA Graph 捕获（单会话上限 **`kMaxGraphsPerSession = 64`**），冷门/尾部形状走 `gpu_graph_id = -1` 常规路径，避免显存膨胀。
- **进程级读写锁解决并发捕获冲突**：
  - ORT 默认使用 `cudaStreamCaptureModeGlobal`，任意线程捕获期间不允许其他线程/设备并发调用 CUDA/cuBLAS API。
  - 引擎使用进程级 `std::shared_mutex`：仅在首次捕获某新形状时持写锁（`unique_lock`），稳态回放与普通推理均持读锁（`shared_lock`），多线程完全并发无阻塞。
- **单卡默认开启（实测提速 1.9–4.4×），多卡自动关闭**：
  - 单 GPU 环境下默认启用 CUDA Graphs；多 GPU（`devices.size() > 1`）下因跨卡全局捕获序列化会拖累吞吐，默认自动关闭 CUDA Graphs（仍保留 `ORT_ENABLE_ALL`），需要时可通过环境变量强制覆盖。

### 3. 透明 FP16 Sidecar 与 Opponent Pool FP16 缓存
- **训练期 FP16**：配置 `training.inference_precision: "fp16"` 时，导出自动生成 `models/fp16/<name>.onnx`（FP32 I/O + FP16 内部算子），checkpoint 与 SGD 仍保持 FP32；`training/pipeline.py` 同时为 opponent pool 缓存 FP16 模型。
- **推理/服务期透明查找（`DINO_PREFER_FP16=1`）**：
  - 当环境变量 `DINO_PREFER_FP16=1` 且使用 CUDA EP（非纯 CPU、非 TensorRT）时，`resolve_preferred_model_path()` 自动检查同目录下是否存在 `<dir>/fp16/<model>.onnx` 且其 `mtime >= 源 FP32 模型`。
  - 存在时无缝切换至 FP16 模型，**外部配置路径、校验和（SHA256）与代码调用方式完全不变**。

### 4. TensorRT EP V2（FP16 默认开启）
- 使用 `--providers tensorrt,cuda,cpu` 时（仅限静态特征维度 `[batch, features]` 模型），通过 TensorRT V2 自动构建 `1..max_batch` 动态 profile（`opt_batch = min(max_batch, 32)`、`trt_builder_optimization_level = 3`）。
- 默认开启 **`trt_fp16_enable = 1`**，引擎与 timing cache 缓存在模型同目录 `trt_cache_fp16/`（关闭 FP16 时为 `trt_cache/`），多推理线程共享缓存。

---

## 三、环境变量速查

| 环境变量 | 默认值 | 适用 Provider | 说明 |
| --- | --- | --- | --- |
| `DINO_DISABLE_CUDA_GRAPH` | 未设置（`0`） | `cuda` | 设为 `1` 时强制关闭 CUDA Graphs（排障或回归对比用） |
| `DINO_ENABLE_CUDA_GRAPH` | 未设置（`0`） | `cuda` | 设为 `1` 时在多 GPU 模式下也强制启用 CUDA Graphs |
| `DINO_PREFER_FP16` | 未设置（`0`） | `cuda` | 设为 `1` 时自动优先加载同目录 `fp16/<model>.onnx` sidecar |
| `DINO_TRT_FP16` | 开启（`1`） | `tensorrt` | 设为 `0` 时关闭 TensorRT FP16 精度（回退 FP32） |

---

## 四、每游戏模型与线上最优搜索参数记录规范（Single Source of Truth）

所有游戏（无论是否包含仓库内置 `web/` 网页前端）的发版权重与**线上 `3.0s` 最优搜索参数**统一沉淀在主仓库各自游戏目录 `games/<game>/` 下，确保任何人单独拉取 `DinoBoard` 主仓库即可获得完整的线上最优推理配置，同时与内置网页端的轻量试玩配置彻底解耦。

### 1. 模型文件真源：`games/<game>/model/`
- **固定文件布局**（带信念网的 2 人游戏共 4 个文件；无信念网则 2 个）：
  - `games/<game>/model/<variant>_2p.onnx`（FP32 主模型，供外部路径配置、SHA256 校验与 CPU 回退）
  - `games/<game>/model/fp16/<variant>_2p.onnx`（FP16 sidecar，FP32 I/O + FP16 内部算子）
  - `games/<game>/model/<variant>_belief_2p.onnx`（FP32 信念网络，如适用）
  - `games/<game>/model/fp16/<variant>_belief_2p.onnx`（FP16 信念网络 sidecar，如适用）
- **生成与时间戳约束**：
  - FP16 sidecar 统一由 `training.model.convert_onnx_fp16(src, dst)`（`keep_io_types=True`）生成或从 `runs/<run>/models/fp16/` 同步；
  - 必须保证 `mtime(fp16/<name>.onnx) >= mtime(<name>.onnx)`，确保线上开启 `DINO_PREFER_FP16=1` 时 `resolve_preferred_model_path()` 自动命中 FP16；
  - **原子落盘 + 保持 git 干净**：先写 `.tmp` 再 `os.replace`，不要在主仓库 `games/<game>/model/` 留 `.bak*` 文件（备份请放 `/tmp/`）；同步完成后必须用 `dinoboard_engine.GameSession` 做一次 CUDA + FP16 推理冒烟。

### 2. 线上 `3.0s` 最优搜索参数唯一记录文件：`games/<game>/config/online_search.json`
- **硬性规定（由 `tests/framework/test_online_search_config.py` 自动门禁校验）**：
  1. **每个游戏必须在其 `games/<game>/config/` 目录下维护独立的 `online_search.json`**，完整记录该游戏线上 `3.0s/步` 最优部署搜索参数：
     - `target_move_budget_sec`（默认 `3.0`）、`reference_hardware`（标定基准硬件，如 RTX 4070 Ti SUPER FP16 / 9950X3D CPU）与 `default_profile`；
     - `profiles.<name>`：支持同一游戏下记录多个已发版模型的各自最优参数（例如 `splendor` 下 `tok_mcts` 使用 `gumbel_c_scale=0.5`，而 `tok_klent` 对应 `splendor_tok_klent_2p.onnx` 使用 `gumbel_c_scale=1.0`；`harmonies` 下区分 `side_b` 与 `side_a`）；
     - 每个 profile 明确标注 `status`（`tuned_3s_gumbel` / `calibrated_3s_gumbel` / `timed_puct_baseline`）、`variant`、`model`（及可选 `belief_model`）、预算模式 `budget_mode`（Gumbel 固定模拟数 `"fixed_simulations"` + `simulations_3s` + `time_limit_ms: 0`；定时 PUCT `"wall_clock_ms"` + `time_limit_ms: 3000`）、**`gpu.leaf_batch_size` 与 `cpu.leaf_batch_size`（及标定 `sims_per_sec`）**、`world_cap`、`c_puct`、`fpu_reduction`、`opponent_selection`、`search` 算法块，以及残局求解器开关 `endgame_solver`（如 Carcassonne `solve_endgame` 牌袋 `<=4` 限时 `2200ms`，Splendor 暗扣牌下必须关闭 `tail_solve`）。
  2. **仓库内置网页端 `games/<game>/config/web.json` 严禁混入大预算或并行切片搜索**：
     - 内置网页端运行在单会话/无 GPU 叶批并行的轻量环境，`web.json`（`web_expert` / `web_casual` / `analysis`）**统一固定使用稳健的 `simulations: 100` 单叶纯 `PUCT`（`search: {}`）**，不启用 `gumbel_batch_slices` 等并行机制，杜绝网页端卡顿或低模拟数 Gumbel 退化。
  3. **`games/<game>/config/mcts.json`** 继续作为 `mcts_profile.py` 的基线共享参数（同时供 `bga-dinoboard` 等外部桥接器按需读取默认 `c_puct` / `world_cap` / `search`）。

### 3. 发版同步流
1. 训练 / 搜索调优定型 → 先原子更新主仓库 `DinoBoard/games/<game>/model/`（含 `fp16/`）与 **`games/<game>/config/online_search.json`**（及 `mcts.json` 基线），跑通 `pytest tests/framework/test_online_search_config.py` 与 CUDA FP16 冒烟后提交 git；
2. 需要上线时 → 将上述 `model/`（含 `fp16/`）与 `config/` 原子同步至独立线上目录（如 `DinoBoard-service/games/<game>/`），并确保外部桥接器（如 `bga-dinoboard`）与 `online_search.json` 中的 `leaf_batch_size`、`sims_per_sec`、`search` 一致。

---

## 五、线上高预算等时间搜索参数调优 SOP 与实战心得

针对已完成训练的推理模型，在上线部署前统一遵循以下 **四阶段等墙钟时间调优流程**（工具链：`scripts/arena_utils.py` + `dinoboard_engine.run_concurrent_arena_batch`），确保调优结果真实反映线上对局强度而非纸面低模拟数假象：

### 1. 四阶段标准流程

| 阶段 | 目标 | 赛制与样本量 | 关键原则 |
| --- | --- | --- | --- |
| **Phase 1：真实 GPU 吞吐校准** | 测出各算法 / `leaf_batch_size` 单桌实测中位耗时（ms/move） | `calibrate_agent`（CUDA + `DINO_PREFER_FP16=1`） | 按真实单步耗时折算**等墙钟时间**的模拟数配额（例如 4000 sims `turn_gumbel` ≈ 4750 sims `puct` ≈ 1350 sims 旧 `gumbel lb=8`），绝不做不等时间对比 |
| **Phase 2：中低预算广筛** | 淘汰明显落后的算法族与极端超参 | 100 局/组（50 组同种子交换先后手） | 快速排掉量级差距（如 `turn_beam` `-131 Elo`），保留前 3~5 个有潜力的算法与单因子方向 |
| **Phase 3：高预算等时间单因子消融** | 在线上目标时间/模拟预算下验证单因子与缩放规律 | 100 局/组，**更换全新种子段**（防过拟合 Phase 2） | 重点复验 `world_cap`、`gumbel_num_considered`、`gumbel_c_scale`、`leaf_batch_size` 与最强竞品算法（如 `puct`） |
| **Phase 4：200 局冠军决赛与终审验收** | 叠加正向因子，与最强竞品及旧线上基准正面决战 | **200 局/组（100 组同种子交换先后手）**，换新种子段 | 用 `paired_score_stats` 算配对 95% CI（200 局可将半宽压至 `±5.2%~5.8%`），短批次（3~4 组/轮）动态剪枝，避免把整晚算力浪费在已被证伪的参数分支上 |

### 2. 配对赛制与统计规范
- **强制同种子交换先后手**：每个种子 `s` 成对生成 `[cand, opp]` 与 `[opp, cand]` 两局，`run_concurrent_arena_batch` 以 `task["seed"]` 初始化对局 RNG，保证每对两局的发牌/板块/骰子序列完全一致，大幅削减随机方差。
- **短阶段动态剪枝**：每轮只派发 3~4 组任务，每跑完一轮即看胜率与 95% CI 剪枝（例如发现 `w=32 > w=64 > w=128` 单调趋势后立即止损高 `world_cap`、转向组合决赛）。
- **发版门禁**：冠军配置必须在新种子 200 局配对赛中相对当前线上基准稳定胜出，再统一写入 `games/<game>/config/online_search.json`（及 `mcts.json` 基线，保持 `web.json` 为 100 次单叶 PUCT 不动）并同步线上部署目录。

### 3. 核心实战心得（以勃艮第 High-Budget 实测为例）
1. **高/低预算存在显著参数反转，切忌把低预算最优直接搬到线上**：
   - 在 1000 sims 低预算下，多步连续确定性回合游戏（如 `burgundy`）压窄根候选到 `gumbel_num_considered=4` 排名第一（`+41.9 Elo`）；
   - 但到了线上真实 4000 sims 预算时，`m=4` 根部宽度严重不足，同为 `world_cap=64` 下把 `m` 放宽到 **`m=6`** 直接从 `+27.9 Elo` 跃升至 **`+92.5 Elo`**（63.0% ±7.3%）。
2. **随机游戏在高预算下仍须严控 `world_cap > 0`，`world_cap=0` 可能严重退化**：
   - 勃艮第 4000 sims 等时间实测中，`turn_gumbel m=4, world_cap=0` 反而以 45.0%（`-34.9 Elo`）输给旧线上 `gumbel 1350 sims`；
   - 加上世界数上限后立刻全面反超：`world_cap=32`（**+70.4 Elo**）> `world_cap=64`（+27.9 Elo）> `world_cap=128`（+6.9 Elo）> `world_cap=0`（0）。有限模拟集中在适度数量的世界里换取搜索深度，在高随机分支游戏中收益远大于无限铺开采样。
3. **`gumbel_c_scale` 与温和 Softmax-Max 的权衡**：
   - 在高预算 4000 sims 下，把 `gumbel_c_scale` 从 `0.3` 提高到 `0.6`（更信任深搜后的 Q 值）带来 `+28.2 Elo` 额外收益（58.0% vs 54.0%）；
   - 温和的 `turn_max_mix=0.25, turn_max_tau=0.05` 同样有正向收益（58.0%），但吞吐下降约 13%，最终是否开启须按等墙钟时间复验；强 Max（`mix=1.0, tau=8`）仍因胜者诅咒显著掉分。
4. **永远把等时间 `PUCT + world_cap` 作为硬基准**：
   - 勃艮第 4750 sims `puct (c_puct=0.75, world_cap=64, lb=32)` 实测击败旧线上 `gumbel 1350` 达 **+56.1 Elo**（58.0% ±7.1%），任何 `turn_gumbel` 候选都必须与调优后的等时间 `PUCT` 正面对决才能定冠。

---

## 六、相关源码与技能文档

- `engine/infer/batched_policy_value_evaluator.cpp`：CUDA Graphs、固定显存 `IoBinding`、锁页内存、读写锁、FP16 sidecar、TensorRT V2
- `training/model.py`：Opset 17 导出、`attention="fused"`、MHA 偏置外提、`RelationBias` 切片合并、`Identity` 权重解析
- `training/pipeline.py`：训练期 FP16 导出与 Opponent Pool FP16 缓存
- `.agents/skills/training/performance.md`：自弈吞吐诊断与并发批大小调优实战手册
