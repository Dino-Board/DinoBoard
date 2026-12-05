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

## 四、相关源码与技能文档

- `engine/infer/batched_policy_value_evaluator.cpp`：CUDA Graphs、固定显存 `IoBinding`、锁页内存、读写锁、FP16 sidecar、TensorRT V2
- `training/model.py`：Opset 17 导出、`attention="fused"`、MHA 偏置外提、`RelationBias` 切片合并、`Identity` 权重解析
- `training/pipeline.py`：训练期 FP16 导出与 Opponent Pool FP16 缓存
- `.agents/skills/training/performance.md`：自弈吞吐诊断与并发批大小调优实战手册
