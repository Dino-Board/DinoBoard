# DinoBoard

**English version:** [README.md](README.md) | **在线试玩（免安装，浏览器本地运行 AI）：** [dino-board.github.io/DinoBoard](https://dino-board.github.io/DinoBoard/)

> **Drop a rulebook. Ship a superhuman AI.**
>
> 给 LLM 一句话「加上花砖物语」，它读规则书、写 C++ 规则引擎、跑全量测试、
> 训练出 AI，并可按需生成 Web 前端。你只负责验收。

一个面向**通用桌游**的 AlphaZero 风格框架，把"规则引擎 + AI 决策 + 人类对战验证（内置 Web 前端或外部平台 API 接入）"做成端到端闭环，在 LLM 协助开发下保持可信。

---

## 核心机制

三条机制让规则引擎和 AI 决策路径在 vibe coding 下也对人类玩家可信：

1. **字段级可见性标记** — 每个游戏声明每个槽位"谁能看"。框架统一遍历，产出 snapshot / hash / encoder 三家共用的 masked 观测视图。隐藏槽位结构性读出 placeholder，真值无法泄漏。

2. **GT/AI 物理分离** — 真值端推进游戏，每个玩家的 AI session 只吃消息流。AI 没有接口获取真值指针——结构性安全，非约定。

3. **建议 Web 前端（或通过 API 接入外部测试平台）** — 训练指标可能看着正常但 AI 在关键时刻送子，人类实战 30 秒就能发现。建议配内置 Web 前端；如果已通过 `GameSession` API 接入外部测试平台（如当前多款中重策游戏方舟动物园、工业革命：伯明翰、森森不息），可以不写前端。

算法详解见 [ALGORITHM_OVERVIEW.md](ALGORITHM_OVERVIEW.md)。

---

## 游戏（25 款）

| 游戏 | 类型 | 2p | 3p | 4p | Web 前端 |
|------|------|----|----|----|---------|
| 井字棋 | 完全信息 | ✓ | — | — | ✓ |
| 步步为营 | 完全信息 | ✓ | — | — | ✓ |
| 花砖物语 | 随机 | ✓ | ✗ | ✗ | ✓ |
| 璀璨宝石（含 4p 2v2） | 随机 + 轻量隐藏信息 | ✓ | ✗ | ✗ | ✓ |
| 情书 | 随机 + 隐藏信息 | ✓ | ✓ | ✓ | ✓ |
| 政变 | 诈唬 | ✗ | ✗ | ✗ | 暂关 |
| 牛头王 | 同时行动 + 隐藏信息 | ✓ | ✗ | ✗ | ✓ |
| 大话骰 | 诈唬 | ✓ | ✓ | ✓ | ✓ |
| 自然和弦（A/B 面与脉动） | 随机 | ✓ | ✗ | ✗ | ✓ |
| 斋普尔 | 随机 + 隐藏信息 | ✓ | — | — | ✓ |
| 卡卡颂 | 随机 + 隐藏信息 | ✓ | — | — | ✓ |
| 面具人 | 隐藏信息 | — | ✓ | ✗ | ✓ |
| 方舟动物园（基础 + 海洋世界） | 随机 + 隐藏信息 | ✗ | — | — | — |
| 工业革命：伯明翰 | 随机 + 隐藏信息 | ✓ | — | — | — |
| 勃艮第城堡（2019 版与 2011 初版） | 随机（骰子 + 摸袋） | ✓ | — | — | ✓ |
| 森森不息（基础 / 高山 + 林缘） | 随机 + 隐藏信息 | ✓ | — | — | — |
| 七大奇迹：对决（基础 / 万神殿 + 议会） | 随机 + 隐藏信息 | ✗ | — | — | 暂关 |
| 铁路环游 | 随机 + 隐藏信息 | ✗ | — | — | 暂关 |
| 海盐折纸（基础 / 海盐 + 胡椒） | 随机 + 隐藏信息 | ✗ | — | — | — |
| 展翅翱翔（BGA 竞技 / 全 180 卡） | 随机 + 隐藏信息 | ✗ | — | — | — |
| 工业革命：兰开夏 | 随机 + 隐藏信息 | ✗ | ✗ | ✗ | — |
| 城堡嘉年华（基础 + 走出密林） | 随机 + 隐藏信息 | ✗ | — | — | — |
| 殖民火星 | 随机 + 隐藏信息 | ✗ | — | — | — |
| 阿纳克遗迹（鸟神庙 / 蛇神庙） | 随机 + 隐藏信息 | ✗ | — | — | — |
| 姬路城 | 随机 + 隐藏信息 | ✗ | ✗ | ✗ | — |

> 图例：✓ = 已训练网络（或已有内置 Web 前端），✗ = 规则引擎与编码器已就绪但暂无训练网络，— = 不支持该变体 / 无内置 Web 前端。

---

## 快速开始

### 依赖

- **C++17 编译器** — Mac: `xcode-select --install`；Linux: `apt install build-essential`
- **Python >= 3.9**，`pybind11` + `torch`
- **ONNX Runtime** — Mac: `brew install onnxruntime`；Linux/Windows: 仓库内自带或从 [ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases) 下载

### 编译

```bash
python3 -m pip install -e .
python3 -c "import dinoboard_engine; print(dinoboard_engine.available_games())"
```

### 获取预训练模型权重

为保持 Git 仓库轻量高速，所有预训练 `.onnx` 模型权重均已与 Git 历史解耦，统一托管在 **GitHub Releases**（[`models-v1`](https://github.com/Dino-Board/DinoBoard/releases/tag/models-v1)），并由仓库内的 [`models/manifest.json`](models/manifest.json) 记录每个模型的精确路径、SHA256 校验和与下载地址。

克隆仓库后，通过 `scripts/sync_models.py` 按需拉取模型至 `games/<game>/model/`（并自动在本地生成 GPU 推理所需的 `fp16/*.onnx` 缓存）：

```bash
# 1. 拉取全部预训练模型并自动生成本地 GPU fp16/*.onnx 缓存：
python3 scripts/sync_models.py

# 2. 仅拉取线上/网页对战模型（跳过教师/评测基准模型；纯 CPU 环境可加 --no-fp16）：
python3 scripts/sync_models.py --online-only --no-fp16

# 3. 仅拉取指定游戏的模型（适合单游戏云服务器训练/评测）：
python3 scripts/sync_models.py --game burgundy,splendor

# 4. 国内服务器可通过 GITHUB_MIRROR 指定下载加速镜像前缀：
GITHUB_MIRROR=https://ghfast.top python3 scripts/sync_models.py --game burgundy

# 5. 校验本地模型 SHA256 完整性，或离线刷新本地 fp16/ 缓存：
python3 scripts/sync_models.py --verify
python3 scripts/sync_models.py --fp16-only

# 6. 维护者发版 — 将新训成的 FP32 ONNX 上传至 Release 并更新 models/manifest.json：
python3 scripts/sync_models.py --publish games/<game>/model/<variant>_2p.onnx
```

### 测试

```bash
python3 setup.py build_ext --inplace
python3 scripts/run_tests.py -j 8
```

`scripts/run_tests.py` 可并行跑 pytest 用例（不依赖 `pytest-xdist`），且为每个 worker 隔离 ONNX 模型缓存；排查文件顺序相关问题时可加 `--serial`。

### 训练

```bash
GAME=splendor
RUN_DIR=runs/${GAME}_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR"

# CPU（--workers 按核心数调整）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup python3 -m training.cli --game "$GAME" --output "$RUN_DIR"     --workers 4 > "$RUN_DIR/train.log" 2>&1 &

# GPU/CoreML：加 --providers cuda,cpu 或 --providers coreml,cpu
# Token transformer 多卡训练：
#   python3 -m training.cli --game splendor_tok \
#     --train-config games/splendor/config/train_transformer_kata_guided.json \
#     --output runs/splendor_tok --providers cuda,cpu --devices 0,1
```

### Web 对战

```bash
python3 scripts/sync_models.py --online-only --no-fp16   # 首次运行先拉取已训成的网页对战模型
cd platform && python -m uvicorn app:app --host 0.0.0.0 --port 8000
open http://localhost:8000
```

---

## 加新游戏

1. 镜像最近的现有游戏实现
2. 复制 `tests/<最近的>/test_checklist.py`，改 `GAME = "..."`
3. 迭代测试 — `pytest tests/<新游戏>/` 全绿 = 完成
4. `python -m training.cli --game <id>` 启动训练
5. 人类实战验证（建议配内置 Web UI，或通过 `GameSession` API 接入外部测试平台）

---

## 框架局限性

基于 AlphaZero / ISMCTS 范式与上帝视角 `viz` 模型，以下两类存在结构性矛盾：

1. **精确混合均衡**（德州扑克）— AlphaZero / ISMCTS 训确定性策略，无法收敛精确 Nash 混合均衡；近似混合（政变 / 大话骰的诈唬）在框架范围内
2. **闭眼环节**（狼人杀）— `viz` 是上帝视角下的确定性规则函数，无法表达"不知道对手是否获得了信息"的高阶不确定性

---

## 文档

- [FEATURES_OVERVIEW.md](FEATURES_OVERVIEW.md) — 功能概览
- [ALGORITHM_OVERVIEW.md](ALGORITHM_OVERVIEW.md) — 搜索与可见性算法介绍
- [docs/TRAINING_ALGORITHMS.md](docs/TRAINING_ALGORITHMS.md) — 三种训练算法配置指南（AlphaZero / PPO / KLENT）
- [docs/EXTENDING_NETWORK_AND_SEARCH.md](docs/EXTENDING_NETWORK_AND_SEARCH.md) — 网络模块化扩展、可插拔搜索框架与 TD(λ) 禁令
- [docs/INFERENCE_OPTIMIZATION.md](docs/INFERENCE_OPTIMIZATION.md) — 推理与算子优化（ONNX opset 17 / 融合注意力 / CUDA Graphs / IoBinding / FP16）
- [docs/FRAMEWORK_DESIGN_RATIONALE.md](docs/FRAMEWORK_DESIGN_RATIONALE.md) — 设计动机
- [docs/experiments/](docs/experiments/README.md) — 算法与搜索对照实验复现包（璀璨宝石 KLENT 1h / 12h、四游戏 CRN Gumbel 调优、Gumbel/`world_cap` 胜率波动排查、自然和弦同回合多动作搜索）
- `docs/games/<game>_api.md` — 各游戏 API 集成规范文档（`docs/games/*.md`，含 `arknova_api.md`、`brass_api.md`、`burgundy_api.md`、`forestshuffle_api.md`、`sevenwondersduel_api.md`、`tickettoride_api.md`、`thewhitecastle_api.md`）
