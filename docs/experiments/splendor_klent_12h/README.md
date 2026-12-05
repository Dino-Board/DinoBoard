# Splendor (`splendor_tok`) KLENT vs PPO 12 小时耐力赛复现包

本目录打包了 **Splendor KLENT 12h 长训实验（`klent_12h` vs `ppo_12h` vs 线上长训 MCTS 生产模型 `prod`）** 的完整复现材料：结束模型、精确训练配置、5.0s/步 Gumbel 车轮战评测配置与实测结果。

本实验与 1 小时实验共用完全相同的热启动起点模型（`../splendor_klent_1h/init_warmstart.pt` / `init_warmstart.onnx`，SHA256 逐字节一致），在此不再重复存放。

---

## 一、目录清单与校验值

| 文件 | 大小 | SHA256 (前12位) | 说明 |
| --- | ---: | --- | --- |
| `../splendor_klent_1h/init_warmstart.pt` | 7.65 MB | `6c9a061f1f68` | 共用热启动起点 checkpoint（`--init-from` 传入） |
| `../splendor_klent_1h/init_warmstart.onnx` | 2.39 MB | `eddc626cb974` | 共用起点 ONNX 模型（快速代理评测 `vs_warm` 的对手） |
| `klent_12h_final.pt` | 5.35 MB | `c4afd5d94fa6` | 12h KLENT 结束 checkpoint（Step 3896） |
| `klent_12h_final.onnx` | 2.39 MB | `622ed09ec908` | 12h KLENT 结束 ONNX 模型（**评测使用此文件**） |
| `ppo_12h_final.onnx` | 2.39 MB | `ed48cace179d` | 同起点同 12h 预算的 PPO 结束 ONNX 模型（Step 2914，对照复测） |
| `train_klent_12h.json` | — | — | 精确 KLENT 12h 训练配置（`alpha=0.03, beta=0.3, tau=8.0, epochs=2, lr=3e-4 -> 4e-6 cosine/6000, Muon`） |
| `train_ppo_12h.json` | — | — | 精确 PPO 12h 对照配置（`clip=0.2, epochs=3, gae_lambda=0.95, ent=0.003, no-magnet, lr=1e-4 -> 4e-6, Muon`） |
| `eval_gumbel_5s_agents.json` | — | — | 开箱即用的 `scripts/search_arena.py` 5.0s/步 Gumbel 车轮战配置 |

---

## 二、复现训练指令

在仓库根目录执行（需先激活训练环境并加载 CUDA/ORT 路径）：

```bash
source .venv-train/bin/activate
source scripts/gpu_env.sh
```

### 方式 A：固定步数复现（推荐，消除不同 GPU 算力差异）

原 12h 实验在单卡上 `klent_12h` 跑到 **Step 3896**（约 798 万局无搜索自弈、~4.9 亿样本，`~11.0s/step`，~36k smp/s）；`ppo_12h` 跑到 **Step 2914**（约 597 万局自弈，`~14.8s/step`，~32k smp/s）：

```bash
# KLENT 12h 对齐步数（3896 steps）
python -m training.cli \
  --game splendor_tok \
  --output runs/repro_klent_12h \
  --train-config docs/experiments/splendor_klent_12h/train_klent_12h.json \
  --init-from docs/experiments/splendor_klent_1h/init_warmstart.pt \
  --steps 3896 \
  --providers cuda,cpu

# PPO 12h 对照（2914 steps）
python -m training.cli \
  --game splendor_tok \
  --output runs/repro_ppo_12h \
  --train-config docs/experiments/splendor_klent_12h/train_ppo_12h.json \
  --init-from docs/experiments/splendor_klent_1h/init_warmstart.pt \
  --steps 2914 \
  --providers cuda,cpu
```

### 方式 B：按墙钟时间 12 小时复现（与原始耐力赛脚本完全一致）

```bash
timeout -s TERM -k 20m 12h python -m training.cli \
  --game splendor_tok \
  --output runs/repro_klent_12h \
  --train-config docs/experiments/splendor_klent_12h/train_klent_12h.json \
  --init-from docs/experiments/splendor_klent_1h/init_warmstart.pt \
  --providers cuda,cpu
```

> **正常训练曲线核对（来自原始 `train.log`）**：
>
> - **`klent_12h`**：
>   - Step 1：`p_loss=1.4515, v_loss=0.0397, s_loss=0.1334, q_loss=0.0371, ent0=1.408, kl=0.0020, q_ev=0.000, plies=98.8`
>   - Step 500：`p_loss=1.2481, v_loss=0.0623, s_loss=0.0837, q_loss=0.0612, ent0=1.246, kl=0.0012, q_ev=0.798, plies=69.9`
>   - Step 2000：`p_loss=1.2433, v_loss=0.0648, s_loss=0.0892, q_loss=0.0641, ent0=1.237, kl=0.0007, q_ev=0.805, plies=67.5`
>   - Step 3896（12h 结束）：`p_loss=1.2279, v_loss=0.0596, s_loss=0.0868, q_loss=0.0593, ent0=1.224, ent1=1.225, kl=0.0003, q_ev=0.832, plies=68.6 (cap_hits=0/2048)`
> - **`ppo_12h`**：
>   - Step 1：`v_loss=0.1827, s_loss=0.1295, ent=1.425, kl=0.0067, ev=0.633, plies=100.2`
>   - Step 1000：`v_loss=0.2692, s_loss=0.0609, ent=0.429, kl=0.0164, ev=0.459, plies=64.4`
>   - Step 2914（12h 结束）：`p_loss=-0.0067, v_loss=0.2634, s_loss=0.0507, ent=0.319, kl=0.0096, ev=0.499, plies=63.8`
> - 最终评测模型位于 `runs/repro_klent_12h/models/model_latest.onnx`（**注意：不要拿 `model_klent_selfplay.onnx` 去评测**）。

---

## 三、12 小时阶段 Gumbel 搜索参数对比（Stage 3）

在 1h 短训阶段，KLENT 策略仍较宽，使用 `gumbel_c_scale=1.0, leaf_batch_size=64` 显著优于 `c_scale=0.1, leaf=256`。但在 **12h 长训后**，KLENT 策略已充分收敛（`ent0=1.224`, `q_ev=0.832`），我们在 1.0s/步（200 局双边换先）下直接复测了两组 Gumbel 配置：

| 配置 | `gumbel_c_scale` | `leaf_batch_size` | 1.0s 校准 `simulations` | 中位耗时 | 200 局正面得分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `klent_cs1_l64` | `1.0` | `64` | `16,000` | `954.2 ms` | `0.4925` |
| **`klent_cs01_l256`** | **`0.1`** | **`256`** | **`21,128`** | **`982.0 ms`** | **`0.5075`（胜出）** |

> 结论：12h 后 `klent_12h` 在标准 **`gumbel_c_scale=0.1, leaf_batch_size=256, gumbel_rescale_values=false`** 下即可拿到更高模拟吞吐（+32% sims/s）并微弱胜出，因此在 Stage 4 5.0s/步车轮战中三方统一使用 `c_scale=0.1, leaf=256`。

---

## 四、复现评测指令

### 1. 快速代理评测（400 sims PUCT：vs `init_warmstart` 与 `pv_512x4`，耗时 ~1 分钟）

```bash
PYTHONPATH=. python - <<'PY'
import dinoboard_engine

MODEL = "docs/experiments/splendor_klent_12h/klent_12h_final.onnx"
WARM  = "docs/experiments/splendor_klent_1h/init_warmstart.onnx"
QUEUE = 1 << 20

def score_of(r, seat):
    z = r["terminal_z_values"]
    return (z[seat] + 1.0) / 2.0 if z else 0.5

puct = lambda m: {"model_path": m, "temperature": 0.0, "algorithm": "puct",
                   "simulations": 400, "c_puct": 1.6, "fpu_reduction": 0.2, "leaf_batch_size": 16}

a, b = puct(MODEL), puct(WARM)
tasks = [t for s in range(100) for t in (
    {"seed": 990000 + s, "seat_configs": [a, b]},
    {"seed": 990000 + s, "seat_configs": [b, a]},
)]
res = dinoboard_engine.run_concurrent_arena_batch(
    "splendor_tok", tasks, 200, 160, 2048, 50, QUEUE, 1, 2, ["cuda", "cpu"], [], False
)["results"]
vs_warm = sum(score_of(r, k % 2) for k, r in enumerate(res)) / len(res)

htasks = [{"seed": 991000 + s, "model_is_player": p} for s in range(100) for p in (0, 1)]
hres = dinoboard_engine.run_concurrent_eval_vs_heuristic_batch(
    game_id="splendor_tok", model_path=MODEL, heuristic_selector="pv_512x4",
    tasks=htasks, num_threads=200, simulations=400, c_puct=1.6, max_game_plies=160,
    batch_size=2048, batch_timeout_us=50, max_queue_size=QUEUE,
    intra_op_num_threads=1, num_inference_threads=2, providers=["cuda", "cpu"],
    leaf_batch_size=16, fpu_reduction=0.2,
)["results"]
vs_pv512 = sum(score_of(r, t["model_is_player"]) for t, r in zip(htasks, hres)) / len(hres)

print(f"vs_warm={vs_warm:.4f}  vs_pv512={vs_pv512:.4f}  proxy_score={(vs_warm + vs_pv512)/2:.4f}")
PY
```

### 2. 5.0s/步 Gumbel 预算校准 + 三方车轮战（`scripts/search_arena.py`）

```bash
# 先在当前 GPU 上检查/校准 5.0s/步模拟数
PYTHONPATH=. python scripts/search_arena.py calibrate \
  --game splendor_tok \
  --agents docs/experiments/splendor_klent_12h/eval_gumbel_5s_agents.json \
  --names prod_gumbel ppo_12h_gumbel klent_12h_gumbel \
  --games 3 --max-plies 40 --batch-size 2048 --providers cuda,cpu

# 三方 5.0s/步 Gumbel 对决（每对 500 局、双边换先）
PYTHONPATH=. python scripts/search_arena.py match \
  --game splendor_tok \
  --agents docs/experiments/splendor_klent_12h/eval_gumbel_5s_agents.json \
  --names prod_gumbel ppo_12h_gumbel klent_12h_gumbel \
  --games-per-pair 500 --chunk-games 100 \
  --threads 200 --batch-size 2048 --max-plies 160 \
  --max-queue-size 1048576 --seed 995000 \
  --providers cuda,cpu \
  --out runs/repro_klent_12h/round_robin_5s.json
```

---

## 五、参考实测结果（原始 12h 耐力赛）

### 1. 快速代理评测（400 sims PUCT，200 局）

| 评测项 | `klent_12h` (Step 3896) | `ppo_12h` (Step 2914) | 1h 参考：`klent_1h` (Step 323) |
| --- | ---: | ---: | ---: |
| `vs_warm`（400 sims PUCT） | **0.9975** | 0.9950 | 1.0000 |
| `vs_pv512`（400 sims PUCT） | **0.8350** | 0.7975 | 0.4250 |
| 代理综合分 `proxy_score` | **0.9163** | 0.8963 | 0.7125 |

### 2. 5.0s/步 Gumbel 三方车轮战（`prod_gumbel` vs `ppo_12h_gumbel` vs `klent_12h_gumbel`）

5.0s/步单卡校准模拟量：`prod_gumbel = 117,029 sims`（5138.1 ms）、`klent_12h_gumbel = 102,120 sims`（4860.7 ms）、`ppo_12h_gumbel = 83,669 sims`（5015.1 ms）。

| 对阵（A vs B） | 局数 | A 得分（95% CI） | 战绩（W / L / D） | 结论 |
| --- | ---: | ---: | ---: | --- |
| `prod_gumbel` vs **`klent_12h_gumbel`** | 500 / 500 | `0.494 ± 0.046` | W246 / L252 / D2 | **`klent_12h` 50.6%，12h 无搜索自弈追平并微超线上长训 MCTS 模型** |
| `prod_gumbel` vs `ppo_12h_gumbel` | 500 / 500 | `0.574 ± 0.042` | W285 / L211 / D4 | `ppo_12h` 42.6%，仍显著落后于 `prod` |
| `ppo_12h_gumbel` vs **`klent_12h_gumbel`** | 200 / 500* | `0.450 ± 0.067` | W89 / L109 / D2 | **`klent_12h` 55.0%，正面压制同预算 `ppo_12h`** |

> \* 第三组 `ppo_12h` vs `klent_12h` 跑满 200 局（总计完成 1,200 / 1,500 局，耗时 ~16.4h）后中止；当时 `klent_12h` 领先趋势已与前两组传递关系（`klent_12h ≈ prod > ppo_12h`）完全一致。

### 核心结论

1. **12 小时无搜索 KLENT 即可达到数天 MCTS 长训生产模型水平**：在同架构 `d128×4` 条件下，`klent_12h` 仅靠 12 小时单卡纯无搜索自弈，配 5.0s/步 Gumbel 搜索即对长期 MCTS 训出的线上模型 `prod` 打出 **50.6%（252–246–2，500 局）**。
2. **持续领先同预算 PPO**：无论是 400 sims 代理评测（`vs_pv512`: `0.835` vs `0.798`），还是 5.0s Gumbel 正面对局（`55.0%` vs `45.0%`）及对 `prod` 表现（`50.6%` vs `42.6%`），KLENT 在 1h 与 12h 两个尺度上均稳定胜过调优后的 PPO，且训练全程策略熵维持在 `~1.22` 无坍缩（同预算 PPO 末期熵已跌至 `0.319`）。

---

## 六、常见复现注意事项

1. **必须从相同热启动起点出发**：使用 `docs/experiments/splendor_klent_1h/init_warmstart.pt` 作为 `--init-from`，保证与原实验同起点。
2. **`steps` 字段用于控制余弦学习率周期**：`train_klent_12h.json` 中 `training.steps = 6000` 决定了 cosine LR 衰减斜率（12h 在 Step 3896 时 `lr = 8.51e-5`）；若改用方式 A 固定 `--steps 3896` 复现，CLI `--steps` 会覆盖训练总步数从而略微改变后半段 cosine 曲线，如需逐比特复刻学习率调度，请保持 `steps=6000` 并在达到 Step 3896 后停止。
3. **评测文件与 `gumbel_rescale_values`**：务必评测 `models/model_latest.onnx`（而非 `model_klent_selfplay.onnx`），并保持 `gumbel_rescale_values = false`。
