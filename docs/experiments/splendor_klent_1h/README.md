# Splendor (`splendor_tok`) KLENT 1 小时短训复现包

本目录打包了 **Splendor KLENT 1h 短训冠军（`tune_klent_combo_muon`）** 的完整复现材料：精确初始模型、结束模型、训练配置、Gumbel 评测配置与实测结果。

---

## 一、目录清单与校验值

| 文件 | 大小 | SHA256 (前12位) | 说明 |
| --- | ---: | --- | --- |
| `init_warmstart.pt` | 7.65 MB | `6c9a061f1f68` | 训练起点 checkpoint（`--init-from` 传入） |
| `init_warmstart.onnx` | 2.39 MB | `eddc626cb974` | 起点 ONNX 模型（快速代理评测 `vs_warm` 的对手） |
| `klent_1h_final.pt` | 5.35 MB | `93316db9b4cd` | 1h KLENT 结束 checkpoint（Step 323） |
| `klent_1h_final.onnx` | 2.39 MB | `ea9d06a0df95` | 1h KLENT 结束 ONNX 模型（**评测使用此文件**） |
| `ppo_1h_final.onnx` | 2.39 MB | `4e7ef0666b35` | 同起点同 1h 预算的 PPO 冠军模型（用于直接对照复测） |
| `train_klent_1h.json` | — | — | 精确 KLENT 训练配置（`alpha=0.03, beta=0.3, tau=8.0, epochs=2, lr=3e-4, Muon`） |
| `gumbel_search_config.json` | — | — | KLENT 专用 Gumbel 参数 vs PPO/AlphaZero 通用 Gumbel 参数 |
| `eval_gumbel_1s_agents.json` | — | — | 开箱即用的 `scripts/search_arena.py` 1s/步 Gumbel 对战配置 |

---

## 二、复现训练指令

在仓库根目录执行（需先激活训练环境并加载 CUDA/ORT 路径）：

```bash
source .venv-train/bin/activate
source scripts/gpu_env.sh
```

### 方式 A：固定步数复现（推荐，消除不同 GPU 算力差异）

原 1h 实验在单卡上跑到 **Step 323**（共 323 × 2,048 ≈ 66.1 万局自弈、~4,150 万样本，耗时 60 分钟，`~11.1s/step`）：

```bash
python -m training.cli \
  --game splendor_tok \
  --output runs/repro_klent_1h \
  --train-config docs/experiments/splendor_klent_1h/train_klent_1h.json \
  --init-from docs/experiments/splendor_klent_1h/init_warmstart.pt \
  --steps 323 \
  --providers cuda,cpu
```

### 方式 B：按墙钟时间 1 小时复现（与原始实验脚本完全一致）

```bash
timeout -s TERM -k 20m 1h python -m training.cli \
  --game splendor_tok \
  --output runs/repro_klent_1h \
  --train-config docs/experiments/splendor_klent_1h/train_klent_1h.json \
  --init-from docs/experiments/splendor_klent_1h/init_warmstart.pt \
  --providers cuda,cpu
```

> **正常训练曲线核对（来自原始 `train.log`）**：
> - Step 1：`ent0=1.408, kl=0.0020, q_ev=0.000, plies=98.8`
> - Step 100：`ent0≈1.29, kl≈0.0014, q_ev≈0.80, plies≈70`
> - Step 323（结束）：`p_loss=1.2972, v_loss=0.0594, s_loss=0.0851, q_loss=0.0582, ent0=1.295, ent1=1.291, kl=0.0013, q_ev=0.822, plies=70.2 (cap_hits=0/2048)`
> - 最终评测模型位于：`runs/repro_klent_1h/models/model_latest.onnx`（**注意：不要拿 `model_klent_selfplay.onnx` 去评测！** `model_klent_selfplay.onnx` 仅用于训练自弈采样）。

---

## 三、Gumbel 搜索配置详解（KLENT 评测最关键点）

KLENT 与 PPO/AlphaZero 的**策略熵特性不同**，评测时 Gumbel 参数不能直接照搬 PPO 的 `c_scale=0.1`：

| 参数 | **KLENT 推荐配置** | PPO / AlphaZero 推荐配置 | 说明 |
| --- | --- | --- | --- |
| `algorithm` | `"gumbel"` | `"gumbel"` | Gumbel AlphaZero Sequential Halving |
| `c_puct` | `1.6` | `1.6` | 非根节点搜索常数 |
| `gumbel_num_considered` | `16` | `16` | 根节点候选动作数 $m$ |
| `gumbel_c_visit` | `50.0` | `50.0` | `c_visit` |
| **`gumbel_c_scale`** | **`1.0`** | `0.1` | **最关键**：KLENT 稳态熵高（~1.3），需要更大 `c_scale` 让搜索充分信任 Q 值 |
| **`gumbel_rescale_values`** | **`false`** | **`false`** | **务必保持 `false`**（引擎默认），设为 `true` 会显著掉点 |
| `leaf_batch_size` | **`64`** | `256` | KLENT 在 `leaf=64` 下单步搜索质量更高 |
| `temperature` | `0.0` | `0.0` | 评测确定性落子 |

如在 `games/<g>/config/mcts.json` 或 `train.json` 的 `mcts.eval` 中直接配置，可写为：

```json
"search": {
  "algorithm": "gumbel",
  "gumbel_num_considered": 16,
  "gumbel_c_visit": 50.0,
  "gumbel_c_scale": 1.0,
  "gumbel_rescale_values": false
}
```

---

## 四、复现评测指令

### 1. 快速代理评测（400 sims PUCT：vs `init_warmstart` 与 `pv_512x4`，耗时 ~1 分钟）

```bash
PYTHONPATH=. python - <<'PY'
import dinoboard_engine

MODEL = "docs/experiments/splendor_klent_1h/klent_1h_final.onnx"   # 也可换成 runs/repro_klent_1h/models/model_latest.onnx
WARM  = "docs/experiments/splendor_klent_1h/init_warmstart.onnx"
QUEUE = 1 << 20

def score_of(r, seat):
    z = r["terminal_z_values"]
    return (z[seat] + 1.0) / 2.0 if z else 0.5

puct = lambda m: {"model_path": m, "temperature": 0.0, "algorithm": "puct",
                   "simulations": 400, "c_puct": 1.6, "fpu_reduction": 0.2, "leaf_batch_size": 16}

# vs_warm (200 games, 100 paired seeds)
a, b = puct(MODEL), puct(WARM)
tasks = [t for s in range(100) for t in (
    {"seed": 990000 + s, "seat_configs": [a, b]},
    {"seed": 990000 + s, "seat_configs": [b, a]},
)]
res = dinoboard_engine.run_concurrent_arena_batch(
    "splendor_tok", tasks, 200, 160, 2048, 50, QUEUE, 1, 2, ["cuda", "cpu"], [], False
)["results"]
vs_warm = sum(score_of(r, k % 2) for k, r in enumerate(res)) / len(res)

# vs_pv512 (200 games, 100 paired seeds)
htasks = [{"seed": 991000 + s, "model_is_player": p} for s in range(100) for p in (0, 1)]
hres = dinoboard_engine.run_concurrent_eval_vs_heuristic_batch(
    game_id="splendor_tok", model_path=MODEL, heuristic_selector="pv_512x4",
    tasks=htasks, num_threads=200, simulations=400, c_puct=1.6, max_game_plies=160,
    batch_size=2048, batch_timeout_us=50, max_queue_size=QUEUE,
    intra_op_num_threads=1, num_inference_threads=2, providers=["cuda", "cpu"],
    leaf_batch_size=16, fpu_reduction=0.2,
)["results"]
vs_pv512 = sum(score_of(r, t["model_is_player"]) for t, r in zip(htasks, hres)) / len(hres)

print(f"vs_warm={vs_warm:.3f}  vs_pv512={vs_pv512:.3f}  proxy_score={(vs_warm + vs_pv512)/2:.3f}")
PY
```

### 2. 1.0s/步 Gumbel 预算校准 + 正面对决（`scripts/search_arena.py`）

先在当前 GPU 上检查/校准各 agent 的 1.0s/步 `simulations`（若换了 GPU 型号，按中位耗时缩放 `eval_gumbel_1s_agents.json` 中的 `simulations`）：

```bash
PYTHONPATH=. python scripts/search_arena.py calibrate \
  --game splendor_tok \
  --agents docs/experiments/splendor_klent_1h/eval_gumbel_1s_agents.json \
  --names klent_1h_gumbel ppo_1h_gumbel prod_puct \
  --games 3 --max-plies 40 --batch-size 2048 --providers cuda,cpu
```

开打 1s/步 Gumbel 对局（`klent_1h_gumbel` vs `ppo_1h_gumbel` vs `prod_puct`，每对 200 局、双边换先）：

```bash
PYTHONPATH=. python scripts/search_arena.py match \
  --game splendor_tok \
  --agents docs/experiments/splendor_klent_1h/eval_gumbel_1s_agents.json \
  --names klent_1h_gumbel ppo_1h_gumbel prod_puct \
  --games-per-pair 200 --chunk-games 100 \
  --threads 200 --batch-size 2048 --max-plies 160 \
  --max-queue-size 1048576 --seed 970000 \
  --providers cuda,cpu \
  --out runs/repro_klent_1h/arena_1s.json
```

### 3. 1.0s/步 Gumbel 对 `rule_v1` / `pv_512x4` 启发式基准（200 局）

```bash
PYTHONPATH=. python - <<'PY'
import dinoboard_engine

MODEL = "docs/experiments/splendor_klent_1h/klent_1h_final.onnx"
GUMBEL = {
    "algorithm": "gumbel",
    "gumbel_num_considered": 16,
    "gumbel_c_visit": 50.0,
    "gumbel_c_scale": 1.0,
    "gumbel_rescale_values": False,
}
QUEUE = 1 << 20

for bench in ("rule_v1", "pv_512x4"):
    tasks = [{"seed": 771000 + s, "model_is_player": p} for s in range(100) for p in (0, 1)]
    res = dinoboard_engine.run_concurrent_eval_vs_heuristic_batch(
        game_id="splendor_tok", model_path=MODEL, heuristic_selector=bench,
        tasks=tasks, num_threads=200, simulations=19292, c_puct=1.6,
        temperature=0.0, heuristic_temperature=0.0, max_game_plies=160,
        batch_size=2048, batch_timeout_us=50, max_queue_size=QUEUE,
        intra_op_num_threads=1, num_inference_threads=2, providers=["cuda", "cpu"],
        leaf_batch_size=64, search=GUMBEL,
    )["results"]
    scores = [((r["terminal_z_values"][t["model_is_player"]] + 1.0) / 2.0) if r["terminal_z_values"] else 0.5
              for t, r in zip(tasks, res)]
    print(f"klent+gumbel(1s) vs {bench}: score={sum(scores)/len(scores):.3f} (N={len(scores)})")
PY
```

---

## 五、参考实测结果（原始 1h 实验）

| 评测项 | `klent_1h` | `ppo_1h` | `puct_1h` | `gumbel_1h` |
| --- | ---: | ---: | ---: | ---: |
| 代理评测 `vs_warm`（400 sims PUCT） | **1.000** | 0.995 | 0.960 | 0.935 |
| 代理评测 `vs_pv512`（400 sims PUCT） | **0.425** | 0.373 | 0.248 | 0.248 |
| 代理评测综合分 `score` | **0.713** | 0.684 | 0.604 | 0.591 |
| 1s Gumbel vs `rule_v1`（200 局） | **1.000** (W200 L0) | 1.000 | — | — |
| 1s Gumbel vs `pv_512x4`（200 局） | **0.690** ± 0.062 (W138 L62) | 0.655 | — | — |
| 1s Gumbel vs `prod`（1s PUCT，200 局） | **0.225** ± 0.056 (W45 L155) | 0.172 | — | — |
| 4 产物 1s Gumbel 车轮战 Elo（1,200 局） | **+327.2** `[+284.7, +375.8]` | +298.1 `[+255.9, +342.1]` | 0.0 | -57.3 |
| 1s Gumbel 正面 vs `ppo_1h`（200 局） | **0.560** (W112 L88) | 0.440 | — | — |

---

## 六、无法复现时的常见排查清单

1. **核心超参不一致（最常见）**：KLENT 对 `beta`、学习率、epoch 和优化器非常敏感。若用了旧默认 `beta=0.1, epochs=1, lr=1e-4, AdamW`，代理 `vs_pv512` 仅 `0.075`；必须使用 `train_klent_1h.json` 中的 **`beta=0.3, alpha=0.03, tau=8.0, epochs=2, lr=3e-4, Muon`**（`vs_pv512` 跳至 `0.425`）。
2. **Gumbel 参数错配**：评测 `klent` 时若沿用 `gumbel_c_scale=0.1` 或把 `gumbel_rescale_values` 设为 `true`，胜率会显著下滑；KLENT 评测必须用 **`gumbel_c_scale=1.0, gumbel_rescale_values=false, leaf_batch_size=64`**。
3. **误用自弈模型评测**：训练目录中有 `model_latest.onnx` 和 `model_klent_selfplay.onnx` 两个文件；评测必须用 **`model_latest.onnx`**（原始 logits + V 头），不要用 `model_klent_selfplay.onnx`（含 $(beta * logits + Q) / (alpha + beta)$ 混合 logits）。
4. **未热启动或批次过小**：必须 `--init-from init_warmstart.pt`（或同等热启动），并保持 `episodes_per_step=2048`、`opponent_pool_enabled=true`、`opponent_pool_self_ratio=0.8`。
5. **按时间而非步数对齐**：不同 GPU 1 小时跑出的步数不同；建议先固定 `--steps 323` 对齐样本总量验证是否能复现。
