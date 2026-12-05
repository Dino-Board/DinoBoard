# DinoBoard 实验复现归档（`docs/experiments/`）

本目录集中存放可复现的算法对比实验包（包含精确训练配置、起止权重、评测配置与实测结果），避免实验材料散落在仓库根目录。

| 实验目录 | 游戏 / 模型 | 核心对比 | 关键结论 |
| --- | --- | --- | --- |
| [splendor_klent_1h](splendor_klent_1h/README.md) | `splendor_tok` (`d128×4`) | 1h 短训：`klent` vs `ppo` vs `puct` vs `gumbel` | KLENT 1h 车轮战 **+327.2 Elo** 排名第一，1s Gumbel 正面 **56.0%** 胜 PPO，vs `pv_512x4` 达 **69.0%** |
| [splendor_klent_12h](splendor_klent_12h/README.md) | `splendor_tok` (`d128×4`) | 12h 耐力赛：`klent_12h` vs `ppo_12h` vs 线上长训 MCTS `prod` | KLENT 12h 代理 `vs_pv512` 升至 **83.5%**；5s Gumbel 下对线上长训模型 `prod` 打出 **50.6%**（252–246–2），对 `ppo_12h` 打出 **55.0%** |

算法原理与完整配置指南参见 [docs/TRAINING_ALGORITHMS.md](../TRAINING_ALGORITHMS.md)。
