# DinoBoard 实验复现归档（`docs/experiments/`）

本目录集中存放可复现的算法对比实验包（包含精确训练配置、起止权重、评测配置与实测结果），避免实验材料散落在仓库根目录。

| 实验目录 | 游戏 / 模型 | 核心对比 | 关键结论 |
| --- | --- | --- | --- |
| [splendor_klent_1h](splendor_klent_1h/README.md) | `splendor_tok` (`d128×4`) | 1h 短训：`klent` vs `ppo` vs `puct` vs `gumbel` | KLENT 1h 车轮战 **+327.2 Elo** 排名第一，1s Gumbel 正面 **56.0%** 胜 PPO，vs `pv_512x4` 达 **69.0%** |
| [splendor_klent_12h](splendor_klent_12h/README.md) | `splendor_tok` (`d128×4`) | 12h 耐力赛：`klent_12h` vs `ppo_12h` vs 线上长训 MCTS `prod` | KLENT 12h 代理 `vs_pv512` 升至 **83.5%**；5s Gumbel 下对线上长训模型 `prod` 打出 **50.6%**（252–246–2），对 `ppo_12h` 打出 **55.0%** |
| [gumbel_worldcap_q_fluctuation](gumbel_worldcap_q_fluctuation/README.md) | `burgundy` & `harmonies_tok` | 价值头校准、多步同回合地平线跳变、Gumbel/PUCT × `world_cap` × `c_scale` 方差 | 两款模型价值头均偏保守（`-4% ~ -8%`）并不过度自信；同回合跳水源于多步地平线断层，且 `world_cap=16` 与 untimed Gumbel 叠加导致决胜阶段仅看 4 个骰子世界（1024 sims 方差放大 **42.5×**） |
| [crn_gumbel_4games_tuning](crn_gumbel_4games_tuning/README.md) | `splendor_tok` / `carcassonne_rtok_v2` / `harmonies_tok` / `burgundy` | 新版片内对齐 CRN Gumbel vs PUCT 四游戏等模拟数调优 + 璀璨宝石/卡卡颂 3.0s 等时间专项 | 等模拟数下新版 CRN Gumbel 在四游戏全部胜过 PUCT（`+13 ~ +46 Elo`）；单桌吞吐因切片边界 flush 慢 `2.2×–3.1×`；3.0s 等时间下璀璨宝石 `g_m16_cs0.1_w100 (19.3k)` 较 `w=0` 再涨 `+34.9 Elo` 并领先满速 3s PUCT（61.6k），卡卡颂 3s Gumbel（8.35k）与 PUCT（16.65k）战平 |
| [harmonies_multi_action_search](harmonies_multi_action_search/README.md) | `harmonies_tok` (Board B) | 原版 Gumbel 调优 vs `turn_gumbel`（分段批处理 + DAG 共享 + Softmax-Max）vs `turn_beam`（整回合去重波束 + CRN） | 原版 Gumbel 压窄根候选 `m=16→4` 涨 `+61.4 Elo`；`turn_gumbel` 单桌 GPU 提速 **`3.4×–4.2×`**、等时间稳定再赢 **`+20.5 Elo`**（220 局）；`turn_beam` 无先验正则会过拟合价值盲区（`-91.8 Elo`），加 `root_prior_bonus=0.05` 反转 **`+144 Elo`**（38 ms 即达第一梯队） |
| [burgundy_highbudget_search_and_turn_puct](burgundy_highbudget_search_and_turn_puct/README.md) | `burgundy` (附 `carcassonne_rtok_v2` 吞吐对照) | 高预算等时间 `puct` vs `turn_gumbel`（4,400 局）+ Gumbel 引擎瓶颈诊断 + `turn_puct` 设计方向 | 发现低/高预算参数反转与 `world_cap=32` 关键增益（暂上线 `puct c=0.75, w=32` 较旧版涨 ~+77 Elo）；定位普通 Gumbel 按 slice 强制 flush（慢 1.6×–3.7×）与 `gumbel_sigma_q` 堆分配热点；已落地 Step A 引擎升级（`gumbel_batch_slices` 提速 3.73×、零分配 `sigma_q` + 实时 DAG 共享使 `turn_gumbel` 提速 +43%、新增零损耗 **`turn_puct`** 含 Root-Edge CRN / 收缩 `turn_max` / 方差 LCB），待重跑 Step B 等时间调优 |
| [burgundy_cpo_klent_5d](burgundy_cpo_klent_5d/README.md) | `burgundy` (`d192×6`, `2.71M`) | 5 天 4×4090 CPO-KLENT 从零训练（纯 `rule_v1` 40 步热启动 vs 线上 `burgundy_2p.onnx`） | 锁定 `3+1` 拓扑 `B3` 档（`3,748.8 wall_smp/s`），`alpha=0.020, beta=1.25`, 3-Follower `vs_leader` 无偏 Retrace + KataGo 开局/中盘探索 + 12× D6 对称增强，120h 共 `19,900` 步运行中 |

算法原理与完整配置指南参见 [docs/TRAINING_ALGORITHMS.md](../TRAINING_ALGORITHMS.md)。
