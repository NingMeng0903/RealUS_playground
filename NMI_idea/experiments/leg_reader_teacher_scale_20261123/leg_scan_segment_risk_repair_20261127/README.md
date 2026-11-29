# 在冻结腿部 v15 和 v16 上续做联合风险验证

最终回波、合并关联、几何风险、六区读图及预算修复见 [本轮审查与复现](REPAIR_REPORT.md)。

腿部 v15 提供六区控制、177 维公开读图输入和跨区域身份后验。腿部 v16 在这套冻结权重上选择局部取证动作，交付要求新回波属于目标血管且整段真实切面合格。统一版 schema-6 是另一条读者实验线，本目录的模拟入口直接调用原 v16，实现和权重分别通过源文件摘要及历史锁校验。

在新布局上重放 v16 四臂带时间对齐的已执行分支。附加一个动作保护候选，对读包与遮包各自选出的动作求两份信念下较小的模型内合格质量。只有新动作的这个分数至少多出 0.02 才采用新动作。该候选在共同执行的动作结果上逐例评分。

对原读包和保护候选分别固定五个公开分数门槛。72 个新布局独立校准十个候选门，用单侧精确二项上界及 Bonferroni 调整，联合违规包括目标回波交错、拒交或整段切面违反。风险上限为 0.20，置信度为 95%。每个布局用一条带，按同一分布独立抽取 R4–R6、形状和难度。36 个新开发布局用于逐例比对。[Learn then Test](https://arxiv.org/abs/2110.01052)

| 36 个开发布局 | 见到真目标 | 交付真目标 | 整段几何合格 | 联合合格 |
|---|---:|---:|---:|---:|
| 遮包＋完整后验 | 29 | 14 | 29 | 10 |
| 读包＋完整后验 | 30 | 14 | 28 | 10 |
| 保护候选 | 29 | 14 | 29 | 10 |

保护候选相对原读包联合合格增 1、损 1。原读包模型内认证 20 段，实际有 14 段联合违规，其中 6 段几何违规。新校准带上的十个风险门均未达到 0.20 上限，开发组放行 0 段。此轮结论限于 v16 局部仿真终点。六区续扫、闭环策略和统一版 Gate 3 分别沿用各自验收入口。

复现时从仓库根目录运行，`H` 指向已获准的 v15 及其依赖资产目录，权重由冻结清单核验。

```bash
L=NMI_idea/experiments/leg_reader_teacher_scale_20261123/leg_scan_segment_risk_repair_20261127
P=/media/camp/EXT_DRIVE/envs/genesis/bin/python
H=/home/camp/Documents/Codex/2026-11-22/new-chat-3/outputs/leg_scan_cli_handoff
R=$(mktemp -d)
unset AGPS_EVAL_HOLDOUT_ALLOWED
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" "$L/run_repair.py" --assets "$H" --out "$R/fresh_v16" --workers 8
```

本次原始 [校准布局](results/fresh_v16/calibration.json.gz)、[开发逐例](results/fresh_v16/development.json.gz)、[统计](results/fresh_v16/audit.json) 和 [锁定清单](results/fresh_v16/protocol.json) 保存在本机。
