# CT 主动续扫统一版

这套实验检验一件事：在同一条腿、同一预算下，探头主动换窗或回查能否纠正先前对同一条回波的误认，并多交付一段身份与位置都正确的血管。本目录定义读图预热、交替联合训练和最终学生评估的入口。

## 输入与计分

| 输入 | 用途 | 核对位置 |
|---|---|---|
| CT／图谱衍生的 100 个右腿合成几何 | 三个来源包括 BodyParts3D 右腿、镜像左腿和 Open3DModel；源图决定可继承的连接，概率云与平滑形变决定空间位置。100 个布局归于 88 个父组。 | [分组清单](../split_manifest.json)、[分组规则](../split_ct.py)、[几何和回波生成](../ct_capture.py) |
| SMPL-X 体形、姿态、皮肤与近似骨遮挡 | 在相同血管几何上改变体形与投影，以探头动作采集匿名候选回波；模拟器可以复现相同解剖与噪声条件。 | [物理采集](../physical_v3/capture_physical.py)、[长尺度形变](../stress_geometry.py) |
| 真实 Blender retarget 网格及归档的对应关系 | 冻结后的外部结构迁移测试。同一模型上的不同噪声带共享同一个解剖分母。 | [原生网格切面](../blender_adapter.py) |

实验用候选回波、接触位置和探头姿态表达一次采集。每个病例给出公开任务请求。全腿任务报告六站主干、侧支和两者同时达标；局部续扫报告近距离连续追踪。有提示时，已采回波最多在开局获一次人工指认。无提示时从预设体表位置开始。两个模式分别保留定位失败、未见目标、误交和超时的分母。

权重拟合、调参、校准、验证、最终强扰动 CT 的父组数分别为 40、8、16、14、10。同父组的体形、删支版本和噪声带始终在同一分区。开发期的强形变从开发用父组生成。统一版将训练父组再分为 32 个拟合父组和 8 个读图门控父组，普通与强扰动配对使用这 8 个父组。16 个校准父组分为两批，分别用于首次校准与教师反馈后的重新校准。最终 14 个验证父组单列。数据准备需依照本机既有资产映射；初次检出请先核对下表。

| 资产 | 现有物理采集入口使用的位置 |
|---|---|
| 血管节点、连接、半径与父组编号 | 实验同级的 `leg_scan_segment_risk_repair_20261127/topology_review_20261128/longitudinal_junction_gt_20261128/junction_geometry.npz` |
| 近似骨骼与中性皮肤 | 上述 `topology_review_20261128/bone_conditioned_gt_20261128/bone_reference.npz` 和 `/media/camp/PEI_T7/SMPLX_Vascular_Probability_Cloud/neutral_smplx_surface_mm.npz` |
| SMPL-X 与调和图谱 | [运动学源文件的默认路径和校验值](../../../anatomical_gps_unified_20261126/sim/smplx_dynamic_atlas.py) |
| 原生 Blender 网格、重定向网格、候选中心线和节点映射 | [冻结适配器的 DEFAULT_STAGES、DEFAULT_GEOMETRY、DEFAULT_LINES、DEFAULT_RELATIONS](../blender_adapter.py) |

训练与绘图的 Python 依赖包括 NumPy、SciPy、PyTorch、Numba、threadpoolctl、Matplotlib 和 scikit-learn。读图阶段的线性探针及 t-SNE 都使用 scikit-learn。外部资产路径与已安装包请在首次执行前核对。

## 审查顺序

1. 检查开局及采集的时间边界。公开学生只能使用已执行动作获得的回波，身份、删支真值、未采的替代窗口留在监督与评分端。
2. 检查同一条旧回波在复查前后的身份、可信度与地址。记录改对、改坏、有效覆盖、误交风险和六站严格交付。所有消融使用相同父组和噪声。
3. 检查教师采到的轨迹如何进入多轮读图器微调与重新校准，再检查学生如何用最终读图器重放教师数据并在线学习。确认每个下游入口核验上游证据。
4. 检查固定探针上的高维图距和实际体表动作，再看降维图。跨阶段比较须保持探针和任务一致。最终策略和强 MPC 使用相同读图器、动作菜单、时限、路程与起始条件。

[理论与验收定义](../UNIFIED_THEORY.md) · [全腿原协议](../PROTOCOL.md) · [局部原协议](../CUED_PROTOCOL.md)

## 模块与训练证据

以下入口从实验目录 `leg_scan_ct_active_20261129` 解析。每一行是独立阶段；审查时可以直接打开源码。

| 阶段 | 入口 | 重点审查 |
|---|---|---|
| 配对采集 | `python -m unified.capture` | [CT 采集与实际切除侧支](capture.py)。相同开局分为等时原窗复查和换窗／追踪复查，保存已采的真实包地址、时钟和路程。 |
| 1　读图预热与消融 | `python -m unified.reader_train fit / calibrate / gate / freeze`（每次选一个子命令） | [证据图与身份假设](reader.py)、[材料 IPE 和谱特征](reader_geometry.py)、[训练损失](reader_objective.py)、[同址配对与验收](reader_eval.py)。开／关 IPE 各自拟合、校准。输出 `learning_curves.json`、`panels/`、`gate.json` 与通过后才可发布的读图器 bundle。 |
| 2　教师和公共代理 | `python -m unified.teacher fit` | [教师训练](teacher.py)、[独立历史编码器与更新规则](policy_learning.py)。在已冻结读图器上执行带时间和路程上限的实际动作，训练特权教师及仅看公共历史的代理。报告代理在同接口强 MPC 前的表现。 |
| 3　教师反哺读图 | `unified.teacher collect` → `unified.reader_train` 重新拟合、校准、验收与冻结 → `unified.teacher refine` | 默认两轮真实教师反馈，保留原始训练数据和无 IPE 对照。每轮读图器过门后，按同一新读图器更新教师、公共代理和 MPC。 |
| 4　公开学生在线学习 | `python -m unified.student` | [学生训练与混合回放](student.py)、[强 MPC、配对评价与探针](policy_analysis.py)。教师数据用于暖启动；在线阶段每个更新批次各半来自冻结教师与实时学生轨迹。检查实际新采趟数、actor/critic 统计、误交、耗时与路程曲线。 |
| 冻结与外部评估 | `python -m unified.deployment freeze / validate / deploy`（依次独立执行） | [验证与部署](deployment.py)。固定权重、代码、任务请求、配对噪声与预算。先用 14 个验证父组检查学生和强 MPC；通过后在 10 个强扰动 CT 父组与一个原生 Blender 模型上分别评分。 |
| 可视化 | `python -m unified.visualize embedding / actions / trace` | [固定探针、动作概率及实走体表轨迹](visualize.py)。读图器用相同病例和回波地址比较各 epoch；学生用相同已采历史比较动作概率，并另外画两份检查点实走轨迹。 |

目录中 `cued` 表示局部六点续扫任务；`cue_offered`、`cue_valid` 分别表示是否分配了开局点击、是否取得了点击。局部任务也单独评估无提示启动。

### 读图阶段命令示例

这里的命令供首次执行前逐项审查。设 `D` 指向本轮采集目录，`R` 指向全新的运行目录，`device` 取 `cuda` 或 `cpu`。每份公开档案对应同名的 `_private.npz` 监督／评分文件。采集入口分别为两项任务输出 `capture_full.npz` 和 `capture_cued.npz`。

```bash
python -m unified.capture --split fit --out-dir "$D/fit" --blocks 6
for partition in tune calibration reader_gate stress_dev; do
  python -m unified.capture --split "$partition" --out-dir "$D/$partition" --blocks 4
done
python -m unified.reader_train fit --out "$R/ipe" --device "$device" \
  --full-train "$D/fit/capture_full.npz" --cued-train "$D/fit/capture_cued.npz" \
  --full-tune "$D/tune/capture_full.npz" --cued-tune "$D/tune/capture_cued.npz"
python -m unified.reader_train calibrate --out "$R/ipe" --device "$device" \
  --full-public "$D/calibration/capture_full.npz" --cued-public "$D/calibration/capture_cued.npz"
python -m unified.reader_train gate --gate-mode warmstart --out "$R/ipe" --device "$device" --ablation "$R/no_ipe" \
  --full-public "$D/reader_gate/capture_full.npz" --cued-public "$D/reader_gate/capture_cued.npz" \
  --full-stress "$D/stress_dev/capture_full.npz" --cued-stress "$D/stress_dev/capture_cued.npz"
python -m unified.reader_train freeze --out "$R/ipe" --bundle "$R/reader_frozen"
```

权重在调参父组上选择。全腿与局部各按是否分配提示分别汇总，再按同址纠错、双帧正确率与覆盖、续扫结果及 NLL 的排名综合选 epoch。排序分项记录在 `learning_curves.json` 和 `fit.json` 中。正式门控与校准仍使用各自的分区。

正式采集默认每个拟合父组 6 个 block，其余分区 4 个。拟合档强形变占 30%，调参档占 20%，比例按整 block 取整。普通门控和两批校准使用常规形变，`stress_dev` 使用强形变。每个 block 中四种可见／缺支条件及两种提示分组共享形变和噪声带。父组是区间估计单位。

运行 gate 前，在同批数据上用 `--materials off` 拟合 `$R/no_ipe`，并在相同校准档上单独标定。预热门要求风险上界 ≤ 0.28、覆盖 ≥ 0.25，同时检查新证据相对复查前和等时原窗的旧址判读、近端图谱支援率与强形变消融。脚本整腿完成数列在 `diagnostic_scripted_route`。

[读图入口与参数](reader_train.py) · [固定探针](reader_panel.py) · [采集、预算与公开观察量](policy_env.py)

### 多轮教师反馈

读图预热是第 0 轮。通过并冻结后，使用该读图器启动第 1 轮教师。设 `$R` 为预热目录，后续轮的读图结果各放独立目录。默认总轮数为 2。需要 1 或 3 轮时，在首次 reader fit 和各教师入口指定同一个 `--total-rounds`。

\`\`\`bash
python -m unified.teacher fit --round 1 --reader "$R/reader_frozen" --out "$R/teacher_r1" --device "$device"
python -m unified.teacher collect --round 1 --reader "$R/reader_frozen" \
  --previous "$R/teacher_r1" --out "$R/feedback_r1" --device "$device"
\`\`\`

第 1 轮更新两套读图器。保留原来的 train/tune 档案，加入以下读图 fit 参数。IPE 臂从上轮冻结 bundle 恢复。对照臂从上轮已核验过的独立 no-IPE 拟合目录恢复。两臂用相同反馈和超参。

\`\`\`text
--round             1
--resume            <previous_ipe_bundle 或 previous_no_ipe>
--previous-reader   $R/reader_frozen
--teacher-gate      $R/teacher_r1/teacher_gate.json
--feedback-manifest $R/feedback_r1/feedback.json
--full-extra        $R/feedback_r1/full.npz
--cued-extra        $R/feedback_r1/cued.npz
\`\`\`

每轮使用预先登记的新 `reader_gate` 与 `stress_dev` 种子。中间轮沿用预热的独立校准父组。gate 增加 `--teacher-gate` 和 `--prior-gates`，后者按时间顺序传入所有早期冻结 bundle 的 `gate.json`。程序核对每轮的病例和噪声带。闭环评估在同批新门控病例上让同一个公开教师分别使用旧读图器和候选读图器，保留已执行轨迹、全腿主干和侧支联合交付证据。

第 2 轮用第 1 轮冻结的读图器继续训练教师。例中 `$R1` 是第 1 轮读图结果，`$R2` 是第 2 轮结果。保持相同设备与预算。

\`\`\`bash
python -m unified.teacher refine --round 2 --reader "$R1/reader_frozen" \
  --previous-reader "$R/reader_frozen" --previous "$R/teacher_r1" \
  --feedback "$R/feedback_r1" --out "$R2/teacher" --device "$device"
python -m unified.teacher collect --round 2 --reader "$R1/reader_frozen" \
  --previous "$R2/teacher" --out "$R2/feedback" --device "$device"
\`\`\`

按第 1 轮的接口拟合两臂并指定 `--round 2 --final-round`。反馈参数可以传两个按相同顺序排列的文件列表，来自当前及已验证的历史轮。本轮首次使用 `calibration_stage3` 校准，随后执行 `--gate-mode release`。最终风险上界 ≤ 0.20，覆盖 ≥ 0.25。六个 IPE 强形变放行分组均须证实正增益。通过后才有 `release_ready=true` 的冻结 bundle。

\`\`\`bash
python -m unified.teacher refine --round 2 --final --reader "$R2/reader_frozen" \
  --previous-reader "$R1/reader_frozen" --previous "$R2/teacher" \
  --feedback "$R2/feedback" --out "$R2/teacher_final" --device "$device"
python -m unified.student --reader "$R2/reader_frozen" --teacher "$R2/teacher_final" \
  --out "$R2/student" --device "$device"
\`\`\`

学生固定探针可从 `policy_probes_fit.npz` 与 `policy_probes.npz` 生成跨检查点对齐图。使用 `visualize embedding --kind student --color action|entropy|bone-shadow` 选择动作类别、熵或骨影着色，投影以最后给出的检查点作参照。骨影用实际已采位置的离线评分信息标注。实际接触轨迹存于 `probe_traces_before.json` 与 `probe_traces_after.json`，可输出 3D 路径与展开的材料坐标 `(θ,h)` 图。训练期间的阶段报告在各自的 `learning_curves.json`、`evaluation.json` 和 gate 文件内。
