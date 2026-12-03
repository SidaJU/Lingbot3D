# 方向五：用动作学习选择未来几何监督

## 针对当前项目的落地方式（2026-12-03，`2d12803`）

**干预位置与对照。** 新版由三帧顶视上下文构成一个 `Z_GD` 块。用于干预的是拼入 VLM 的这一整段表示，控制动作噪声、其余图像和语言输入。在训练阶段二，对输入前缀求动作损失与分区未来重建损失各自的梯度。Gaussian 中心与深度 logits 已经在解码旁支。推理入口缺省以当前帧补历史，报告前缀干预结果时须记录采用了哪种上下文。已有 `build_motion_weight_map` 从 RGB 和深度变化生成运动权重，应保留为主要基线。[Z_GD 生成](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py#L828) · [训练时解码的表示](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py#L1797) · [运动加权](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/geometry/render_loss.py#L119) · [历史缺失时的输入](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py#L1239)

**怎样避免误判。** 首轮只取未来帧存在的样本和可按像素拆解的项。在未来点深度完成像素对应核验前，先用有效 RGB 像素项测试分组梯度，整图 LPIPS 单列。选 `open_laptop`，比较等预算下原有运动权重、固定近未来、分区分时加权以及打乱权重，检查盖沿抓空和正常闭环成功率。若前缀交换几乎不改变动作，或固定近未来效果相当，就降低动态加权优先级。该方向仍首选，理由是部署路径相同且可以单独检验训练信号的作用。梯度相似度加权与训练期 Gaussian 监督均有先例。[梯度相似度加权](https://arxiv.org/abs/1812.02224) · [GaussianDream++](https://arxiv.org/abs/2608.25659)

**目标是提高 RoboTwin 闭环操作成功率。** 训练时调节几何辅助损失，部署时沿用现有策略。当前 world-model 已按画面运动给未来 RGB 加权。以打开笔记本为例，应检验接近盖沿时的小范围几何误差，是否比远期大面积盖面运动更影响动作。[完整实验设计与闭环验收](README.md)

## 第一阶段：确认动作使用几何前缀

在已有第二阶段 checkpoint 上固定观测和噪声，交换同任务不同 episode 的 VLM 输入前缀 `Z_GD`，比较预测动作和闭环结果。均值前缀可作第二种干预。已解码 Gaussian center 和 depth logits 在训练辅助分支上，单独扰动它们无法测出本次动作的敏感度。MTA query 会混合空间信息，把第 i 个 token 的敏感度直接贴到第 i 个图块也需要额外验证。

## 第二阶段：对几何损失分组

在动作损失开启后，对同一前缀分别求有效动作模仿损失的梯度和四组未来几何损失的梯度。四组由近/远时刻与运动/静止区域交叉得到，每组按有效像素归一化。梯度夹角刻画两项损失在该表示上的局部一致程度。跨批次统计梯度范数、方向和波动后，再决定是否训动态加权。建议权重停止梯度、设下限并归一化，总训练步数及几何损失尺度与基线匹配。

固定近未来、已有运动加权、仅用 flow 可靠性、全局梯度加权和打乱区域权重是主要对照。最有辨别力的结果是相同推理预算下，修正基线上的闭环成功率提高，且对应失败类型减少。显存与 GPU 小时需实测。梯度相似度加权本身有明确先例。[Adapting Auxiliary Losses Using Gradient Similarity](https://arxiv.org/abs/1812.02224)

## 与已有工作的关系

| 工作 | 做了什么 | 差异 |
|---|---|---|
| ReconVLA（AAAI 2026 Outstanding） | 用 gaze region 重建迫使 VLA 关注目标 | 重建目标是视觉 token；我们用 action sensitivity 直接加权 Gaussian 重建 |
| FlowVLA（arXiv:2610.16160） | 3D flow 点级+TCP级训练监督，推理移除 | 监督运动；我们用动作梯度反推重建权重 |
| Lift3D-VLA（arXiv:2607.06564） | GC-MAE 静态重建+动态预测自监督 | 无 action-aware weighting |
| GuidedVLA | 用对象/技能/深度注意力头专门化 | 改 action decoder；我们改 reconstruction loss |
| PACER（arXiv:2610.19248） | 用过程证据给 VLA 训练样本重加权 | 加权动作样本；我们加权 Gaussian 像素/token 重建 |
| Focal loss / uncertainty weighting | 按难度或不确定性加权 | 不使用下游动作敏感度 |

## 参考文献

- ReconVLA: Reconstructive Vision-Language-Action Model as Effective Robot Perceiver. AAAI 2026 Outstanding Paper. arXiv:2508.10333. https://arxiv.org/abs/2508.10333
- FlowVLA: Enabling World Dynamics Understanding through Pluggable 3D Flow Learning. arXiv:2610.16160.
- Lift3D-VLA: Lifting VLA Models to 3D Geometry and Dynamics-Aware Manipulation. arXiv:2607.06564.
- PACER: Process-Aware VLA Policy Learning from Human Corrections for Robotic Disassembly. arXiv:2610.19248.

## 新颖性与性能证据

现有文献已覆盖重建辅助、点流与 TCP 对齐，以及紧凑 Gaussian 世界表示。可检验的新增点是：同一前缀中，按几何区域与未来物理时刻估计的监督价值，能否预测并改善控制。当前尚无本项目实测增益。评测应单独报告监督修正、简单加权和完整方法的贡献。[FlowVLA](https://arxiv.org/abs/2610.16160) · [GaussianDream++](https://arxiv.org/abs/2608.25659) · [评测方案](README.md)
