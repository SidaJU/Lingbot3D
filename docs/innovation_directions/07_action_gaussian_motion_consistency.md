# 方向七（新增）：动作流与 Gaussian 未来运动的双向一致性

## 针对当前项目的落地方式（2026-12-03，`2d12803`）

**先对齐时间、单位和对象。** 当前动作字段是双臂关节和夹爪开合。对关节动作先撤销归一化，并按配置还原绝对关节角，再用机器人正运动学和相机外参投影末端及连杆上的点。未来几何标签的间隔是 `(chunk_size−1) × offset` 帧；chunk 为 50 时首个目标已在 +49，后四个超出当前动作块的时间覆盖。第一版只用时间戳确实重叠的窗口。DA2 三维位移带伪深度单位，未标定时优先比较可见机器人点的像素位移，与仿真几何对齐后再比较米制位移。[RoboTwin 字段映射](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/configs/robot_configs/robotwin.yaml#L1) · [时间偏移](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/data/vla_data/base_dataset.py#L334) · [3D flow 坐标](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/tools/generate_flow_for_robotwin.py#L131) · [未来 Gaussian 位移](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/geometry/gaussian_decoder.py#L517)

**物理关系和验收。** 先只看机械臂本体，再加入稳定夹持的刚体。刚体旋转时需变换每个点；推、滑、开盖各有自己的约束，接触发生也不能直接令物体位移等于腕位移。在 `lift_pot` 比较原策略、只做末端轨迹监督、单向一致、双向一致，匹配标签与训练预算。分别记录单侧脱手率、锅是否离桌和完整成功率。FlowVLA 已用点流与 TCP 联合监督，GeoPredict 已用预测关键点轨迹指导 Gaussian 细化。只在双向项比这类简单对照更能减少闭环失败时，才支持独立贡献。[FlowVLA](https://arxiv.org/abs/2610.16160) · [GeoPredict](https://arxiv.org/abs/2512.16811)

## 一句话

不要只把 action loss、3D flow loss、Gaussian future loss 并列相加；显式约束“动作块隐含的末端/物体运动”和“未来 Gaussian 中心的位移”在相同 horizon 上互相一致。

## 研究动机

GaussianDream 已经有：

```text
L = L_action + λ_GD * (L_render + L_depth + L_3dflow)
```

但它们主要是**并列损失**：动作专家学动作，未来高斯头学场景运动，二者通过共享 prefix 间接联系。

LaMP、GeomVLA、UniFlowWAM 把 3D 场景流作为 motion prior 条件动作专家，但通常是**单向**：motion → action。

FlowVLA 已有场景点流与末端运动监督。可研究的差异是显式区分机器人本体、稳定抓持和滑动接触，并检验两个预测分支互相约束的额外收益。[FlowVLA](https://arxiv.org/abs/2610.16160)

## 具体例子

以“推动盒子”为例：

- 动作块第 h 步末端位移为 Δa_h；
- 若夹爪接触盒子，盒子表面对应的 Gaussian 中心应产生与 Δa_h 相容的位移；
- 若两者不一致，说明 action expert 和 future Gaussian head 学到的是两套物理世界。

一致性约束能让二者共享同一个短时程动力学解释。

## 方法怎么做

定义 action-to-motion：

```text
Δp_h = FK(q_h) - FK(q_0)       # 末端位置位移
d_g,h = μ_h - μ_0              # Gaussian 中心位移
```

对接触相关 Gaussian 子集 G_c：

```text
L_a2g = || d_g,h - R_h Δp_h ||₂
```

反向 motion-to-action：

```text
Δp̂_h = f_action_inv(d_g,h, contact_mask)
L_g2a = || Δp̂_h - Δp_h ||₂
```

也可以不显式反解，而是让 action latent 与 Gaussian motion latent 做对比学习：

```text
InfoNCE(action_latent_h, gaussian_motion_latent_h)
```

总目标：

```text
L = L_action + λ_render L_render + λ_depth L_depth
  + λ_flow L_3dflow
  + λ_sync (L_a2g + L_g2a)
```

推理时移除 Gaussian decoder 和 future head，保留 prefix，符合 GaussianDream 的非对称部署。

## 与已有工作的差异

| 工作 | 关系 | 差异 |
|---|---|---|
| GaussianDream | action loss 与 3D flow/render/depth loss 并列 | 没有显式 action↔Gaussian motion consistency |
| LaMP | motion expert 隐藏状态条件 action expert | 单向 motion→action，不是双向一致 |
| GeomVLA | 3D flow 几何注意力注入 action denoiser | 没有 future Gaussian center 与 action displacement 对齐 |
| UniFlowWAM | 3D flow 作为独立模态与动作联合注意力 | 无 Gaussian 表示，也无双向 alignment |
| GeoPredict | 未来关键点轨迹 + 未来 3D Gaussian 并行预测 | 两个辅助任务并列，track 用于 Gaussian refinement，不做动作一致性损失 |
| SEAM/ChunkFlow | chunk 间一致性 | 是 action-action consistency，不是 action-geometry consistency |

## 参考文献

- GaussianDream: A Feed-Forward 3D Gaussian World Model for Robotic Manipulation. arXiv:2605.20752.
- LaMP: 3D scene flow as latent motion prior for VLA. arXiv:2603.25399.
- GeomVLA: Unifying Scene, Motion, and Action in 3D. arXiv:2609.13812.
- GeoPredict: Leveraging Predictive Kinematics and 3D Gaussian Geometry for Precise VLA Manipulation. arXiv:2512.16811 / CVPR 2026.
- UniFlowWAM: 3D scene flow as a modality in world-action models.

## 实验建议

- 基线：GaussianDream-style 并列损失。
- 变体：只 a2g、只 g2a、双向、加 contact mask、不加 contact mask。
- 指标：任务成功率、future depth error、3D flow endpoint error、action-Gaussian motion error。
- 关键诊断：若 action-Gaussian motion error 下降但成功率不升，说明一致性学到但未进入决策。

## 风险

- 夹爪未接触物体时，动作位移不应等于物体高斯位移；必须 contact mask；
- 旋转动作需要 SE(3) 对齐，不能只用 xyz；
- 双向损失可能过强，压制动作多模态性，需用 stop-gradient 或弱权重。

## 空白性结论（2026-12-02 二次核验）

结合 FlowVLA 和 GeoPredict，此方向与已有的点流监督和轨迹引导几何预测有直接重叠。双向约束需要以单向监督、相同标签预算和相同推理成本作为对照。当前可作为有条件的备选，尚无本项目的成功率结果。
