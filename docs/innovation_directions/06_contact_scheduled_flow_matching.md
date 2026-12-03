# 方向六（新增）：接触场调度的 Flow Matching 去噪

## 针对当前项目的落地方式（2026-12-03，`2d12803`）

**现有采样器支持的粒度。** `sample_actions` 用一个标量 ODE 时间与固定步长更新整个 action chunk。物理轨迹中第 h 帧与积分时间 t 是两个轴。第一版可按本次重规划是否接近接触，为整个 chunk 选积分步数；原草案的逐动作位置步长需要相应的训练时间条件和采样器。方向二才会提供预测接触头，当前可先用仿真真值阶段测可达到的上限。[步长与采样循环](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py#L2320) · [接触标签来源](02_contact_geometry_field.md)

**怎样判断是加速还是提升成功率。** 在相同场景种子和重规划频率下，同时比较固定均匀积分、固定非均匀积分、随机分配步数、真值接触调度。让随机组和接触组使用相同的步数分布，再报告平均速度场调用次数、端到端 P50/P95 延迟、接触阶段失败率和完整成功率。真值调度能在相同预算下改善结果，再换为可部署的预测接触信号，并计入其计算时间。若只缩短延迟，就按效率贡献报告。已有工作分别调整积分步长或实际执行的动作长度，比较时固定后者。[非均匀两步去噪](https://arxiv.org/abs/2609.39822) · [自适应动作执行长度](https://arxiv.org/abs/2604.04161)

## 一句话

用 Gaussian 预测出的 contact field 和 uncertainty，动态决定 action chunk 的 flow matching 去噪步数、时间步采样和每步修正强度：非接触阶段粗去噪，接触关键阶段细去噪。

## 研究动机

现有 flow matching VLA 通常用固定 10 步欧拉积分。最近的加速工作发现：

```text
前几步：速度场方向稳定，可以大步走
最后几步：方向和幅值集中修正，需要细步
```

例如：

- VLA-Rolling 用 action tail 置信度决定步数；
- AAC 用采样动作熵决定执行多少步；
- Two-step flow denoising 用固定非均匀 schedule `1 → 0.3 → 0`；
- N0-VTLA / T-Rex 用实时触觉专家接管后半段去噪。

但截至目前检索，没有发现：**用视觉重建得到的 Gaussian contact field（无触觉传感器）来调度 flow matching 去噪过程**。

## 具体例子

以“抓起杯子的瞬间”为例：

```text
t=0..35：夹爪自由空间移动，接触概率低
t=36..42：接近杯壁，接触概率快速上升
t=43..50：夹持和抬起，接触概率高
```

固定 10 步去噪会在所有阶段花相同计算量。更合理的做法：

- 非接触阶段：长步长，少量 NFE；
- 接触临界阶段：短步长，高精度修正；
- 接触后阶段：中等步长，保持轨迹稳定。

## 方法怎么做

先由 Gaussian decoder 预测 contact map：

```text
C_t ∈ [B, N]      # 每个 Gaussian 的接触概率
U_t ∈ [B, N]      # 对应 uncertainty
```

聚合为 chunk-level contact schedule：

```text
c_h = max/mean over contact-relevant Gaussians at horizon h
```

得到每个 horizon 的风险分数：

```text
r_h = c_h * (1 + λ u_h)
```

用 r_h 做两件事：

1. 时间步采样加权：

```text
p(t) ∝ 1 + α * mean_h r_h(t)
```

让训练更多关注接触临界时刻。

2. 推理步长调度：

```text
dt_h ∝ 1 / (ε + r_h)
```

接触风险越高，欧拉步长越小，去噪步数越多。

也可以做成 two-expert：

```text
action expert: 处理低接触阶段
contact-refinement expert: 在高接触阶段接管后半段去噪
```

但不依赖触觉传感器，而是依赖 Gaussian contact field。

## 与已有工作的差异

| 工作 | 调度信号 | 是否有 Gaussian contact field | 差异 |
|---|---|---|---|
| VLA-Rolling（arXiv:2610.25043） | action tail 置信度 | 否 | 复用旧 tail，不用 3D 接触几何 |
| AAC（arXiv:2604.04161） | 采样动作熵 | 否 | 只改执行 chunk 长度 |
| Two-step flow denoising（arXiv:2609.39822） | 固定非均匀 schedule | 否 | schedule 与场景无关 |
| N0-VTLA / T-Rex | 实时触觉 token | 否 | 需要触觉硬件 |
| SplatWAM | 高斯世界模型与动作联合 | 没有调度去噪步数 | 预测高斯 rollout，不调度 action flow |

## 参考文献

- VLA-Rolling: Fewer Denoising Steps, Better Control via Adaptive Action Reuse. arXiv:2610.25043.
- Adaptive Action Chunking at Inference-time for Vision-Language-Action Models. arXiv:2604.04161.
- Toward Real-Time VLAs: Stage-Aware Two-Step Flow Denoising and System-Level Evaluation. arXiv:2609.39822.
- N0-VTLA: Scaling Vision-Tactile-Language-Action Model with Latent Tactile Tokens.
- SplatWAM: Splatting World Action Models for Real-Time 3D Imagination.

## 实验建议

- 基线：固定 10 步；固定 5 步；均匀降低 NFE。
- 方法：contact-schedule 平均 5–7 步，接触区保持 10 步等效精度。
- 指标：成功率、接触阶段动作误差、NFE、延迟。
- 消融：只用 contact、只用 uncertainty、去掉 schedule 只改 loss 权重。

## 风险

- contact map 若滞后，会错过最佳调度时机；
- 动态调度让并行 batch 内不同样本步数不同，工程实现复杂；
- 需要证明不是简单“更多步数”带来的收益，必须控制总 NFE。

## 空白性结论（2026-12-02 二次核验）

本轮查到的相近工作分别利用积分阶段、动作复用或执行长度降低延迟。尚待验证的是，接触阶段能否预测额外积分计算的实际价值。可先用仿真真值做等预算实验，再评估视觉接触预测误差会损失多少收益。
