# LingBot 3D 与官方 GaussianDream 的当前差异

本文按当前 4D 服务器上的实现和本地 GaussianDream 源码更新。已被修复或已经对齐官方的内容不再列为 Diff；只保留仍会影响重建质量、VLA 接口或实验结论的差异。

## 已经对齐、从 Diff 中移除的内容

以下部分已经与官方实现一致：

- decoder 的静态深度参数化：`depth = 8 * sigmoid(logits)`；
- Gaussian scale：`softplus(scale_raw) * 0.01`；
- opacity：`sigmoid`；
- rotation 归一化；
- SH mask、9 个有效 SH 系数到 renderer 所需布局的转换；
- GeometryHead 与 AppearanceHead 的分离；
- fused Gaussian rasterizer；
- principal point 和半像素中心的相机投影约定；
- RGB loss：`0.85 * D-SSIM + 0.15 * L1`；
- LPIPS 的可选配置及权重 `0.1`；
- scale、opacity、edge smooth 的官方权重：`0.001 / 0.01 / 0.01`；
- current-frame loss 的整体权重：stage1 为 `0.5`，stage2 继续乘 `0.1`；
- depth loss 不再被 `gaussian_render_loss_weight` 重复缩放；
- decoder 的 depth loss 范围统一为 `0.05~8.0`。

## 当前仍存在的真实差异

### Diff 1：VGGT 特征经过 LingBot 专用 adapter

官方 GaussianDream 的 Gaussian encoder 直接围绕 VGGT/aggregator 特征组织多尺度几何信息。当前 LingBot 使用：

```text
VGGT feature
  -> Gaussian3DPrefixAdapter
  -> LingBot hidden state
  -> Gaussian decoder
```

当前 adapter 直接取 top/agent 视角的 256 个 VGGT 空间 token，并用一个线性层从 2048 维映射到 LingBot hidden width 2560。它没有可学习 query，也没有跨视角 cross-attention；随后 decoder 内部再映射到所需的 2048 维。

这两个接口投影是接入 VLA 必需的，但会改变特征分布。官方的 VGGT3DGSModel 并不经过 LingBot VLA 的 hidden state，因此当前 decoder 虽然参数化对齐，输入特征语义仍不完全相同。

### Diff 2：当前只做静态单视角，不做官方时序路径

当前第一版只使用同一时刻的 top/agent RGB。官方还包含多帧组织、frame position、MTA/未来帧 Gaussian 结构和时序一致性监督。静态版本便于先验证重建，但不能利用跨帧信息消除遮挡和补充不可见表面。

### Diff 3：深度 target 的数据来源和数值语义不同

官方 GaussianDream 的公开生成脚本把 DA2 输出直接保存为 depth，训练时直接读取并用线性 L1。当前 RoboTwin 训练集的 parquet 没有 simulator depth 字段，`gaussian_depth_targets` 来自离线 DA2 sidecar。

当前 sidecar 统计表现为“近处值大、远处值小”，而 decoder 输出是 metric-like depth（近小远大），因此当前保留了单调逆变换：

```python
depth = 8.0 / (disparity + offset)
```

这一步是为了纠正 RoboTwin sidecar 与 decoder 的方向差异，但 `offset=1.0` 是工程启发式，并非官方源码中的步骤。它可能压缩 target 的深度对比度。长期应从 RoboTwin 原始 HDF5 提取 simulator metric depth，生成真正的 metric depth sidecar，然后关闭该逆变换。

### Diff 4：当前主训练路径仍是单帧 Gaussian reconstruction

官方将 depth、render 和 current-frame reconstruction 纳入明确的阶段化训练路径。当前项目已对齐 stage1/stage2 的权重关系，但主训练仍通过 LingBot 的单帧 Gaussian 分支进入 VLA；官方的 future-frame/world-model 监督、静态模板复用和完整时序共享状态尚未完全接入。

### Diff 5：当前没有官方预训练的完整 VGGT3DGSModel 权重路径

当前使用冻结 VGGT 加 LingBot 自己的 adapter、decoder 和 LoRA/投影层。官方的完整 VGGT3DGSModel 包含其训练过的聚合器和 Gaussian 头。即使底层 VGGT checkpoint 相同，当前系统也不是官方完整模型的权重初始化，因此不能期待仅靠 decoder 参数对齐就复现官方论文效果。

## 当前最值得优先修复的工程问题

1. 使用 RoboTwin 原始仿真 depth 生成 metric depth sidecar，消除 DA2 target 的启发式尺度映射。
2. 确保 top RGB、depth、intrinsics、extrinsics 使用同一 frame index 和同一 resize 变换。
3. 记录 37×37→16×16 空间池化前后的边界响应，以及每个 Gaussian 的 projected radius，排除表示瓶颈和过大 splat footprint。
4. 在单帧静态重建稳定后，再接入官方时序和 world-model supervision。

# 面向 IJCAI 的创新方向

下面的方向都建立在现有“VGGT → Gaussian decoder → Gaussian prefix → VLA”架构上，目标是同时提高 3D 重建质量和下游操作成功率。它们不是简单增加一个 loss，而是利用当前系统中真实存在的表示瓶颈。

## 方向一：操作驱动的几何 token 分配

当前 top 视角的 37×37 VGGT patch grid 被固定池化成 16×16、256 个 token。可以让有限 token 预算由几何与动作共同决定，在保持 256 个 prefix token 的同时改变空间采样：

```text
VGGT feature/depth/confidence + action/末端位姿
    -> object/contact/occlusion saliency
    -> adaptive query allocation
    -> fixed-length Gaussian prefix
```

让靠近末端执行器、物体边缘、接触面和遮挡边界的区域获得更密集的 token，让平坦背景获得更少 token。这样方法贡献是改造官方均匀 16×16 pooling，把有限 prefix 容量分配给对动作最有用的几何区域。

可做的具体机制是：用末端投影距离、depth gradient、VGGT confidence 和历史帧不一致性产生 saliency，再用 saliency 调制可微分的空间重采样或 token budget。论文中可比较 uniform 16×16 pooling、depth-aware pooling、action-aware pooling 和完整方法。

## 方向二：接触几何场，而不是全局法线监督

法线方向本身有价值，但整图 normal loss 容易被背景和无关表面主导。可以构造一个 contact geometry field，联合预测：

- 表面法线；
- 到末端执行器的 signed distance；
- 接触概率；
- 局部曲率或平面类别。

监督重点放在夹爪附近、物体接触候选区和动作轨迹附近。Gaussian 的颜色和深度负责视觉重建，contact field 负责让表征保留“哪里能接触、表面朝向如何、距离是否合适”。

这个方向比单独 normal loss 更贴近 VLA 的决策需求，适合在 insertion、placement、stacking、打开/关闭等接触密集任务上验证。

## 方向三：多视角不确定性驱动的 Gaussian 表征

当前每个 Gaussian 基本接受相同形式的监督，但 VGGT 在遮挡、反光、边界和跨视角不一致区域的可靠性不同。可以为每个 token/Gaussian 预测 uncertainty，并让它控制：

```text
depth loss 权重
normal/contact loss 权重
跨视角一致性权重
prefix token 保留概率
```

不确定性输入可以来自 VGGT confidence、不同视角重投影误差、RGB residual、depth gradient disagreement 和 opacity。模型学到的不只是 Gaussian 参数，还学到“哪些几何更可信”。

这可以解释许多当前失败案例：模糊背景不应得到和清晰物体边界一样强的监督，遮挡区域也不应被强行当作确定几何。

## 方向四：Gaussian 作为可验证的 3D 工作空间

让 VLA 不直接消费一串不可解释的 Gaussian prefix，而是增加一个可验证的 workspace 查询接口。动作专家可以查询：

- 末端执行器到物体表面的距离；
- 局部法线；
- 夹持区域的平面稳定性；
- 目标物体与障碍物的 3D 间隙；
- 多视角重建置信度。

这些查询由 Gaussian field 通过 differentiable ray/point query 提供。训练时加入“动作前几何查询”和 action prediction 的一致性约束。这样 3D prefix 不只是视觉 token，而是能被动作专家验证和读取的结构化工作空间。

## 方向五：重建质量与动作价值的联合训练

当前 RGB/depth loss 默认所有像素同等重要。可以利用动作预测对 Gaussian 误差的敏感度，估计哪些空间区域对 action loss 最重要：

```text
Gaussian perturbation -> action change sensitivity
    -> action-aware reconstruction weighting
```

如果某个物体边界的微小深度误差会显著改变动作，就提高该区域的重建权重；如果背景误差几乎不影响动作，就降低其权重。这样可以让重建目标从“整张图平均好看”变成“对操作真正有用”。

## 最推荐的论文组合

最适合当前项目、实现风险相对可控、也容易形成完整论文故事的是：

```text
Action-Geometric Adaptive Gaussian Prefix

操作驱动 token 分配
+ uncertainty-aware Gaussian supervision
+ contact geometry auxiliary field
```

主线可以表述为：固定长度的 3D prefix 容量有限，而 VLA 需要的是与动作相关的几何。方法在官方单视角 16×16 表示基础上，根据动作、历史一致性和几何不确定性，把 token 与监督集中到接触面、边界和遮挡关键区域，并通过 contact geometry field 把 Gaussian 表征连接到动作专家。

建议实验设置：

1. 原始 Gaussian prefix baseline；
2. 只加 uncertainty weighting；
3. 只加 adaptive token pooling；
4. 只加 contact geometry；
5. adaptive pooling + uncertainty；
6. 完整方法。

指标同时报告：

- RGB render PSNR/SSIM/LPIPS；
- depth AbsRel、RMSE、边界梯度误差；
- Gaussian projected edge sharpness；
- 任务成功率；
- 接触/放置/插入子任务成功率；
- token 保留率和显存开销。

这样论文贡献同时覆盖表示、几何监督和下游决策，能够解释为什么重建质量提升会转化为 VLA 操作收益。
