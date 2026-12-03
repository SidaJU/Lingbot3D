# 面向 IJCAI 的创新方向

当前 world-model 由 VGGT 多层特征经 MTA 生成 1024 个前缀 token。动作专家读取前缀，训练时 Gaussian decoder 从 VLM 的同一前缀段解码场景。以下为初始提案。以闭环成功率为目标时，优先做方向五的前缀干预，并把监督修正单列为基线。[七项代码核验、落地与评测方案](innovation_directions/README.md)

## 方向一：操作驱动的几何 token 分配

当前 4D top-view 配置将 VGGT 的多层 patch 特征池化为 32×32，再由 MTA 产生 1024 个前缀槽位。可在相同预算下改变 MTA 所读的局部采样位置：

```text
VGGT feature/depth/confidence + action/末端位姿
    -> object/contact/occlusion saliency
    -> adaptive query allocation
    -> fixed-length Gaussian prefix
```

让靠近末端执行器、物体边缘、接触面和遮挡边界的区域获得更密集的 token，让平坦背景获得更少 token。这样方法贡献是调整 MTA 输入的 32×32 空间采样，把有限 prefix 容量分配给对动作最有用的几何区域。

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

现有未来 RGB 重建已经按画面运动加权。可以在进入 VLM 的共享前缀上比较动作梯度与各区域重建梯度的方向，检验哪些区域和预测时刻能帮助当前操作。解码后的 Gaussian center 和 depth logits 属于训练辅助分支，直接扰动它们不会改变同次前向给出的动作。[方向五实施稿](innovation_directions/05_action_aware_reconstruction_weighting.md)

## 初始组合提案的消融备忘

以下实验组合适用于有可靠接触标签、且已观察到空间采样瓶颈的情况。若首要指标是操作成功率，先执行方向五的单因素实验。[最新优先级与继续投入判据](innovation_directions/README.md)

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

用配对闭环评测检验重建指标的变化是否伴随任务成功率提高。
