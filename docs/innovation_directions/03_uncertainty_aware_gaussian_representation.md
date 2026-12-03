# 方向三：多视角不确定性驱动的 Gaussian 表征

## 针对当前项目的落地方式（2026-12-03，`2d12803`）

**现有可靠性信号。** top-view 配置关闭 VGGT 深度目标，Gaussian 支路使用顶视图。三个历史时刻不能提供三台相机的同步几何对应。现有 flow 生成器已计算前后向像素位移残差 `fb_err`，写盘时只保留筛选后的 flow 和二值有效掩码。第一版可在重算的一小批回合里保存阈值化前的连续残差。若要加入腕部视角，需要目标时刻的腕相机外参、可见性和同一点的跨视图对应。[深度目标配置](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/configs/vla/robotwin/robotwin_4d_topview.yaml#L208) · [前后向残差](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/tools/generate_flow_for_robotwin.py#L121) · [sidecar 写入字段](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/tools/generate_flow_for_robotwin.py#L195)

**先做校准。** 在留出回合里，按残差分桶，用仿真物体位姿和可见点对应计算真实像素运动误差，分别看夹爪、物体边界和背景。若误差随残差稳定上升，才比较均匀权重、现有有效掩码、连续可靠性加权。固定每批总权重，报告随机视角或遮挡下的任务成功率，以及最容易被降权的接触阶段是否退化。已有工作用 VGGT 置信度加权重建；本项目先把校准后的可靠性作为方向五的简单对照。若只能改善深度图，证据只支持重建收益。[Confidence matters](https://arxiv.org/abs/2608.06117)

## 一句话

让每个 token/Gaussian 自带一个 uncertainty，用它控制深度、法线/接触、跨视角一致性、prefix token 保留概率，而不是把所有区域都当成同样可信的几何。

## 为什么需要：一个具体例子

VGGT 对不同区域的可靠性差异很大：

- 清晰、纹理丰富、多视角一致的物体边缘：可信；
- 反光区域：颜色一致但深度可能错；
- 遮挡边界：多视角预测打架；
- 空白桌面：几何简单但缺少结构；
- 夹爪快速运动区域：时序不一致。

当前训练若对所有像素施加同样的 depth L1，模糊背景和高可信边界会得到同样的梯度。结果是模型被不可靠监督拉偏，Gaussian 中心落在错误深度上。

这个方向的核心：**模型不仅学 Gaussian 参数，还学“这些参数有多可信”。**

## 方法怎么做

每个 Gaussian 预测 uncertainty：

```text
u_i ∈ [0, 1]      # 0 = 高可信，1 = 高不确定
```

输入信号：

```text
VGGT confidence
reprojection error across views
RGB residual (rendered vs observed)
depth gradient disagreement
opacity / transmittance
temporal inconsistency
```

用 uncertainty 控制四件事：

```text
w_depth       = exp(-u_i)          # 控制 depth loss
w_contact     = exp(-u_i)          # 控制 normal/contact loss
w_crossview   = exp(-u_i)          # 控制跨视角一致性
p_keep        = sigmoid((1-u_i)/τ) # 控制 prefix token 保留概率
```

可渲染 uncertainty map：

```text
U = Σ_i T_i α_i u_i
```

训练时用高斯 NLL 形式，让高误差区域的 u 自动升高：

```text
L_u = ||N_render - N_pseudo||² / (2U²) + log U
```

## 与已有工作的关系

| 工作 | 做了什么 | 差异 |
|---|---|---|
| UNG-GS（arXiv:2503.11172） | 每个 Gaussian 一个 uncertainty，渲染 SUF，用 NLL 约束 normal | 面向稀疏视图表面重建；我们服务 VLA prefix 与 action |
| VarSplat（CVPR 2026） | per-splat variance + per-pixel variance，用于 RGB-D SLAM | 面向 SLAM 位姿估计；我们不跟踪相机 |
| CDGS | confidence-aware depth regularization for 3DGS | 只调整 depth loss；我们同时调 token 保留与 contact/cross-view |
| DUDG-SLAM（Sensors 2026） | 深度残差/梯度生成权重，动态 replay | 面向 SLAM；我们使用 VGGT confidence + 动作相关不确定性 |
| Confidence matters（arXiv:2608.06117） | 用 VGGT confidence 加权 depth/normal 先验 | 最接近；但只做几何重建，不控制 VLA prefix token 保留 |

## 参考文献

- UNG-GS: Uncertainty-Aware Normal-Guided Gaussian Splatting, arXiv:2503.11172.
- VarSplat: Uncertainty-aware 3D Gaussian Splatting for Robust RGB-D SLAM, CVPR 2026.
- CDGS: Confidence-Aware Depth Regularization for 3D Gaussian Splatting.
- DUDG-SLAM: Dynamic Replay and Depth-Uncertainty-Guided Gaussian SLAM, Sensors 2026.
- Confidence matters: Leveraging Multi-view Geometric Priors for GS-based Reconstruction, arXiv:2608.06117. https://arxiv.org/abs/2608.06117

## 实验建议

- 消融：uniform weight、只用 VGGT confidence、只用 reprojection error、完整 uncertainty。
- 指标：depth AbsRel/RMSE、normal MAE、渲染 PSNR、任务成功率。
- 可视化：uncertainty map 是否集中在遮挡边界、反光、夹爪运动区。
- 外部鲁棒性：LIBERO-Plus 风格扰动、RoboTwin 随机光照/背景扰动。

## 风险

- uncertainty 可能被网络学成“哪里难就哪里高”，逃避监督；NLL + 保留下限是必要的；
- confidence 若未校准，高 confidence 区域也可能错；
- token dropout 过度会丢失小物体细节。

## 空白性结论（2026-12-02 核验）

3DGS 重建中的置信度加权已有直接先例。本项目可先验证前后向 flow 残差能否预测操作区域的真实几何误差，再检验连续加权对闭环成功率的贡献。多模块组合的新颖性和性能都需要实验。
