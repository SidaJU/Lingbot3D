# 方向二：接触几何场

## 针对当前项目的落地方式（2026-12-03，`2d12803`）

**标签从哪里来。** 当前 RoboTwin 映射提供左右臂关节、夹爪开合和三个相机视图。训练 batch 中的这些字段无法区分“碰到锅把”“碰到桌面”“闭爪但抓空”。选 `lift_pot` 重放少量成功及失败轨迹，导出仿真时刻、接触的两个物体 ID 和接触位置。对齐图像时间戳，按回合划分数据，报告闭爪或距离阈值代理对目标接触的精确率与召回率。若只能导出每臂是否接触，第一版就监督每臂事件；有接触位置和标定后再训练空间接触图。[RoboTwin 字段映射](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/configs/robot_configs/robotwin.yaml#L1) · [可接辅助头的共享表示](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py#L1797)

**最小实验与判断。** 在共享前缀上训练单个接触概率头，同训练预算比较原策略、夹爪开合代理监督、仿真目标接触监督。先看单侧漏抓、抬起后滑脱及完整成功率，再决定是否增加 SDF、法线或曲率。用力或触觉学习接触场已有先例，本文可以检验仿真接触信息能否教会仅用视觉与状态的策略减少双臂抓取失败。有可靠标签时才值得作为主实验。[NDCF](https://www.mmintlab.com/ndcf/) · [Semantic-Contact Fields](https://arxiv.org/abs/2602.13833)

## 一句话

不要只给整张图加 normal loss，而是让 Gaussian prefix 额外解码出一个**只在接触相关区域起作用**的连续场：法线、到末端的 signed distance、接触概率和局部曲率。

## 为什么需要：一个具体例子

以“把方块插入插槽”为例，成功取决于：

```text
夹爪尖端离插槽边缘多远
插槽表面的法线是否朝上
接触区是否平坦
插入方向的间隙是否足够
```

普通 RGB/depth 重建能把整体形状重建得很好，但对“插入面是否可接触、接触面积是否稳定”监督很弱。整图 normal loss 又会被背景、地面和无关物体主导：一张图里背景像素远多于插槽边缘，网络可能把 normal loss 优化得很好，却在接触面上依然模糊。

接触几何场把监督重心从“全部像素”改成“夹爪附近 + 物体接触候选区 + 动作轨迹附近”。

## 方法怎么做

每个 Gaussian 或每个 decode 网格点额外预测：

```text
n:    表面法线                 [B, N, 3]
sdf:  到末端/夹爪的 signed dist [B, N, 1]
p:    接触概率                 [B, N, 1]
c:    局部曲率或平面类别        [B, N, C]
```

监督来源：

- 法线：来自 metric depth 的局部梯度，或 simulator normal；
- SDF：simulator 中末端/夹爪采样点到 Gaussian 表面的距离；
- 接触概率：simulator contact event 或夹爪-物体距离阈值；
- 曲率/平面类别：从深度局部 PCA 或仿真几何得到。

权重 mask：

```text
M_contact = 1[dist_to_gripper < r] 
          ∪ 1[future_traj_nearby]
          ∪ 1[object_contact_candidate]
```

总损失：

```text
L_contact = M_contact * (
    λ_n  * L_normal
  + λ_d  * L_sdf
  + λ_p  * BCE(p, contact_gt)
  + λ_c  * CE(curvature_class)
)
```

推理时辅助头可移除，只保留它对 prefix 的塑造效果。

## 与已有工作的关系

| 工作 | 做了什么 | 差异 |
|---|---|---|
| NDCF（RSS 2022） | 用视觉+力矩联合预测 SDF 与接触概率，面向可变形工具 | 依赖触觉/力矩；我们只从视觉 Gaussian prefix 预测，服务 VLA |
| Neural Contact Fields (NCF) | 用视觉触觉跟踪外部接触 | 跟踪已发生接触；我们预测动作前的接触候选几何 |
| ViTaSCOPE（arXiv:2506.12239） | SDF + 神经剪切场，手内物体姿态与外部接触估计 | 面向灵巧手状态估计；我们服务 3D prefix 和 action expert |
| SCFields（arXiv:2602.13833） | 语义接触场，工具上每点输出接触概率和力 | 依赖触觉工具数据；我们用 simulator 几何监督 |
| Lightning Grasp | 程序化接触场用于快速抓取合成 | 抓取姿态生成；我们不做抓取求解，只增强表征 |
| GaussianDream | future Gaussian + 3D scene flow 训练监督 | 没有显式 contact probability / SDF / curvature 联合场 |

## 参考文献

- Integrated Object Deformation and Contact Patch Estimation from Visuo-Tactile Feedback (NDCF), RSS 2022. https://www.mmintlab.com/ndcf/
- Neural Contact Fields: Tracking Extrinsic Contact with Tactile Sensing. https://github.com/carolinahiguera/NCF
- ViTaSCOPE: Visuo-tactile Implicit Representation for In-hand Pose and Extrinsic Contact Estimation. arXiv:2506.12239.
- Semantic Contact Fields for tactile tool manipulation. arXiv:2602.13833.
- Lightning Grasp: High Performance Procedural Grasp Synthesis with Contact Fields, 2025.

## 实验建议

- 在 insertion、placement、stacking、drawer open/close 四类任务上测。
- 指标：总成功率、接触子阶段成功率、抓取点偏移、插入穿透/失败率。
- 消融：只 normal、只 SDF、只 contact prob、完整 contact field；全局 normal loss vs masked normal loss。
- 可视化：把 Gaussian decoder 的 contact map 投影到 RGB 上，观察是否集中在夹爪与物体边缘。

## 风险

- 仿真 contact label 与现实摩擦/形变不完全一致；
- 若 mask 只围绕当前夹爪，可能忽略未来放置目标；
- 辅助头在训练后移除，必须确认收益来自 prefix，而不是推理时偷偷使用接触头。

## 空白性结论（2026-12-02 核验）

**不是空白。** 接触场、SDF+接触概率已有较多工作，但“作为 Gaussian prefix 的辅助监督，且专门面向 VLA 操作决策、推理时移除”的组合尚未发现完全相同工作。创新点应写 **contact-aware Gaussian prefix supervision**，而不是泛泛的 contact field。
