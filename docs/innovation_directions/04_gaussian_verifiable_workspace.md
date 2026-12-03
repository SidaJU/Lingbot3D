# 方向四：Gaussian 作为可验证的 3D 工作空间

## 针对当前项目的落地方式（2026-12-03，`2d12803`）

**当前入口与成本。** `sample_actions` 用 VGGT 和前缀生成动作。要查询 Gaussian 障碍间隙，需要显式解码场景，将候选双臂轨迹用正运动学变换到同一坐标系，再评估夹爪或连杆和障碍物的距离。当前深度监督采用 DA2 伪深度，在核对尺度前用排序指标，避免把模型坐标直接报告为毫米。[推理入口](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py#L2259) · [解码器的深度与空间坐标](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/geometry/gaussian_decoder.py#L477) · [伪深度与反投影](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/tools/generate_flow_for_robotwin.py#L125)

**先测候选排序。** 在 `place_shoe` 的同一状态采样多条可执行动作，用仿真回放分别标注意外穿碰和任务需要的接触。比较 Gaussian 最小间隙、简单深度图间隙、仿真真值间隙对同一组候选的排序，同时记录候选中实际存在可成功轨迹的比例。若能稳定挑出更安全且可完成任务的轨迹，再比较同样候选数与同样墙钟预算下的闭环成功率。真值也排不好时，应先检查间隙是否解释该任务的失败。Gaussian 抓取查询和基于 Gaussian 的反应式避障已有直接先例，先离线判定，在线接入优先级较低。[GraspSplats](https://graspsplats.github.io/) · [SplatCtrl](https://arxiv.org/abs/2607.08948)

## 一句话

不要让 action expert 只消费一串不可解释的 Gaussian prefix；给它一个可查询的 3D workspace 接口，查询距离、法线、夹持稳定性、间隙和置信度，再用查询结果约束动作。

## 为什么需要：一个具体例子

以“把杯子放到柜子里”为例，动作专家需要知道：

```text
杯子到柜子内壁的最近距离
柜子底面是否平坦
杯子当前是否适合夹持
目标放置点与障碍物的 3D 间隙
当前被遮挡区域的重建是否可信
```

如果这些信息只隐含在当前 1024 个 Gaussian prefix token（`gs_3d` / `Z_GD`；legacy `robotwin.yaml` 仍是 256）里，模型很难稳定读出；如果让 Gaussian field 提供显式查询，动作专家就能像使用一个可微分几何工具一样读取 workspace。

## 方法怎么做

定义可微查询算子：

```text
Q_dist(p, G)       # 点 p 到 Gaussian surface 的近似距离
Q_normal(p, G)     # 局部法线
Q_plane(p, G)      # 局部平面性/曲率
Q_clearance(p,q,G) # 两点之间路径的最小间隙
Q_conf(p, G)       # 局部重建置信度
```

查询可以基于：

- Gaussian center + covariance 的解析近似；
- 局部 ray marching / point query；
- alpha-composited depth 与 normal map；
- 对 Gaussian 集合的 Set Transformer 摘要。

动作专家输入：

```text
[visual tokens, language tokens, state/action tokens,
 q_embeddings, q_results]
```

训练一致性约束：

```text
L_query_action = ||
    f_action(query_results)
  - predicted_action
||
```

或更直接：

```text
predicted action 的末端轨迹
应当满足查询出的距离/法线/间隙约束
```

## 与已有工作的关系

| 工作 | 做了什么 | 差异 |
|---|---|---|
| SplatCtrl（arXiv:2607.08948） | 3DGS → SDF → control barrier function，做反应式避障 | 面向低层控制器；我们服务学习式 VLA action expert |
| ReMoSPLAT（arXiv:2512.09656） | 操作面上的 2D Gaussian splat + QP 控制 | 2DGS/移动操作；我们查询完整 3D Gaussian workspace |
| GraspSplats（arXiv:2409.02084） | 直接从 Gaussian 图元做语义查询与抓取采样 | 零样本抓取；我们让动作专家学习使用查询结果 |
| NDF / F3RM / LERF-TOGO | NeRF/神经场上的语言或描述符查询 | 隐式场慢；我们用显式 Gaussian 图元 |
| GaussianDream | prefix 隐式编码几何，动作专家直接消费 | 没有显式 query interface，也没有 action-query consistency |

## 参考文献

- SplatCtrl: Perception-Action Coupling via Gaussian Scene Representations and Reactive Robot Control. arXiv:2607.08948.
- ReMoSPLAT: Reactive Mobile Manipulation Control on a Gaussian Splat. arXiv:2512.09656.
- GraspSplats: Efficient Manipulation with 3D Feature Splatting. arXiv:2409.02084. https://graspsplats.github.io/
- Neural Descriptor Fields: SE(3)-Equivalent Descriptor Fields for Robotic Manipulation.
- F3RM / LERF-TOGO: language-aligned neural fields for manipulation.

## 实验建议

- 任务：插入、放置、抽屉开关、避障取物。
- 指标：成功率、最小间隙违规率、接触点误差、查询延迟。
- 消融：无 query、只 distance query、distance+normal、完整 query。
- 可解释性：可视化 action expert 查询了哪些点、查询分数如何随任务阶段变化。

## 风险

- 解析 SDF 近似对非各向同性 Gaussian 不准确；
- 查询过多会增加推理延迟，可在训练时用、部署时蒸馏回 prefix；
- 错误几何会导致 action expert 被错误约束，需 uncertainty gate。

## 空白性结论（2026-12-02 核验）

**不是空白。** 3DGS/SDF 用于机器人控制已有 SplatCtrl、ReMoSPLAT、GraspSplats。但“可查询 Gaussian workspace + 学习式 VLA action expert + action-query consistency training”尚未发现完全相同工作。论文应强调 **verifiable/queryable workspace**，不要只说 Gaussian for robotics。
