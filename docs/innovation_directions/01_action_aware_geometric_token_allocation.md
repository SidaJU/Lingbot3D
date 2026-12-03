# 方向一：操作驱动的几何 token 分配

## 基于 feat/3d-gaussian-lora 的实现与训练

实验分支 `3Dbase2-Action_Aware_Geometric_Token_Allocation` 从静态基线 `744dfbb` 创建。它在 VGGT 最后一层的顶视 patch 网格上做局部加权池化。每个输出槽继续覆盖原均匀池化的空间范围，按行列输出 32×32 个 token。几何分数来自相邻 VGGT 特征的局部差异。动作条件分数由当前归一化关节与夹爪状态、有效指令 token 的平均嵌入和每个视觉 patch 共同计算。现有重建损失和阶段二动作模仿损失都能训练这条分支。训练与部署使用同一种观测，保留原单帧输入和损失配置。[局部加权池化与条件打分](../../lingbotvla/models/vla/geometry/gaussian_prefix.py)

在已配置好权重和 RoboTwin 数据的训练机器上，从新分支目录运行。以下命令使用同一份六卡训练配置，按顺序启动三个独立实验。只跑主对照时使用列表 `uniform action`。训练日志由原启动脚本写入 `log.txt`，每组结束后将它保存在该组输出目录。

```bash
export PYTHONHASHSEED=42
for mode in uniform geometry action; do
  out="./runs/robotwin_token_allocation_${mode}_seed42"
  mkdir -p "$out"
  bash train.sh tasks/vla/train_lingbotvla.py \
    configs/vla/robotwin/robotwin_4d_topview.yaml \
    --data.data_name multi \
    --train.seed 42 \
    --train.enable_resume false \
    --train.gaussian_token_allocation "$mode" \
    --train.output_dir "$out"
  cp log.txt "$out/launcher.log"
done
```

| 模式 | 池化 |
|---|---|
| `uniform` | 使用原始均匀池化。与其余实验模式构建相同的模块，打分模块冻结且旁路。 |
| `geometry` | 只按固定的局部几何特征差异池化。 |
| `action` | 使用相同几何分数，再由状态和指令调节局部 patch 权重。 |

原 YAML 的默认 `disabled` 路径兼容已有基线权重。本轮比较使用上表的等结构实验模式，从同一预训练权重重新训练，保持数据、初始化种子、训练阶段、推理精度和动作执行长度一致。续训时使用同一输出目录和模式。评测时使用各自导出的 `hf_ckpt` 及同一 run 的 `lingbotvla_cli.yaml`，部署入口从中还原模式。对同一组 RoboTwin clean/randomized 场景种子比较逐任务成功率和推理延迟。第三组比第二组的增益用于判断动作条件是否提供额外价值。仓库基础环境和路径参见[训练入口](../../README.md)与[数据和权重布局](../../data/README.md)。

## feat/world-model 分支的早期调研（`2d12803`）

**当前代码能改哪里。** 训练时 VGGT 同时编码顶视历史帧和当前帧。第 11、17、23 层的特征分别池化到 32×32，MTA 融合后取最后一个时间位置生成 `Z_GD`。想改变动作专家收到的空间信息，应在这些多层特征的池化处做局部采样。每个输出槽仍对应固定行列和位置编码。直接把无序 top-k 特征 reshape 成网格，会把原本不相邻的点放进同一个卷积邻域。[MTA 输入池化](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/geometry/vggt_adapter.py#L364) · [前缀生成](https://github.com/SidaJU/Lingbot3D/blob/2d128034d9642e6c93739fbfc480467ba06f0f47/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py#L828)

**怎样检验能否提升成功率。** 先在 `open_laptop` 的接近盖沿阶段检验。保持每帧 1024 个槽位、相同历史输入与采样点数，对比均匀池化、只看几何边缘、加入动作线索的局部采样。动作线索可用当前关节经正运动学投影的末端位置。若用未来演示轨迹，只作理想上限。记录勾住盖沿的比例、整回合成功率及端到端延迟。若仅用边缘就能取得同等成功率，动作引导的独立收益仍待证明。

**选题判断。** GST-VLA 已在固定预算下用学习到的查询聚合几何显著区域，VistaVLA 已把 Gaussian 场景表征压缩后用于操作。值得验证的是，在既有密集时序前缀上，操作阶段能否指导局部采样并减少抓空。优先级为备选。[GST-VLA](https://arxiv.org/abs/2603.09079) · [VistaVLA](https://arxiv.org/abs/2607.12356)

## 一句话

在保持当前 `gs_3d` prefix token 数不变的前提下 —— 你这两个 LingBot 分支（`feat/3d-gaussian-lora`、`feat/world-model`）在 `robotwin_4d_topview.yaml` 里都是 **1024 个 token = 32×32**；legacy `robotwin.yaml` 仍是 256 —— 不再把 VGGT patch 均匀池化成固定网格，而是用动作、几何和历史一致性共同决定哪些空间区域获得更多 token。

## 为什么需要：一个具体例子

以 RoboTwin 的插入任务为例，VGGT aggregator 在 top 视角产生 `37×37 = 1369` 个 patch token。当前 world-model 配置里：

```text
gaussian_vggt_output_grid = 32
gaussian_num_tokens       = 1024
```

所以普通 VGGT 空间特征会被池化成 `32×32 = 1024`；MTA taps 也从 `37×37` 池化到 `32×32 = 1024`；最终送进 LLM 的 `gs_3d` / `Z_GD` prefix 是 `[B, 1024, 2560]`，而不是 256。

还要注意：两个分支里的 `robotwin.yaml` 仍写着 `gaussian_num_tokens: 256`，但当前 4D topview / world-model 主配置是 `robotwin_4d_topview.yaml`，它就是 `1024`。所以论文计划里应按 1024 来写，不能把 legacy `robotwin.yaml` 的 256 当成当前 prefix 预算。

假设画面里有：

- 大面积空桌面；
- 机器人夹爪；
- 待插的蓝色块；
- 插孔边缘和遮挡边界。

均匀 pooling 会把 token 平均分给桌面上每一块区域。可是真正决定动作成败的是：

```text
夹爪尖端附近
插孔边缘
蓝色块与孔的相对位姿
遮挡边界
```

这些区域在 `37×37` 原始网格或 `32×32` 最终网格里可能只占一小部分。若它们被压缩成很少几个 token，深度边界和接触几何就会被抹平；相反，平坦背景拿了很多 token，却对动作几乎没有贡献。

这个方向的核心就是：**token 预算不是平均分配，而是按“对动作是否有用”分配。**

## 方法怎么做

输入：

```text
VGGT feature:        [B, 37, 37, C]
VGGT depth:          [B, 37, 37]
VGGT confidence:     [B, 37, 37]
末端位姿:             [B, 3] 或 [B, 7]
历史帧不一致性:       [B, 37, 37]
最终 Z_GD 网格:       [B, 32, 32, C] 或 [B, 1024, C]
```

先算 saliency：

```text
S = w1 * S_action      # 末端投影距离、未来轨迹附近
  + w2 * S_geometry    # depth gradient、edge、curvature
  + w3 * S_uncertainty # VGGT confidence 低但动作相关
  + w4 * S_history     # 跨帧变化大、遮挡边界
```

saliency 可以在 `37×37` 原始 patch 上计算，再重采样到最终的 `32×32` token 网格；也可以直接在 `Z_GD` query 的 1024 个 slot 上定义。

再用 saliency 调制可微分空间重采样：

- 方案 A：soft top-k，保留固定 1024 个位置的软权重；
- 方案 B：importance-weighted pooling，大 saliency 区域用更细网格；
- 方案 C：learned query，用 1024 个可学习 query 对 `37×37` 特征做 cross-attention；
- 方案 D：分层 pooling，关键区 1×1，背景 2×2 或 4×4，最后仍压成 1024 token。

论文中可比较：

1. uniform 32×32 pooling（可附 legacy 16×16 静态路径作为参考）；
2. depth-aware pooling；
3. action-aware pooling；
4. 完整方法 = action + geometry + uncertainty + history。

## 代码核对（2026-12-02，两个 LingBot 分支）

- `feat/3d-gaussian-lora`：`configs/vla/robotwin/robotwin_4d_topview.yaml:152-154` 配置 `gaussian_num_tokens: 1024`、`gaussian_vggt_output_grid: 32`；`gaussian_decoder.py:333-336` 明确 1024 token 走原生 32×32，不再插值。
- `feat/3d-gaussian-lora`：`vggt_adapter.py:349-350` 把 VGGT patch 按 `output_grid=32` 池化为 1024；`modeling_lingbot_vla_v2.py:815/820` 按 `gaussian_num_tokens` 构造 `gs_3d` mask / placeholder，`:938` 用同样数量切出 post-VLM 3D prefix。
- `feat/world-model`：`configs/vla/robotwin/robotwin_4d_topview.yaml:154` 配置 `gaussian_num_tokens: 1024`，`:187` 配置 `gaussian_vggt_output_grid: 32`。
- `feat/world-model`：`vggt_adapter.py:362` 把 MTA taps 池化为 1024，`:374-375` 按 `output_grid` 池化 VGGT 特征；`modeling_lingbot_vla_v2.py:587-590` 构造 1024 个 future query / spatial pos，`:769-783` 生成单一 `Z_GD`，`:886-891` 把 `gs_3d` 段按 1024 token 拼进 prefix。
- 两个分支的 `configs/vla/robotwin/robotwin.yaml:153` 仍保留 `gaussian_num_tokens: 256`，这是 legacy 非 topview 配置，不是当前 4D topview / world-model 主线。

## 与已有工作的关系

| 工作 | 做了什么 | 与我们的差异 |
|---|---|---|
| ACE-VLA（CoRL 2026） | 用动作影响评估 2D 视觉 token 重要性并剪枝 | 针对 VLA 输入 token，目标是加速；我们改的是 3D Gaussian prefix 的空间采样，目标是重建+动作 |
| APS-VLA（arXiv 2611.13030） | 用动作监督和未来视觉约束学习 2D token 选择 | 仍是 2D patch 选择；我们不减少 token 数，而是固定容量重分配 |
| ActPrune（arXiv 2611.08827） | 用上一 action chunk 投影末端轨迹，提前剪掉无关 patch | 用动作做几何先验，但在图像编码前剪枝；我们是重采样 VGGT 特征网格 |
| VLA-ACL（arXiv 2610.08133） | 用动作一致性学习 token 剪枝，冻结 VLA 主干 | 目标是推理加速；我们同时改三维重建质量与 prefix 语义 |
| ADP（ICLR 2026） | 动作幅度门控决定何时剪枝、文本注意力决定剪哪些 | 2D 推理加速；我们关注固定 3D _PREFIX_ 容量利用 |
| 3DGS 的 adaptive densification | 依据梯度/误差加密高斯 | 优化场景表示密度；我们不改高斯总数，而改输入 token 分布 |

## 参考文献

- ACE-VLA: Action Centric Evaluation for Token Pruning in Vision-Language-Action Models. CoRL 2026. https://clab.ia.ac.cn/index/news/44.html
- APS-VLA: Action-Guided and Future-Aware Token Pruning for Efficient Vision-Language-Action Models. arXiv:2611.13030. https://arxiv.org/abs/2611.13030
- ActPrune: Action-Grounded Visual Token Pruning for Efficient Vision-Language-Action Models. arXiv:2611.08827. https://arxiv.org/abs/2611.08827
- VLA-ACL: Action-Consistent Visual Token Pruning for Efficient Vision-Language-Action Models. arXiv:2610.08133. https://arxiv.org/abs/2610.08133
- ADP: Action-aware Dynamic Pruning, ICLR 2026. arXiv:2509.22093.

## 实验建议

- 主指标：任务成功率、Insertion/Placement 子任务成功率。
- 重建指标：PSNR/SSIM/LPIPS、depth AbsRel/RMSE、边界梯度误差。
- 专属指标：token 落在接触区域的占比、1024 token 的有效覆盖率、显存与延迟。
- 消融：saliency 四个分量逐个去掉；比较固定 1024 与可变 token 数。

## 风险

- saliency 若依赖真值末端位姿，部署时要用预测位姿或状态估计；
- 过度集中于当前接触区可能损失目标物体整体结构，导致放置阶段失败；
- 可微分 top-k 有梯度估计误差，soft-to-hard 需要温度退火。

## 空白性结论（2026-12-02 核验）

**不是完全空白。** 动作感知 2D token 剪枝已有大量工作。但“在固定 1024-token 3D Gaussian / `Z_GD` prefix 内做动作驱动的几何重分配，并同时服务重建与 VLA”尚未发现完全相同公开工作。论文卖点应写成 **action-aware 3D prefix allocation**，避免只声称 token pruning。
