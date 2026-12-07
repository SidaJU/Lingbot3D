# 方向一：操作驱动的几何 token 分配

## 一句话

在 **1024 个 3D prefix token 数量不变**的前提下，不再对 VGGT patch 做均匀池化，而是在每个固定输出格子内部，用「局部几何结构 + 当前状态与语言指令」给原始 patch 打权重，让动作真正关心的区域在池化后保留下来。

**实现分支**：`3Dbase2-Action_Aware_Geometric_Token_Allocation`（从静态基线 `feat/3d-gaussian-lora@744dfbb` 分出）。本文按该分支的真实代码重写，不是早期设想。

---

## 先把问题说清楚：为什么均匀池化会丢信息

以 RoboTwin 的 `open_laptop` 为例，顶视画面里有：

```text
大面积空桌面
机器人夹爪
笔记本盖子
盖沿（手要勾住的那条边）
```

VGGT 在顶视上输出 `37×37 = 1369` 个 patch token（`gaussian_vggt_image_size: 518`，patch 14）。当前主线配置：

```yaml
gaussian_vggt_output_grid: 32
gaussian_num_tokens: 1024       # = 32×32
```

要把 1369 个 patch 压成 1024 个 token。**均匀池化**对每个输出格子里的 patch 一视同仁地取平均。问题是：

- 盖沿这种决定成败的局部结构，可能只占几个 patch；
- 空桌面占了大片区域，但对手下一步动作几乎没有贡献。

均匀平均之后，关键区域的深度边界、接触几何被抹平，而背景却保留了完整容量。**这个方向要改的就是这一步：让池化不再是"平均"，而是"按对动作是否有用加权"。**

> 诚实说明尺度：37×37 → 32×32 只是轻度下采样（每格约 1.2 个 patch），不是早期 16×16 时代那种大幅压缩。所以这里的效果是"在格子覆盖多个 patch 时，让重要的那个 patch 占更大比重"，收益来自加权本身，不是来自大幅减少 token。这是 base2 实现的真实边界，论文里不要夸大成"大幅重分配"。

---

## 从头到尾的数据流（按 base2 代码）

```text
① 顶视 RGB
   [B, 1, 3, 518, 518]

② VGGTFeatureEncoder(..., pool=False)        vggt_adapter.py:292/348-360
   不再内部池化，直接返回最后一层的 dense patch
   [B, 1, 37, 37, 2048]

③ Gaussian3DPrefixAdapter.forward            gaussian_prefix.py:80-118
   取 view 0（camera_top/agent），忽略 wrist
   [B, 37, 37, 2048]

④ GeometricTokenPool.forward                 gaussian_prefix.py:20-69
   ├─ 几何分数 S_geo   （detach，固定先验）
   ├─ 动作分数 S_act   （状态 + 语言 → query）
   └─ weights = exp(S_geo + S_act)
      加权平均池化 → [B, 32, 32, 2048]

⑤ flatten → [B, 1024, 2048]

⑥ to_llm = Linear(2048 → 2560)               gaussian_prefix.py:76
   → [B, 1024, 2560]

⑦ 作为 gs_3d 段拼进 VLM prefix
   VLM forward → 取出 1024 个 hidden token

⑧ 两个下游读者同时使用这 1024 个 token：
   ├─ Gaussian decoder → 256×256 = 65536 个高斯（当前帧重建）
   └─ Action expert    → 生成 50 步 action chunk
```

关键点：**第 ④ 步是唯一的改动点，第 ⑤⑥⑦⑧ 全部保持原样**。token 数、prefix 位置、decoder、action expert 都不变。所以这是一个"即插即用"的池化替换。

---

## 创新点到底在哪、发挥什么作用

### 作用在"信息进入 prefix 之前"

这 1024 个 token 是**整个模型唯一的 3D 几何入口**——decoder 用它重建高斯，action expert 用它理解空间。所以：

```text
池化时保留了什么 → prefix 里就有什么 → 动作决策能看到什么
```

创新点不是改 loss、不是改 decoder，而是**在信息进入 prefix 的那一个瓶颈处，决定哪些原始 patch 有资格被保留**。

### 举例：开笔记本的盖沿

假设 37×37 网格里，有一个输出格子覆盖了「盖沿边缘 + 旁边一点桌面」两个 patch：

```text
均匀池化：  0.5 × 盖沿特征 + 0.5 × 桌面特征   → 盖沿被桌面稀释
加权池化：  0.85 × 盖沿特征 + 0.15 × 桌面特征 → 盖沿边界保留下来
```

盖沿的精确位置/深度边界进了 prefix，action expert 才可能学出"勾住盖沿"而不是"抓空"。

### 和"只看几何边缘"的区别

如果只用几何结构（模式 `geometry`），模型知道"这里有个边缘"，但不知道"这个边缘是不是我要抓的"。动作条件（模式 `action`）额外注入了当前关节状态和语言指令：

```text
状态说：夹爪正接近桌面右上方
指令说：open laptop
→ 语言+状态形成的 query 会和"盖沿"这类 patch 的特征更匹配
→ 盖沿权重进一步提高，而不是任意边缘都被放大
```

**这就是创新点：不是"哪里显著就看哪里"，而是"和当前动作意图相关的显著区域才看"。**

---

## 具体运作机理：两个分数怎么算

核心代码 `gaussian_prefix.py:20-69`，打分公式：

```text
logits = S_geo + S_act
weights = exp(logits)
pooled = Σ(dense_patch × weights) / Σ(weights)
```

### 1. 几何分数 `S_geo`（固定先验，不可训练）

```python
with torch.no_grad():
    geometry = dense.detach().float()
    neighbor_mean = avg_pool2d(geometry, 3, stride=1, padding=1)
    contrast = (geometry - neighbor_mean)².mean(dim=1)   # 与 3×3 邻域的差异
    strength = contrast / contrast.mean()                 # 归一化
    logits = strength.clamp_max(4.0) / 2.0                # 截断，防止极端值
```

含义：**一个 patch 和它周围越不一样，越可能是边缘/结构，分数越高**。空桌面内部差异小 → 低分；盖沿、接触边界差异大 → 高分。

`no_grad` + `detach` 很重要：这是固定先验，不让网络把它学成"把所有 patch 权重拉平"，退化回均匀池化。

### 2. 动作分数 `S_act`（可训练）

```python
keys  = tanh(patch_key(layernorm(patches)))              # 每个 patch 一个 key
query = tanh(state_query(state) + language_query(language))  # 状态+语言合成一个 query
S_act = (keys × query).sum(-1) × scale
```

- `state`：当前归一化关节 + 夹爪状态 `[B, max_state_dim]`，来自 `gaussian_state` 参数（`modeling_lingbot_vla_v2.py:1408/1588`）
- `language`：有效指令 token 的平均嵌入（`gaussian_prefix.py:105-107`），先按 `language_mask` 屏蔽 padding
- 两者各过一个线性层再相加 → 一个 query 向量
- 和每个 patch 的 key 做点积 → 这个 patch "和当前动作意图有多匹配"

**训练和部署用的是同一种观测**（当前关节 + 语言指令），所以不存在部署时拿不到的输入。

### 3. 加权池化

```python
weights = logits.exp()
pooled = adaptive_avg_pool2d(dense × weights, (32, 32))
         / adaptive_avg_pool2d(weights, (32, 32))
```

每个 32×32 输出格子里，权重高的 patch 贡献大。输出仍是 `32×32 = 1024`，行列位置和位置编码都不变——所以 decoder 的空间解释没有被破坏。

---

## 三种实验模式（等结构对照）

配置开关 `gaussian_token_allocation`（`configuration_lingbot_vla.py:195-201`）：

| 模式 | 打分 | 训练参数 | 说明 |
|---|---|---|---|
| `disabled` | 无 | 无 | 旧路径，VGGT 内部均匀池化，兼容已有权重 |
| `uniform` | 无 | scorer 冻结且旁路 | 与其余模式构建相同模块，但不用分数，作为等结构基线 |
| `geometry` | 仅 `S_geo` | scorer 冻结 | 只看局部几何结构 |
| `action` | `S_geo + S_act` | scorer 可训练 | 完整方法 |

`uniform/geometry/action` 三者结构完全相同（scorer 都在，初始化顺序一致），差别只在分数来源和是否训练——这是为了公平归因。

配置校验保证：`output_grid² == gaussian_num_tokens`（当前 32²=1024），否则报错。

---

## 怎么发挥效果、怎么验证

训练命令（base2 分支，六卡同配置）：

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

看什么：

| 指标 | 说明 |
|---|---|
| 主指标 | `open_laptop` 勾住盖沿比例、整回合成功率（clean / randomized 配对种子） |
| 重建指标 | 当前帧 PSNR / SSIM、depth AbsRel（验证几何没被破坏） |
| 专属指标 | token 权重落在接触区域的占比 |
| 延迟 | 端到端推理时间（池化开销应可忽略） |

**归因逻辑**：

```text
geometry > uniform  → 几何结构加权有用
action > geometry   → 动作条件提供了额外价值（这才是本方向的核心卖点）
action ≈ geometry   → 动作引导没带来独立收益，降低优先级
```

如果连 `geometry > uniform` 都没有，说明 37→32 这个尺度下加权空间太小，方向整体应降级。

---

## 与已有工作的关系

| 工作 | 做了什么 | 与我们的差异 |
|---|---|---|
| ACE-VLA（CoRL 2026） | 用动作影响评估 2D 视觉 token 重要性并剪枝 | 针对 VLA 输入 token、目标是加速；我们改的是 3D Gaussian prefix 的空间池化，服务重建+动作 |
| APS-VLA（arXiv 2611.13030） | 用动作监督和未来视觉约束学习 2D token 选择 | 2D patch 选择；我们不减 token，固定容量重分配 |
| ActPrune（arXiv 2611.08827） | 用上一 action chunk 投影末端轨迹剪枝 | 在图像编码前剪枝；我们在 VGGT 特征网格上做加权池化 |
| VLA-ACL（arXiv 2610.08133） | 动作一致性学习 token 剪枝 | 推理加速；我们同时改 3D 重建质量与 prefix 语义 |
| ADP（ICLR 2026） | 动作幅度门控 + 文本注意力剪枝 | 2D 推理加速；我们关注固定 1024-token 3D prefix 的容量利用 |
| 3DGS adaptive densification | 按梯度/误差加密高斯 | 改变高斯总数；我们不改高斯数，改输入 token 分布 |

## 参考文献

- ACE-VLA: Action Centric Evaluation for Token Pruning in Vision-Language-Action Models. CoRL 2026. https://clab.ia.ac.cn/index/news/44.html
- APS-VLA: Action-Guided and Future-Aware Token Pruning for Efficient VLA Models. arXiv:2611.13030. https://arxiv.org/abs/2611.13030
- ActPrune: Action-Grounded Visual Token Pruning for Efficient VLA Models. arXiv:2611.08827. https://arxiv.org/abs/2611.08827
- VLA-ACL: Action-Consistent Visual Token Pruning for Efficient VLA Models. arXiv:2610.08133. https://arxiv.org/abs/2610.08133
- ADP: Action-aware Dynamic Pruning, ICLR 2026. arXiv:2509.22093.
- GST-VLA（arXiv:2603.09079）、VistaVLA（arXiv:2607.12356）：固定预算下学习聚合几何显著区域 / 压缩 Gaussian 场景表征。

---

## 代码核对（base2，80320b4）

- `gaussian_prefix.py:15-69`：`GeometricTokenPool`，几何分数（`no_grad` 固定先验）+ 动作分数（`state_query` + `language_query`）+ `exp` 加权 `adaptive_avg_pool2d`
- `gaussian_prefix.py:72-118`：`Gaussian3DPrefixAdapter`，`allocation ∈ {disabled, uniform, geometry, action}`，`to_llm: Linear(2048→2560)`
- `vggt_adapter.py:292/348-360`：新增 `pool` 参数，`pool=False` 时返回 dense `37×37` patch 而非池化结果
- `modeling_lingbot_vla_v2.py:543-550`：构造 adapter 时传入 `allocation`、`state_dim`、`output_grid`
- `modeling_lingbot_vla_v2.py:704-726`：`pool_in_vggt` 决定 VGGT 是否内部池化；把 `gaussian_state`、`lang_emb`、`lang_masks` 传给 adapter
- `modeling_lingbot_vla_v2.py:1408/1588`：训练和推理都传 `gaussian_state=state`
- `configuration_lingbot_vla.py:195-201`：配置校验 `output_grid² == gaussian_num_tokens`
- `tasks/vla/train_lingbotvla.py:237-240`：训练参数 `gaussian_token_allocation`

---

## 风险

- **尺度有限**：37×37 → 32×32 下采样幅度小，加权收益可能不显著（见上文诚实说明）；
- **动作线索依赖当前状态**：部署必须用实时关节状态，不能用未来真值轨迹；
- **query 混合空间信息**：pooling 后每个 token 仍是混合特征，若要解释"第 i 个 token 对应哪里"需额外验证；
- **公平性**：`action` 模式 scorer 可训练而 `geometry` 冻结，参数量不同，论文需说明或补一个"冻结 action scorer"对照。

## 空白性结论（2026-12-02 核验，2026-12-05 按 base2 实现更新）

**不是完全空白。** 动作感知 2D token 剪枝已有大量工作。但"在固定 1024-token 3D Gaussian prefix 内，用局部几何结构 + 状态/语言条件做加权池化，并同时服务重建与 VLA"尚未发现完全相同公开工作。论文卖点应写成 **action-aware 3D prefix allocation**，避免只声称 token pruning。当前 base2 已实现完整可训练的对照链路，但尚无闭环成功率结果。
