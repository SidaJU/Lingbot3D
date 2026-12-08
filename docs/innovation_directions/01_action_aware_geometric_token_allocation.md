# 方向一：操作驱动的几何 token 分配

## 一句话

在 **1024 个 3D prefix token 数量不变**的前提下，不再对 VGGT patch 做均匀池化，而是在每个固定输出格子内部，用「局部几何结构 + 当前状态与语言指令」给原始 patch 打权重，让动作真正关心的区域在池化后保留下来。

**实现分支**：`3Dbase2-Action_Aware_Geometric_Token_Allocation`（从静态基线 `feat/3d-gaussian-lora@744dfbb` 分出）。本文按该分支的真实代码重写，不是早期设想。

---

## 图解：37×37 → 32×32 的池化过程与创新点位置

![MTA pooling 37x37 到 32x32 过程示意](01_mta_pooling_diagram.png)

这张图分五层，按从上到下的顺序读：

1. **37×37 从哪来**：518×518 顶视图经 VGGT（patch=14）切成 37×37 = 1369 个 patch，每个 2048 维，即 `[B,1369,2048]`。注意 37 不是 32 的整数倍（37/32 ≈ 1.156），这是后面"每个格子覆盖 1~2 个 patch"的根源。

2. **37→32 怎么映射**：`adaptive_avg_pool2d(features, (32,32))` 把 37×37 非整数倍地映射到 32×32。每个输出格子覆盖它对应区域内的若干输入 patch，做加权平均：

   \[
   \text{token}[g] = \frac{\sum_{p\in g} w_p f_p}{\sum_{p\in g} w_p}
   \]

   **关键认识**：37→32 这一步本身在你两个分支里都存在，区别只在 \(w_p\) 怎么定。

3. **两条分支在这一步做什么**（图的第三层）：
   - **world-model 的 MTA pooling**（左）：`mta_layer_pool = nn.AdaptiveAvgPool2d((32,32))`（`vggt_adapter.py:143`），对 VGGT 中间层 taps（12 对层）做**均匀**池化，每个 tap 变成 `[B,T,1024,512]`，再送进 12-block MTA 做时序融合，取最后帧得 `Z_GD`。它无参数、不学习、不受动作信号调节。
   - **base2 的 GeometricTokenPool**（右，创新点一）：对 VGGT 最后一层 `[B,37,37,2048]` 做 \(w=\exp(S_{geo}+S_{act})\) 的**加权**池化，权重由固定几何先验 + 当前状态/指令共同决定，输出 `[B,32,32,2048]` → `Linear(2048→2560)` → 1024 个 prefix token。

4. **权重怎么加到格子上**（图的第四层，全年最该看懂的一格）：一个 32×32 输出格子若覆盖"盖沿 patch f1 + 桌面 patch f2"两个输入 patch：
   - 均匀池化：`w1=w2=0.5` → `token = 0.5·f1 + 0.5·f2`，盖沿被桌面稀释、深度边界被抹平；
   - 加权池化：`w1=0.85（盖沿）, w2=0.15（桌面）` → `token ≈ 0.85·f1 + 0.15·f2`，盖沿特征主导该 token。

   **所以创新点不是改 token 数、不是改 decoder，而是改池化时每个原始 patch 的贡献比例。**

5. **后续影响链**（最下）：patch 权重 → 1024 token 的内容 → VLM prefix → 两个下游读者（Gaussian decoder 重建高斯、Action expert 生成动作）。权重只改变"格子里装了哪块原始信息"，不改 token 数量/位置编码/prefix 段顺序，所以 decoder 的空间解释不被破坏。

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

## 具体运作机理：分数、专用 Linear 与加权池化

核心代码是 `gaussian_prefix.py:16-63` 的 `GeometricTokenPool`。下面按"每个 tensor 的形状变化"逐步拆开，不跳过任何一步。

### 0. 先明确这套打分层是全新的、专用的三个 Linear

**是的，是完全新建的一条打分网络，不复用 VGGT、VLM 或 decoder 的任何权重。** 它只在 `gaussian_prefix.py:19-26` 的 `__init__` 里定义三个 `nn.Linear`，且全部 `bias=False`：

| 参数 | 定义 | 输入维度 | 输出维度 | 作用 |
|---|---|---:|---:|---|
| `patch_key` | `nn.Linear(feature_dim, score_dim, bias=False)` | 2048 | 32 | 把每个 VGGT patch 变成一个 32 维 key |
| `state_query` | `nn.Linear(state_dim, score_dim, bias=False)` | 55 | 32 | 把机器人状态变成一个 32 维 query 分量 |
| `language_query` | `nn.Linear(language_dim, score_dim, bias=False)` | 2560 | 32 | 把指令嵌入变成一个 32 维 query 分量 |

维度来源都能在配置和构造调用里对上：

```yaml
gaussian_vggt_feature_dim: 2048   # → patch_key 输入
max_state_dim: 55                 # → state_query 输入
# llm_dim = 2560                  # → language_query 输入
gaussian_vggt_output_grid: 32     # → 输出网格边长
```

`score_dim = 32` 是硬编码在 `gaussian_prefix.py:22` 的低秩打分维度；`score_scale = 32 ** -0.5 ≈ 0.177`（`:26`）用来缩放点积，避免数值过大。

**训练开关**（`gaussian_prefix.py:92-96`）：

- `allocation="action"`：这三个 Linear 可训练，是唯一被梯度更新的打分网络；
- `allocation="uniform"` / `"geometry"`：同样创建这三个 Linear（保证初始化顺序一致），但 `requires_grad_(False)` 冻结；
- `allocation="disabled"`：连 `token_pool` 都不创建，走旧路径。

参数量很小：\(2048\times32 + 55\times32 + 2560\times32 \approx 1.5\times10^5\)，约 15 万参数，相对 4B 主干可忽略。它不是一个"大网络"，只是一个低秩匹配器。

### 1. 动作相关度分数 `S_act`：单纯的 Linear + 点积，没有注意力

所谓"和描述相关度"的分数，**就是上面三个 Linear 做完后的点积**，没有 softmax、没有 attention、没有 value 聚合。逐步看形状（batch 记为 \(B\)）：

```text
patches                       [B, 1369, 2048]    1369 = 37×37，VGGT 一层顶视 patch
  ├─ layer_norm(patches)      [B, 1369, 2048]    沿最后一维 2048 归一化
  └─ patch_key(...)           [B, 1369, 32]      2048 → 32，再 tanh → keys

state                         [B, 55]
  └─ state_query(...)         [B, 32]            55 → 32

language                      [B, 2560]          有效指令 token 的平均嵌入
  └─ language_query(...)      [B, 32]            2560 → 32

query = tanh(state_q + lang_q) [B, 32]           两个 32 维分量相加后 tanh

keys × query.unsqueeze(1)     [B, 1369, 32]      query 广播到每个 patch
  └─ .sum(-1)                 [B, 1369]          32 维点积压成一个标量/patch
  └─ × score_scale(0.177)     [B, 1369]          → S_act
  └─ .reshape(B,1,37,37)      [B, 1, 37, 37]     摊回空间网格
```

所以每个 patch 的相关度就是：

\[
S_{act}[i] = \frac{\langle \tanh(W_{key}\,\mathrm{LN}(p_i)),\ \tanh(W_{s}s + W_{l}\ell)\rangle}{\sqrt{32}}
\]

含义：**这个 patch 的 32 维特征，和"当前状态+指令"合成出的 32 维意图向量，方向有多一致**。一致的（比如正在接近的盖沿）点积大，不一致的（空桌面）点积小。注意 `patch_key` 输入先过了 `layer_norm`——因为 VGGT 各 patch 特征的尺度可能差很多，不归一化会让点积被少数大幅度 patch 主导。

### 2. 几何分数 `S_geo`：固定先验，不可训练

```python
with torch.no_grad():
    geometry = dense.detach().float()                       # [B,2048,37,37]
    neighbor_mean = avg_pool2d(geometry, 3, stride=1, padding=1)
    contrast = (geometry - neighbor_mean)².mean(dim=1, keepdim=True)   # [B,1,37,37]
    strength = contrast / contrast.mean((2,3), keepdim=True).clamp_min(1e-6)
    logits = strength.clamp_max(4.0) / 2.0                  # [B,1,37,37]
```

含义：**一个 patch 和它 3×3 邻域均值的差异平方，再对 2048 个通道求平均**。差异越大越可能是边缘/结构 → 高分；空桌面内部平滑 → 低分。除以全图均值做归一化，`clamp_max(4)` 防止个别极端值吃掉所有权重。`no_grad + detach` 让它保持固定先验，不被训练成"权重拉平"。

### 3. 两个分数怎么加到格子上：逐 patch 相加后 exp

在 `gaussian_prefix.py:57-59`：

```text
logits = S_geo [B,1,37,37] + S_act [B,1,37,37]   → [B,1,37,37]
weights = exp(logits)                            → [B,1,37,37]
```

两个分数**都是逐 patch 一个标量**（通道维是 1），所以是直接按位置相加，再逐元素 `exp`。`exp` 的作用是把可正可负的 logits 变成始终为正的权重，且高分包络更突出（比如 logits 差 2 → 权重差 \(e^2\approx7.4\) 倍）。

### 4. 权重如何作用到每个格子：加权平均的完整路径

这是最关键的一段，在 `gaussian_prefix.py:60-63`：

```python
size = (32, 32)                                             # 目标网格
pooled = adaptive_avg_pool2d(dense.float() * weights, size)
pooled = pooled / adaptive_avg_pool2d(weights, size)
return pooled.flatten(2).transpose(1, 2)                    # → [B,1024,2048]
```

症状看形状：

```text
dense          [B, 2048, 37, 37]   每个 patch 的 2048 维特征
weights        [B,    1, 37, 37]   每个 patch 一个权重
dense×weights  [B, 2048, 37, 37]   权重广播到 2048 个通道，逐 patch 相乘
  └─ adaptive_avg_pool2d(·,(32,32))  [B, 2048, 32, 32]   分子
weights        [B, 1, 37, 37]
  └─ adaptive_avg_pool2d(·,(32,32))  [B,   1, 32, 32]   分母
pooled = 分子 / 分母               [B, 2048, 32, 32]   每个格子是加权平均
flatten+transpose                   [B, 1024, 2048]
to_llm = Linear(2048→2560)          [B, 1024, 2560]    送进 prefix 的 gs_3d 段
```

注意 `adaptive_avg_pool2d(weights, size)` 是**同一个池化核作用在被加权特征上**，所以分母正好是"每个输出格子覆盖的那些 patch 的权重和"。两者相除就是标准的加权平均：

\[
\text{token}[g] = \frac{\sum_{p\in g} w_p \cdot f_p}{\sum_{p\in g} w_p}
\]

其中 \(g\) 是一个 32×32 输出格子，\(p\in g\) 是它覆盖的原始 37×37 patch。高权重 patch 在平均里占主导，低权重 patch 被稀释。**37×37 → 32×32 不是整数倍，每个格子大约覆盖 1~2 个 patch；加权决定了这 1~2 个 patch 里谁说话算数。**

### 5. 后续怎么发挥影响：从格子到动作

这一步改完后的 `[B,1024,2560]` 就是 `gs_3d` 段，接下来完全走原链路：

```text
[B,1024,2560] 加权池化后的 3D token
   ↓ 拼进 VLM prefix（gs_3d 段）
VLM 自注意力
   ↓ 输出 hidden states
   ├─ Gaussian decoder  → 256×256 高斯（当前帧重建/深度）
   └─ Action expert     → 50 步 action chunk
```

所以权重的影响链是：

```text
patch 权重 w_p
   ↓ 改变"哪些 VGGT patch 的特征进入某个输出 token"
1024 个 token 的内容
   ↓ VLM 上下文化
prefix 里 3D 信息的分布
   ↓ action expert 读取
末端该往哪动、是否勾住盖沿
```

**一个必须讲清的边界**：权重只改变**池化后的特征内容**，不改变 token 数量、行列位置、位置编码、prefix 段顺序。所以下游 decoder 仍按 32×32 网格解释这些 token，空间语义没被破坏——变的是每个格子里"装的是哪块原始信息"。

**训练和部署用的是同一种观测**（当前关节 + 语言指令），不存在部署时拿不到的输入；部署时 `allocation` 从 CLI 配置还原，走同一套池化。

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

- `gaussian_prefix.py:16-63`：`GeometricTokenPool`。`:19-26` 三个专用 Linear（`patch_key 2048→32`、`state_query 55→32`、`language_query 2560→32`，均 `bias=False`）+ `score_scale=32^-0.5`；`:43-48` 固定几何分数；`:50-57` 动作相关度（layer_norm → patch_key → tanh，state/language query 相加 → tanh，点积 → sum → scale → reshape）；`:59-63` exp 权重 + 分子/分母两次 `adaptive_avg_pool2d` 做加权平均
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
