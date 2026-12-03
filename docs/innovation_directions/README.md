# LingBot × GaussianDream：以闭环成功率选择 IJCAI 研究方向

2026-12-03 从远端 `personal/feat/world-model` 拉取引用，当前提交为 `2d12803`。本次按 RoboTwin 4D top-view 配置复核，前次核验点为 `aedc2ab`。方向 01 至 08 的独立文档均在开头给出当前代码入口、实验和取舍。**优先研究方向 05，检验哪些未来几何监督能减少闭环操作失败。** 所列方法均缺少本项目的 benchmark 或真机成功率实测。

## 基线究竟给策略看了什么

Qwen 图像输入包含 top 和双腕相机。Gaussian 支路的 VGGT 在训练时读取同一 top 相机的历史与当前帧，MTA 使用第 11、17、23 层的特征生成一个 32×32、共 1024 个槽位的 `Z_GD`。该前缀进入 VLM，可被动作专家读取；训练时还从 VLM 输出的同一段隐状态解码 256×256 个 Gaussian。推理保留 VGGT 和前缀计算，跳过显式 Gaussian 解码。旧配置的 256 个 token 与当前的 256×256 个输出图元是不同数量。[训练配置](../../configs/vla/robotwin/robotwin_4d_topview.yaml) · [VGGTFeatureEncoder.forward](../../lingbotvla/models/vla/geometry/vggt_adapter.py) · [embed_prefix 与 sample_actions](../../lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py)

训练按 −10、−5、0 帧构造顶视序列，逐帧保留 MTA 特征，融合后取最后一个时间位置生成前缀。常规 `sample_actions` 只接收当前 RGB，缺少历史时把当前帧复制到三个位置。训练与部署可见的运动信息不同。闭环对照应记录历史输入的处理方式。未来 RGB、depth 的第 h 个目标偏移为 `(chunk_size−1) × offset[h]`；chunk 为 50 时依次是 +49、+98、+147、+196、+245 帧。已有 RGB/深度运动加权与 horizon 课程应保留为对照。[训练与推理的前缀构造](../../lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py) · [时间戳与深度读取](../../lingbotvla/data/vla_data/base_dataset.py) · [运动加权损失](../../lingbotvla/models/vla/geometry/render_loss.py)

## 四项基线问题的远端复核

| 前次问题 | `2d12803` 的核验结果 | 对实验的影响 |
|---|---|---|
| 光流横纵坐标交换 | **生成器已修。** `xx, yy = meshgrid(..., indexing="xy")`，非方形 3×5 小网格的第 1 行第 3 列实际得到 (3, 1)。 | 新旧生成器都写 `schema_version=1`，已有文件默认跳过。服务器旧 flow 需查生成记录，或以新脚本另存同一回合做对比。[flow 生成器](../../tools/generate_flow_for_robotwin.py) |
| flow 与 decoder 使用不同 DA2 变换 | **倒数变换已移除。** flow 对存储的 DA2 值做清洗和限幅，训练端直接使用 DA2 目标。 | 数值约定统一。伪深度反投影的位移仍需与仿真标定后才能解释为米制运动。[生成器](../../tools/generate_flow_for_robotwin.py) · [配置](../../configs/vla/robotwin/robotwin_4d_topview.yaml) |
| 移动后 Gaussian 的 z 仍按源像素排列 | **仍存在，且计入训练。** `decode_future_from_static` 对移动后的 z 直接 reshape，`rendered_depth_terms` 仍按目标图同一像素取 L1，随后计入总 Gaussian loss。 | 抓手从 A 移到 B 时，两张图在 A 可能对应不同表面。应投影到目标图并处理遮挡，或沿有效对应采样目标深度。独立未来深度头单列。[解码](../../lingbotvla/models/vla/geometry/gaussian_decoder.py) · [损失汇总](../../lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py) |
| episode 尾部零深度进入监督 | **两项直接深度损失已修。** 辅助头和移动点深度均用 `target > 0`。混合有效/补零样本的小张量检查中，两项损失都只计有效样本，补零样本梯度为零；全补零时两项均为零。 | 未来 RGB 组帧和渲染损失仍未传入逐样本、逐 horizon 的有效位，运动权重也会读取未来深度。若 batch 含越界未来图像，这条路径仍可受填充影响。[组帧](../../lingbotvla/data/vla_data/utils.py) · [深度与 RGB 路径](../../lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py) |

本次验证覆盖远端源码、坐标网格、零深度损失与梯度、历史帧堆叠。服务器的 sidecar 生成来源、旧 checkpoint 使用的数据和完整闭环训练效果仍待实测。

## 七项提案的取舍

| 方向 | 第一项值得做的实验 | 决策 |
|---|---|---|
| [01 几何 token 分配](01_action_aware_geometric_token_allocation.md) | 在 MTA 的多层特征上做局部自适应采样，保留 decoder 所需的 32×32 空间顺序。与相同预算的均匀采样和仅几何显著性比较。 | 备选。普通末层 pooling 的输出在 world-model 路径中没有直接生成前缀。固定预算的 Gaussian 空间池化已有近邻。[GST-VLA](https://arxiv.org/abs/2603.09079) · [VistaVLA](https://arxiv.org/abs/2607.12356) |
| [02 接触场](02_contact_geometry_field.md) | 从少量仿真回放导出接触对象和时刻，先测闭爪代理标签准确率，再试单个接触概率头。 | 适合有可靠接触标签的任务。当前动作字段是双臂关节和夹爪开合，不能直接给出接触或表面距离。[字段映射](../../configs/robot_configs/robotwin.yaml) |
| [03 不确定性](03_uncertainty_aware_gaussian_representation.md) | 保存 flow 前后向一致性残差，按残差分桶与仿真误差比较；校准有效后再用作权重。 | 作为 05 的低成本对照。当前 top 路径关闭 VGGT 深度目标，跨视图几何可靠性需要另行建立对应关系。 |
| [04 几何查询](04_gaussian_verifiable_workspace.md) | 同一状态取多条动作轨迹，离线看预测间隙能否排序仿真穿碰；分别统计预期接触和意外碰撞。 | 优先级较低。在线查询还要付出解码和标定成本，排序有用再做闭环。 |
| [05 动作引导的重建](05_action_aware_reconstruction_weighting.md) | 干预进入 VLM 的前缀，验证动作是否使用它，再估计各区域和时刻的几何监督是否帮助动作学习。 | 首选。可在相同部署结构上检验操作成功率。已解码的中心和 depth logits 位于动作计算的旁支。 |
| [06 接触调度去噪](06_contact_scheduled_flow_matching.md) | 用真实接触阶段做理想调度，与随机分配及固定步数比较，匹配平均速度场调用次数。 | 适合效率目标。以固定成功率下的端到端延迟、或固定延迟下的成功率衡量。当前采样器对整个 chunk 共用一个 ODE 时间。 |
| [07 动作与未来运动一致](07_action_gaussian_motion_consistency.md) | 从一个时间对齐的短窗口开始，用反归一化关节值、双臂正运动学和相机外参对齐机器人自身的点，再研究稳定夹持的物体。 | 有条件备选。推、滑、开盖和稳定抓持需要不同物理关系。FlowVLA 已对齐点流和 TCP，GeoPredict 已用机械臂轨迹引导 Gaussian 细化。[FlowVLA](https://arxiv.org/abs/2610.16160) · [GeoPredict](https://arxiv.org/abs/2512.16811) |

## 首选实验：哪一部分未来几何帮助当前动作

以 `open_laptop` 为例。接近盖沿时，盖沿位置可能决定能否勾住；更远未来，大面积转动的盖面会得到很高的 RGB 运动权重。可检验的问题是：把有限的重建梯度分给哪一处、哪一时刻，更能降低抓空和开盖失败率？

1. **先测前缀是否影响控制。** 在已有第二阶段 checkpoint 上，同一初始场景和动作噪声下比较正常前缀、同任务跨 episode 交换前缀、等长度均值前缀。交换发生在 VLM 输入处，图像、语言和状态保持一致。同步记录动作差异和闭环成功率。交换会产生分布偏移，需结合均值干预与未经干预的基线解释。若策略几乎不受影响，先查动作对前缀的依赖，再决定是否投入重建加权。
2. **先量梯度，后训练。** 在动作模仿损失已开启的第二阶段，固定同一训练样本的 flow-matching 时间和噪声，在有效动作维度上求动作损失对输入前缀的梯度。把未来几何损失按近/远时刻、运动/静止区分成四组，各自按有效像素归一化，再求对同一前缀的梯度。用梯度余弦估计局部方向是否一致，并记录范数、有效像素数和跨批稳定性。该量近似一次表示更新的局部作用，最终策略收益要通过闭环验证。
3. **小规模训练。** 若各组出现可重复的差异，用有下限、归一化的权重调节区域损失，权重停止梯度并间隔更新，记录训练 GPU 小时。现有 LPIPS 是整图项，第一版只给可分解的像素损失加权。推理继续用原有前缀和动作专家。
4. **给简单解释机会。** 同条件比较已有运动权重、固定近未来、仅 flow 可靠性、全局梯度加权、区域与时刻加权，以及打乱区域权重。若固定近未来表现相当，就优先采用简单方法；若打乱后收益仍在，应检查有效 loss 尺度。辅助梯度相似度早有先例，潜在贡献在于验证操作中哪些空间与时间监督有控制价值。[梯度相似度加权](https://arxiv.org/abs/1812.02224)

GaussianDream 已建立训练期 Gaussian 监督，GaussianDream++ 进一步以 20 个策略原生 world token 做当前和未来建模，并在部署时移除 VGGT/TGE。若用密集前缀，论文需要给出精细操作收益及端到端延迟。公开论文的跨数据集分数只作背景，方法间的增益应由本项目同协议实验给出。本次检索未确认完全相同的分区、分时实验，也不足以断言首创。[GaussianDream](https://arxiv.org/abs/2605.20752) · [GaussianDream++](https://arxiv.org/abs/2608.25659)

## 备选实验：监督一次操作造成的物体变化

在 `lift_pot` 中，双腕抬起但锅留在桌面是明确失败。在 `open_laptop` 中，机械臂走完轨迹而盖子仍关闭也是失败。可在演示中用夹爪变化、关节速度或仿真事件提议时间窗，重放时导出目标物 ID、物体姿态或铰链角，训练前缀预测事件前后锅相对双腕的位移、盖子相对底座的角度。标签仅参与训练和诊断。先检查关键帧覆盖率与物体标签可得性。相同未来帧数量下比较固定时间、随机时间、事件时间，再比较事件分类和物体结果监督。已有工作使用关键帧与阶段辅助任务；这里要证明物体相对几何提供独立的操作收益。[StaKe](https://arxiv.org/abs/2606.26801) · [GeoPredict](https://arxiv.org/abs/2512.16811)

## 新增备选（2026-12-03）

在同一仿真状态分别扰动左臂、右臂和双臂，测量两臂误差共同出现时多出来的失败风险。该信号可直接用于优化动作预测。优先用 `lift_pot` 验证它对自然失败的解释力，再决定是否收集大规模分叉数据。[方向八的实验与近邻查重](08_bimanual_joint_error.md)

## 闭环评测与是否继续投入的标准

- **主结果。** 用清单中的 `click_bell`、`lift_pot`、`open_laptop`、`place_shoe` 做先导实验。依次比较 LingBot、原始 world-model、仅修正监督的 world-model、修正基线加新方法。使用相同数据划分、初始化来源、训练预算、推理精度、动作执行长度和场景种子。分别报告 clean 与 randomized 的逐任务成功次数/总次数、任务宏平均和配对成功率差。按同一场景配对重采样估计 95% 区间，同时报告独立训练种子间波动。选题和调参使用验证集，保留独立种子用于最终测试。[实际任务清单](../../data/training_data/robotwin_a10080.txt) · [闭环评测入口](../../experiment/robotwin/start_robotwin_infer_and_eval.sh)
- **机制证据。** 给失败回放标注抓空、单侧脱手、盖子未打开、放置偏移。统计这些失败的频率以及模型对前缀干预的反应。开环动作误差、PSNR、深度误差、flow 误差用于定位原因。
- **真机验证。** 若有对应硬件，固定控制频率、动作执行长度、相机与任务成功判据，预先规定物体初始位置和干扰条件，在配对重置条件下交替运行基线与方法。记录成功数、尝试数、人工接管与端到端延迟。仿真结果单独列出。
- **投入判断。** 若修正基线加方法在保留场景中持续优于仅修正基线和简单加权，且预期失败类型减少，再扩大到更多任务或真机。若只有 PSNR 或开环误差改善，成功率结论仍待验证；若置信区间过宽，先增加独立场景。若低成本对照追平复杂方法，则收缩方法和论文主张。
