# 训练数据、Sidecar 与相机标定汇总

本文汇总 Lingbot3D 项目当前（3D 分支，`3Dbase1-Action_Aware_Reconstruction_Wrighting`）训练数据的组成、各类 sidecar 的作用，以及真实采集相机（Astra Mini / Orbbec）标定的完整结论。目的是让后续复现实验、接入真实数据、扩展创新点时，对"输入里到底需要什么、在哪个坐标系"有统一认识。

---

## 1. 训练数据总览

训练输入由三部分构成：

1. **LeRobot 数据集本体**（`data/datasets/<name>`）：RGB 图像、state、action、episode/frame 索引。图像列名为 `observation.images.cam_high`、`cam_left_wrist`、`cam_right_wrist`。
2. **Offline sidecar**（`data/*_sidecars/<dataset>`）：每帧/每 episode 的额外几何标签，按 `episode_index + frame_index` 与数据集对齐。
3. **训练列表**（`train_path`）：一个文本文件，每行一个数据集路径。base1/base2 使用的是 `runs/robotwin_3dbase1_action_aware_stage2/train_list.txt`，包含 10 个条目（5 个任务 × clean/randomized，外加一个 smoke）。

### 1.1 现有 sidecar 类型

| Sidecar | 目录 | 内容 | 谁需要 |
|---|---|---|---|
| camera | `data/camera_sidecars/` | 每帧三个相机的内参、外参 | 3D 高斯解码/渲染损失 |
| depth | `data/depth_sidecars/` | 每帧三路离线深度图（DA2） | 高斯深度监督 |
| flow | `data/flow_sidecars/` | 未来帧 3D flow `[5,256,256,3]` | 世界模型分支（`feat/world-model`） |
| normal | `data/normal_sidecars/` | MoGe top-view 法线，`normal_q127` int8 | base4 接触几何场 |
| contact | `data/contact_sidecars/` | 接触事件、距离、SDF | base4 接触几何场 |

### 1.2 与 base1/base2 对齐的 10 个数据集

```
robotwin_smoke_v2
robotwin_adjust_bottle_randomized_500
robotwin_click_bell_clean_50 / randomized_500
robotwin_lift_pot_clean_50 / randomized_500
robotwin_open_laptop_clean_50 / randomized_500
robotwin_place_shoe_clean_50 / randomized_500
```

控制变量原则：任何新创新点（base2/base3/base4/世界模型）若要与既有结果对比，必须使用**同一训练列表、同一 checkpoint、同一阶段调度、同一评估种子**。

---

## 2. Camera sidecar：内容与坐标系

### 2.1 实际内容

每个 episode 的 `*.camera.npz` 对三个相机（`camera_top`、`camera_wrist_left`、`camera_wrist_right`）逐帧存三个矩阵：

| 键 | 形状 | 含义 | 约定 |
|---|---|---|---|
| `intrinsic_cv` | (T,3,3) | OpenCV 内参 K | 主点 (cx,cy)，像素单位 |
| `extrinsic_cv` | (T,4,4) | **world → camera** 刚体变换 | OpenCV 相机系：x 右、y 下、z 前 |
| `cam2world_gl` | (T,4,4) | **camera → world** 刚体变换 | OpenGL/SAPIEN：x 右、y 上、z 后 |

`extrinsic_cv` 与 `cam2world_gl` 是同一位姿的两种约定：互为逆，且 y/z 轴方向相反。

数据加载时 `base_dataset.py:337-345` 把它们放进 batch：`camera_intrinsics`、`camera_extrinsics`（=`world_to_cam`=`extrinsic_cv`）、`camera_cam2world`、`camera_valid_mask`。模型主路径实际只消费前两者；`camera_cam2world` 和 `camera_valid_mask` 目前只是被透传。

### 2.2 内参与外参在模型里的作用

高斯重建损失 `_gaussian_rgb_render_loss`（`modeling_lingbot_vla_v2.py:1027`）：

1. VGGT 从 RGB 预测深度 → decoder 输出 depth map；
2. **内参**反投影得到相机坐标 3D 点：\(x=(u-c_x)/f_x \cdot z,\; y=(v-c_y)/f_y \cdot z\)；
3. `inv(extrinsic_cv)` 把点转到**世界坐标**，作为高斯中心 `means`（`gaussian_decoder.py:401-403`）；
4. 用 `extrinsic_cv` 把高斯投影回各相机视角渲染，算 RGB/LPIPS 损失和深度损失。

VGGT 提 token 只用 RGB（`enable_camera=False`，且只取第一个视角），不需要相机参数。推理端 `deploy/lingbot_vla_v2_policy.py` 也只传 `pil_images`，不传相机矩阵。

### 2.3 单视角配置下外参是冗余的

当前 base1/base2/base3 配置均为：

```yaml
gaussian_render_view: camera_top
gaussian_render_views: [camera_top]
```

只有 `camera_top` 单视角。decoder 用 `inv(T_world→cam)` 把点转到世界，renderer 又用 `T_world→cam` 转回相机——同一个相机、同一个姿态，两步严格互逆，外参在端到端损失里抵消。深度损失直接比较 depth map 和 depth sidecar，不碰外参。

因此：

- 如果只做单视角重建，`RGB + 内参 + depth sidecar` 理论上足够复现全部训练损失；
- 但一旦启用多视角（如加入腕部相机），外参就是跨视角一致性的核心，不能省；
- "世界坐标"的语义也会在外参去掉后丢失（逐帧坐标系不统一，无法跨帧做 3D 一致性或可视化到机器人工作空间）。

---

## 3. 真实采集相机：Astra Mini 标定

### 3.1 设备与采集链路

- 设备：Orbbec Astra Mini，USB `2bc5:0407`，RGB-D 相机。
- 转发脚本：`astra_cam_forwarder2.py`（OpenNI2 ctypes 直调），只开彩色流（`ONI_SENSOR_COLOR`），像素格式 200 = RGB888，640×480 @ 30fps。
- 输出：JPEG 帧 + OpenNI 帧号/设备时间戳/读取墙钟时间，经 UDP 9200 发送（`rgb_wire_v2` fragmentation）。**没有深度流、没有逐帧相机参数**。

### 3.2 关键纠错：FOV 推算 ≠ 标定内参

早期从 OpenNI2 标准属性读到 HFOV=57.96° / VFOV=45.12°，推算出 `fx≈fy≈577.75`。脚本自己标注"非标定值"。后来读出真正的出厂标定，发现：

| 相机 | 出厂 fx | 对应 HFOV |
|---|---:|---:|
| IR/深度 (`l_intr_p`) | **577.75** | **57.961°** ← 早期 FOV 推算读的是这个 |
| RGB (`r_intr_p`) | **518.20** | 63.392° ← 转发脚本实际发的是 RGB |

即用 577.75 当 RGB 焦距会让 3D 点系统性放大 **11.5%**。这个问题已通过读出厂标定纠正。

### 3.3 出厂标定（`OBEXTENSION_ID_CAM_PARAMS=14`）

来源：`oniDeviceGetProperty(OBEXTENSION_ID_CAM_PARAMS=14, ...)`，SDK 为 Orbbec OpenNI 2.3.0.86。

**RGB（`r_intr_p`，顺序 fx,fy,cx,cy）**：

```
fx = fy = 518.2040405273438
cx = 324.5774841308594
cy = 240.1626739501953
```

**RGB 畸变（`r_k`，顺序 k1,k2,p1,p2,k3）**：

```
[0.0322887488, -0.0983285457, -0.0035844820, -0.0035816208, -0.0324830376]
```

**深度/IR（`l_intr_p`）**：

```
fx = fy = 577.7535400390625
cx = 319.4809265136719
cy = 238.5465850830078
```

**深度畸变（`l_k`）**：

```
[-0.1100305319, 0.3985178769, -0.0029658112, -0.0024543751, -0.4582741261]
```

**RGB↔深度外参**：

```
r2l_R = [[ 0.9999932647,  0.0036753637,  0.0000661685],
         [-0.0036754180,  0.9999929070,  0.0008365241],
         [-0.0000630935, -0.0008367617,  0.9999996424]]   (正交误差 4e-8, det=1)
r2l_t = [-25.4647521973, 0.0701919198, 0.0170803666] mm  (基线 2.55 cm)
```

**分辨率基准**：cx≈320, cy≈240 表明标定就是基于 640×480，与当前流一致，**无需缩放**。注意 `calibration_reference_resolution` 字段为空，但可由数值直接确认。

### 3.4 镜像问题（已解决）

- OpenNI2 报告 `driver_mirror = true`（属性 ID 7）。
- 转发脚本中 `img[:, :, ::-1]` 是 **RGB→BGR 通道转换**，不是空间镜像。
- 真正的空间翻转只有 `--flip`：`img[:, ::-1]`（第二轴=列），默认 `False`。
- 实拍验证：不带 `--flip` 时，保存的图与真实场景**左右颠倒** → 驱动镜像生效。
- **正式采集使用 `--flip`**，软件翻转抵消驱动镜像，发到接收端的图**朝向正常**。

结论：`is_flipped = false`，出厂内参**原样使用**（`cx = 324.577`，畸变无需改、无需变号）。如果不用 `--flip`，则必须把 cx 改成 `W - cx ≈ 315.4` 且 p1/p2 变号——容易出错且与仿真数据朝向不一致，不采用。

### 3.5 真实数据能不能用于训练

| 用途 | 是否可用 | 说明 |
|---|---|---|
| VLA 动作模仿 | ✅ | RGB + 已知内参足够；还需机器人 state/action 与 device timestamp 对齐 |
| 3D 高斯重建（base1/2/3） | ⚠️ 有条件 | 走"RGB → 离线 MoGe/DA2 深度 → 高斯"管线可行（与仿真数据一致）；要真深度必须开 `ONI_SENSOR_DEPTH` |
| base4 接触几何 | ❌ 目前不行 | 缺相机→机器人基座外参（手眼标定），缺接触 ground truth（真实数据无 PhysX） |

---

## 4. 评测结果（ episode-aligned，open_laptop / demo_clean，50 episodes）

三组使用同一 checkpoint 家族、同一 `--episode_aligned`、共同 48 seed，instruction 逐 seed 完全一致（mismatch=0）。

| 组别 | 成功率 | 共同 seed 成功率 |
|---|---:|---:|
| base2 action allocation（3D） | 31/50 = 62.0% | 31/48 = 64.6% |
| 普通 3D base（3dbase1 19k） | 29/50 = 58.0% | 28/48 = 58.3% |
| no-3D base（关 gs_3d） | 21/50 = 42.0% | 20/48 = 41.7% |

配对 McNemar：

- base2 vs 普通3D：净胜 +3（10 胜 7 负），p=0.63 → **不显著**
- base2 vs no-3D：净胜 +11（17 胜 6 负），p=0.035 → 显著
- 普通3D vs no-3D：净胜 +8（11 胜 3 负），p=0.057 → 边缘显著

结论：3D 分支本身有明确收益；base2 的 action allocation 相对普通 3D 仅 4 个百分点，统计上无法与噪声区分。

结果目录：

```
eval_results/ab_open_laptop_aligned/robotwin_3dbase2_action_alloc_19000_19k_demo_clean_20261206_083910/
  A__base2_actionalloc_3d_aligned
  B__plain3d_base_aligned
  C__no3d_base_aligned
```

---

## 5. 相关知识库提交

| 分支 | commit | 内容 |
|---|---|---|
| `3Dbase1-Action_Aware_Reconstruction_Wrighting` | `24e67e7` | 推理时 no-3D 开关、episode-aligned 评测、probe 钩子、launcher 修复 |
| `3Dbase2-Action_Aware_Geometric_Token_Allocation` | `80320b4` | 同步 episode-aligned 评测脚本 |
| `feat/world-model` | `6bd4329` | flow sidecar 严格校验与重生成 |

---

## 6. 待办

1. 若要做 3D 重建的真实数据训练，在采集端增加 `ONI_SENSOR_DEPTH` 深度流并验证与 RGB 的 D2C 对齐。
2. 若要做 base4 接触几何，补手眼标定（相机→机器人基座外参）和接触标签来源。
3. 维持 sidecar 严格校验：`flow` 必须 5D + `future_stride=49`/`future_horizon=5`；`normal` 为 `normal_q127` int8；`contact` 含 event/distance/SDF。
