# vision_exo · 视觉驱动外骨骼意图识别实时闭环 demo

定位:**dev/demo 闭环载体**(EMG/IMU 公开数据仍是科研基准)。物理引擎 **MuJoCo**,推理可跑在 Intel **CPU / Arc 核显 / AI Boost NPU**(经 OpenVINO)。

```
Source → SignalSynth → Predictor → AssistController → ExoSim
摄像头/合成   伪IMU/EMG    SNN意图     相位门控助力      MuJoCo双腿
```

---

## 1. 快速开始

所有命令在 `D:\cyberbone` 下,先设路径:
```powershell
$env:PYTHONPATH="D:\cyberbone\src"
```

### Web 仪表盘(推荐,主 demo)
```powershell
.venv\Scripts\python -m vision_exo.webui          # 然后浏览器开 http://127.0.0.1:8010
```
端口默认 8010(8000 常被别的项目占)。可选 `--port` `--fps` `--weights`。

### 命令行闭环(无 UI,headless / CI)
```powershell
# 合成步态,无摄像头
.venv\Scripts\python -m vision_exo.run --source synthetic --steps 300

# 摄像头实时 + 窗口(本机有 GUI 时)
.venv\Scripts\python -m vision_exo.run --source webcam --predictor snn --device NPU --show --view --steps 0
```

---

## 2. Web 仪表盘说明

### 两个画面
- **左 · 实时骨架与动作**:webcam → 真人 + MediaPipe 姿态骨架叠加(下肢高亮)+ intent HUD;synthetic → 从髋膝角画的矢状火柴人(无摄像头也能演示)。
- **右 · 腿部动作预测(+Xms)**:第二个 MuJoCo 模型,显示腿"将要"到的位置。两种来源:
  - **analytic**(默认):把识别意图的标准步态剖面按"当前相位 + horizon/周期"向前外推。
  - **LEARNED**(开启 online training 后):在线学习的预测器输出(见 §5)。

### 控件(右侧面板)
| 控件 | 作用 |
|---|---|
| **inference device** | 热切换 `torch / CPU / GPU / NPU`,延迟随后端实时变(见 §3) |
| **source** | `synthetic ↔ webcam` |
| **phase gate** | 相位门控开关(只在 heel-strike 提交助力模式切换,压抖动) |
| **forecast horizon** | 右窗提前量 `now / +200 / +400 / +600 ms` |
| **online training** | 实时自监督训练开关 + 💾save / ↺load(见 §5) |
| **record clip** | 选模式 + 录制,存 `data/recordings/rec_*.npz` 供重训(见 §4) |

### 遥测格
预测意图 / 助力模式 / 步态相位条 / 吞吐(fps + ms/infer) / **SNN 发放率** / **能耗 vs GRU(×↓)** / **在线预测误差(loss + 步数)**。

---

## 3. 推理设备(CPU / GPU / NPU,经 OpenVINO)

视觉 SpikingGRU 已导出为 OpenVINO IR,可在三种 Intel 后端跑,三者 argmax 与 torch **100% 一致**(精度保留)。实测(win32 小模型):

| 设备 | 中位延迟 | 备注 |
|---|---|---|
| CPU (Ultra 9 185H) | **~0.3–0.6 ms** | 对这小模型最快 |
| NPU (AI Boost) | ~3.5–6.5 ms | 价值在**卸载** CPU,非提速;仍 ~10× 余量过 30fps |
| GPU (Arc iGPU) | ~4 ms | |

**NPU 首次编译奇慢(~19min)**→ 已开 OpenVINO 缓存(`data/ov_cache`),之后秒级加载。导出 + benchmark:
```powershell
.venv\Scripts\python src\npu_vision.py    # 生成 data/vision_snn.onnx + vision_snn_npu.xml + 三设备跑分
```

---

## 4. 录制真实数据 → 重训意图分类器

当前 `data/vision_snn.pt` 是**合成步态训练的占位**。用真人数据重训:

1. **录制**:webui 切到 `webcam`,每种模式(走/上楼/下楼/站)在镜头前各走 **≥2 段**,用录制下拉选模式 + 录制按钮 → 每段存一个 `data/recordings/rec_*.npz`(`X[n,8]` 特征 + `y[n]` 标签 + `win`)。
2. **(可选)按人命名**:把文件重命名加人名前缀如 `ab01_walk_01.npz`,加载器会**按人切分** train/eval(防泄漏);默认 `rec_*` 命名则按文件切分。
3. **重训**:
```powershell
.venv\Scripts\python src\train_vision_snn.py --recordings data\recordings --mix-synthetic
# --mix-synthetic: 数据少时用合成增强 train(eval 仍纯真实);不给 --recordings 则纯合成
```
4. 重启 webui,`vision_snn.pt` 已是真人版(存 `trained_on` 字段)。

> 数据三层:每帧 8 维特征 → episode(`rec_*.npz`)→ 滑窗(win32, stride4, 因果标签取窗末帧)。详见 `dataset.py`。

---

## 5. 在线自监督实时训练(预测未来腿姿)

**与 §4 不同**:这里训练的是「预测 H 毫秒后腿部运动学」的回归模型,**自监督**——H 帧后真实骨架到了就是免费标签,无需人工标注。

- webui 右侧 `online training` → `train: on`:右窗换成在线学习的预测器,用「H 毫秒后真实骨架 vs 当时的预测」的 MSE 实时反传(每帧一步 Adam,fps 仍稳 30)。边走边看右窗 `loss` 下降、预测腿姿越来越贴合。
- `train: off`:冻结当前模型继续预测。
- `💾 save model`:存到 `data/forecaster.pt`(权重 + 跑动归一化 + 步数)。
- `↺ load model` / **启动自动加载**:`data/forecaster.pt` 存在时开机即载入并直接用(冻结)。

> 实现 `forecaster.py`:复用 SpikingGRU 当回归器(小型 win16/hidden32);延迟标签 SGD。单样本在线学习噪声大,靠 EMA + 步态周期性收敛;合成源每 4s 切模式时 loss 会跳一下再适应。

---

## 6. 其它

- **骨架去抖**:`WebcamPoseSource` 内置 One-Euro 滤波(`mincutoff=0.5, beta=0.5`),静止抖动降 ~4×,同时平滑画面和喂预测器的输入。
- **MediaPipe**:用 Tasks API `PoseLandmarker`(本机 mediapipe 0.10.35 已无 legacy `mp.solutions`),需 `data/pose_landmarker_lite.task`。
- **诚实口径**:能耗是 45nm 估算非实测;视觉模型合成训练(占位);右窗 analytic 预测是相位外推非学习提前量;纯视觉无 EMG 超前放电。

## 文件
| 文件 | 作用 |
|---|---|
| `webui.py` | FastAPI 后端 + 闭环 Engine 线程 + 两路 MJPEG + 控制/录制/存读端点 |
| `static/index.html` | 单页暗色仪表盘(原生 JS) |
| `run.py` | 命令行闭环(`--show` 窗口 / `--view` MuJoCo viewer) |
| `sources.py` | 感知源 + One-Euro 去抖 |
| `predictor.py` | `SpikingGRUPredictor`(torch)/ `OVVisionPredictor`(OpenVINO 设备) |
| `forecaster.py` | 在线自监督未来腿姿预测器 |
| `display.py` | 骨架/火柴人叠加 + HUD |
| `controller.py` `exosim.py` | 相位门控助力 / MuJoCo 双腿(含离屏渲染) |
| `dataset.py` `features.py` | 窗口化数据集(合成 + `episodes_from_recording`)/ 8 维特征 |
| `../train_vision_snn.py` `../npu_vision.py` | 重训(`--recordings`)/ OpenVINO 导出+跑分 |
