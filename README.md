# MediaPipe 智能手势识别系统

## 1. 项目简介

本项目使用 Python、OpenCV、MediaPipe Tasks Vision 和 Tkinter 实现实时手势识别。
程序从摄像头获取视频帧，利用 MediaPipe 提取手部 21 个关键点，再使用几何规则识别常见手势，并在图形界面中显示结果。

## 2. 功能

- 实时摄像头预览，画面镜像显示。
- 最多检测两只手，并绘制手部关键点及连接线。
- 识别张开手掌、握拳、剪刀手、点赞、OK、数字 1—10 等手势。
- 各手指使用独立关节角阈值；手势识别按 OK、交叉 10、点赞、握拳、空心 0、数字及剪刀/布的优先级短路判断。
- 同一候选连续命中 `DEBOUNCE_FRAME` 帧后才正式输出；短暂误判/丢点由 `RELEASE_GRACE_FRAME` 与 `NO_HAND_GRACE_FRAME` 宽限，不立即清除已确认结果。
- 计算器可点“修改第一个数”重新录入首数，也可在选运算前换一个手势修正首数。
- 摄像头叠加显示关键手指状态、候选手势、防抖帧数、掌平面对齐、指尖前后量和 7/9 三维距离；控制台输出原始相机 z 与平滑后局部几何值及每条规则命中状态。
- 数字 2 / 剪刀要求食指、中指分开伸直；数字 10 必须通过两指线段相交条件。
- 支持数字 6—10 的单手特殊姿势，以及带可测掌心空洞的数字 0。
- 提供“石头剪刀布”和“加减乘除”两个交互模式。
- 可随时点击“普通模式”返回普通识别；模式结果和计算表达式显示在摄像头上方。
- 显示当前检测到的手部数量和识别结果。
- 对手势变化生成事件记录。
- 将识别事件导出为 CSV 文件。
- 摄像头在后台线程运行，避免界面因视频读取而卡顿。

## 3. 环境建议

建议使用 Windows 10/11 和 64 位 Python。运行时请确认 IDE 选择的是项目虚拟环境 `.venv\Scripts\python.exe`，并在该环境中执行 `pip install -r requirements.txt`。
本项目适配 `mediapipe==1.2.3` 的 Tasks Vision API。手部检测模型位于 `gesture_app/hand_landmarker.task`。

## 4. 安装

在 PyCharm 底部 Terminal 中执行：

```bash
python -m venv .venv
```

Windows 激活虚拟环境：

```bash
.venv\Scripts\activate
```

安装依赖：

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. 运行

在 PyCharm 中打开项目根目录，运行 `main.py`。
点击“启动摄像头”，允许 PyCharm/Python 使用摄像头；将手放在摄像头前并保持光线充足。
点击“停止摄像头”结束识别；点击“导出识别记录”可保存 CSV。
摄像头上方控制栏提供“普通模式”“石头剪刀布”和“加减乘除”按钮。可在摄像头启动后随时切换模式。
石头剪刀布模式由画面左右两名玩家同时出手，系统自动判断胜负或平局；加减乘除模式先伸出第一个数字，再按 A（加）、S（减）、T（乘）、D（除），然后伸出第二个数字，除数为 0 时会提示不能除以 0。按 R 可重置当前模式。计算器中握拳作为数字 9，剪刀手作为数字 2。

数字 7 与 9 使用掌平面局部坐标计算三维前后关系，并以连续 3 帧中值抑制 z 抖动。7 要求食/中/无名指前伸且三维距离与横向间距都小，拇指和小指不前伸；9 要求只有食指前伸，中/无名/小指指尖都在掌平面后方，拇指只按横向偏移判定。7/9 需连续命中 7 帧；方向、距离及对齐阈值可在 `gesture_app/recognizer.py` 顶部调整。

## 6. 项目结构

```text
mediapipe_gesture_project/
├── main.py
├── requirements.txt
├── README.md
└── gesture_app/
    ├── __init__.py
    ├── camera.py
    ├── gui.py
    ├── recognizer.py
    └── hand_landmarker.task
```

`hand_landmarker.task` 是 MediaPipe Tasks 使用的手部检测模型。若文件缺失，可从 [Google 官方模型地址](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) 重新下载并放到 `gesture_app` 目录。

## 7. 核心实现思路

1. `CameraWorker` 使用 OpenCV 打开摄像头并逐帧读取图像。
2. 将 BGR 图像转换为 RGB，传入 MediaPipe Tasks 的 `HandLandmarker` 视频模式。
3. MediaPipe 输出手部 21 个归一化关键点。
4. 同时利用 MediaPipe 的图像关键点和三维 world landmarks：通过手指 PIP/DIP 关节角、指尖相对掌根距离比例、闭环/掌面面积比例和图像平面线段相交几何判断识别手势。
5. 将带有关键点和识别标签的图像通过线程安全队列传递给 Tkinter 主线程。
6. Tkinter 更新画面、结果和统计信息，并支持 CSV 导出。

## 8. 注意事项与局限

- 手势分类采用可解释的几何规则，并非训练得到的通用手势分类模型。
- 识别基于 MediaPipe 21 点关键点及 world landmarks，分类使用项目内可调的几何规则，并非官方预训练手势分类器。
- 手指伸展由三维关节角与掌根距离比例共同判断，拇指不再依赖固定的左右手 x 方向；因此对左右手、镜像和掌心/手背朝向更稳健。但严重遮挡、极端侧视、手指交叉、手离摄像头过近或光线不足仍会影响识别。
- `gesture_app/recognizer.py` 顶部集中列出几何阈值；`DEBOUNCE_FRAME` 控制普通手势连续命中帧数，`DEPTH_GESTURE_DEBOUNCE_FRAME` 和 `DEPTH_METRIC_SMOOTHING_FRAMES` 控制 7/9 的专用防抖，`RELEASE_GRACE_FRAME`/`NO_HAND_GRACE_FRAME` 控制保持时长。
- 几何判定无法消除严重遮挡、极端侧视、手指互相遮挡、手离摄像头过近或光线不足造成的关键点偏差。
- 实现参考：[cvzone HandTrackingModule](https://github.com/cvzone/cvzone/blob/master/cvzone/HandTrackingModule.py) 的 21 点/指尖结构，以及 [MediaPipe angle-robust palm basis example](https://github.com/kashisapadhy28-stack/opencv-computer-vision-projects/blob/main/mediapipe/hands.py) 的掌心局部坐标思路；本项目保留原始 MediaPipe Tasks 摄像头循环，并针对自定义手势实现自有几何规则。
- 如果摄像头不是默认设备，可在 `gesture_app/camera.py` 中将 `camera_index=0` 改为 1 或其他设备编号。
- 如果 Windows 摄像头被其他软件占用，请先关闭占用程序。
- 关闭窗口时程序会释放摄像头资源。

## 9. 答辩演示建议

1. 展示项目启动和图形界面。
2. 依次演示张开手掌、握拳、剪刀手、点赞和 OK。
3. 展示手部关键点实时跟踪。
4. 演示识别事件统计和 CSV 导出。
5. 介绍 MediaPipe 关键点检测、规则分类、线程队列和 GUI 的模块分工。

## 10. 参考资料

- [Google AI Edge：MediaPipe Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
- [Google AI Edge：MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
- [MediaPipe Hands：关键点、world landmarks 与 handedness 说明](https://chuoling.github.io/mediapipe/solutions/hands.html)

## 11. 可扩展方向

- 增加自定义手势及快捷操作。
- 采集数据并训练机器学习分类器，提高复杂角度下的识别效果。
- 增加识别准确率、帧率和响应延迟实验。
- 增加识别历史可视化和统计图表。


## 12. 本次核心手势几何规则（1 / 8 / 7 / 9 / 石头）

本次在原 `HandGestureRecognizer` 中增加 `_core_shape_metrics()` 和
`_classify_core_shapes()`，优先识别这五类手势；其余手势仍交给原分类器，
摄像头循环、MediaPipe Tasks 模型、双手追踪和原有防抖流程保持不变。

- 角度：使用 `MCP-PIP-TIP` 顶点角，180°表示接近伸直；另记录 PIP/DIP 角，
  避免只看单个关节漏掉弯折。
- 归一化：所有长度除以 `distance(landmark[0], landmark[9])`。
- 拇指：独立使用 2-3-4 角度、拇指尖到食指 MCP 的距离比例及掌心距离，
  不套用四指的判定。
- 数字 1：食指伸直，中/无名/小指弯曲，拇指收回。
- 数字 8：与数字 1 相同的四指状态，但拇指必须伸直；两者不会共用同一拇指条件。
- 数字 7：食/中/无名指伸直，小指和拇指收回；三根目标指尖两两最大距离不超过
  `0.48 * palm_scale`。此距离使用 world landmark 的三维欧氏距离，而不是单独 z。
- 数字 9：食指主角度在 105°—154° 的弯钩区间；其他三指和拇指收回，
  食指指尖沿掌部纵轴比其余指尖平均位置高 0.12—1.10 个掌长。
- 石头：四根手指都至少有一个明显弯折关节，四个指尖到掌心中心均不超过
  `1.35 * palm_scale`，且拇指收回。
- 调试：控制台 `core_angles` 输出每指 full/PIP/DIP 角度；
  `core_extended` 输出伸直状态；`core_tip_palm` 输出指尖到掌心距离；
  `core_tip_dist` 输出数字 7 的三组指尖距离；`core_thumb` 输出拇指伸直状态。

核心阈值都写在 `_classify_core_shapes()` / `_core_shape_metrics()` 的注释旁。
不同摄像头、手型、手掌侧视程度仍可能需要用真实画面微调阈值。
