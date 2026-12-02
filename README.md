# 传感器布局与盲区分析（Sensor Coverage Studio）

在车辆包围盒上摆放相机 / 激光雷达 / 毫米波雷达 / 超声波，用鼠标拖动调整安装位置，放置障碍物，
实时计算每个传感器和整套方案的**检测范围、车身近场盲区、冗余度和遮挡损失**，并导出指标报告。

原生桌面程序（PySide6 + VTK），部署在 WSL2 Ubuntu 22.04 中，通过 WSLg 在 Windows 桌面上显示。

![等轴测视图](docs/screenshot_iso.png)

![俯视图](docs/screenshot_top.png)

## 功能

- **车身**：长 / 宽 / 高包围盒（后轴中心或几何中心为原点），是所有传感器的遮挡体。
- **传感器**：相机（针孔视锥）、激光雷达（方位 × 俯仰球楔）、毫米波雷达（多波束 + RCS 距离缩放）、超声波。带常用型号预设，全部参数可编辑。
- **交互**：在 3D 场景中点击选中、按住拖动（Ctrl / Shift 约束轴向），方向键微调，A/D 调偏航、T/G 调俯仰；左侧列表勾选启停、多选查看“共同覆盖”；撤销 / 重做。
- **障碍物**：轿车 / SUV / 卡车 / 公交 / 墙护栏 / 行人 / 立柱 / 自定义方块，可拖动、旋转、改尺寸，可标记为“对毫米波雷达透明”。
- **覆盖图**（地面逐格判断，四种着色）：冗余度、传感器类型、选中传感器共同覆盖、选中传感器盲区（区分车身遮挡与障碍物遮挡）。
- **指标**：总体 / 近场 / 远场 / 8 个分区（前、左前、左、左后、后、右后、右、右前）的面积、覆盖率、盲区面积、冗余率；每种传感器类型单独覆盖率；每个传感器的视场面积、可检测面积、车身 / 障碍物遮挡面积与遮挡比例；障碍物导致的覆盖损失；当前检测目标下各波束的有效距离。
- **检测目标模型**：几何点 / 行人 / 骑行人 / 轿车 / 卡车 / 自定义（尺寸 + RCS）。
- **导出**：场景 JSON、报告（JSON + CSV + 覆盖网格 CSV + 俯视 / 近场 / 等轴测 PNG）、传感器外参（欧拉角 / 四元数 / 4×4 矩阵）。
- **命令行批处理**：不开窗口，对场景文件直接出报告，便于批量比较布局。
- 计算在后台线程执行；拖拽时按粗网格实时预览，松开后按设定分辨率重算（示例场景 0.25 m 网格约 18,000 格，单次约 15–20 ms）。

### 借鉴了哪些开源项目

| 项目 | 借鉴的点 |
|---|---|
| [TUMFTM/AVSensorCoverage](https://github.com/TUMFTM/AVSensorCoverage) | 逐格视场判断 + 射线检测车身自遮挡；分区 / 近远场覆盖率与冗余条件；按区域出指标 |
| [matsushimax/SensorLayoutStudio](https://github.com/matsushimax/SensorLayoutStudio) | 3D 拖拽布局、半透明视场体、共同覆盖与单传感器盲区高亮、场景保存与位姿导出 |
| [Sherin-SEF-AI/Vantage](https://github.com/Sherin-SEF-AI/Vantage) | 面板里直接给出盲区面积 / 覆盖率 / 冗余度数字；“障碍物致失去覆盖”指标；无界面命令行批处理；目标尺寸相关的距离限制 |
| [TakGoto123/vehicle_sensor_coverage_viewer](https://github.com/TakGoto123/vehicle_sensor_coverage_viewer) | JSON 场景格式：车身长宽高 + 坐标原点、可复用的传感器模型、多种视场形状 |

SensorLayoutStudio 本身只做可视化、不出数值、不支持雷达；本程序补上了数值指标与报告、毫米波雷达、超声波和障碍物。

## 安装（WSL2 Ubuntu 22.04，已部署在 `~/sensor-coverage-studio`）

```bash
cd ~/sensor-coverage-studio
sudo bash setup_system.sh     # python3-venv、Qt6 在 X11 下需要的 xcb 库、mesa-utils
bash setup_env.sh             # 创建 .venv 并安装锁定版本的依赖（约 1 分钟）
```

依赖：Python 3.10、numpy 1.26、VTK 9.3.1、pyvista 0.44.1、pyvistaqt 0.11.1、PySide6 6.8。渲染使用 WSLg 的 Mesa D3D12 硬件加速。
中文标注需要系统中存在中文字体（本机使用 `~/.fonts/msyh.ttc`），也可用环境变量 `SCS_FONT=/path/to/font.ttf` 指定。

## 启动

- **Windows**：双击桌面上的 `传感器布局盲区分析.bat`（或项目目录中的 `start_windows.bat`）。
- **WSL 终端**：`~/sensor-coverage-studio/run.sh`（可带参数，见下文）。运行日志保存在项目的 `logs/` 目录。

## 操作

鼠标：

| 操作 | 作用 |
|---|---|
| 左键拖动空白处 | 旋转视角 |
| 中键 / 右键拖动 | 平移 |
| 滚轮 | 缩放 |
| 点击传感器 / 障碍物 | 选中（左侧列表与右侧属性面板同步） |
| 按住传感器 / 障碍物拖动 | 移动，覆盖图实时刷新 |
| 拖动时按住 Ctrl / Shift / Ctrl+Shift | 仅沿 x / 仅沿 y / 仅改高度 z |

键盘（先选中对象，鼠标位于 3D 视图内）：

| 按键 | 作用 |
|---|---|
| 方向键 | 移动 0.1 m（按住 Ctrl 为 0.5 m） |
| PageUp / PageDown | 升高 / 降低 |
| A / D，T / G | 偏航 ±5°（Shift 为 ±1°），俯仰 ±5° |
| Delete / Esc | 删除 / 取消选中 |
| Ctrl+Z / Ctrl+Y | 撤销 / 重做 |
| Ctrl+1 … Ctrl+4 | 俯视（正交）/ 等轴测 / 侧视 / 后视 |
| Ctrl+S / Ctrl+E / Ctrl+P | 保存场景 / 导出报告 / 保存视图图片 |
| F1 | 程序内操作说明 |

## 坐标与模型约定

- 车辆坐标系按 ISO 8855：x 向前，y 向左，z 向上，单位 m、°。偏航左转为正，俯仰抬头为正，横滚右倾为正；旋转矩阵 R = Rz(yaw)·Ry(−pitch)·Rx(roll)。传感器自身 x 轴为光轴 / 视轴。
- **覆盖判定**：对地面上每个网格，取该处目标（默认行人：0.5 m × 1.7 m，RCS 1 m²）的中心点，判断是否 ① 在传感器视场内 ② 在量程内 ③ 从传感器到该点的视线不被车身包围盒和启用的障碍物挡住。开启“宽松遮挡判断”后，目标中心 / 顶部 / 四侧任一点可见即算检测到。
- **相机**：针孔视锥，垂直视场角由图像长宽比决定。可设置“目标最少像素数”，按目标在图像上的宽或高所占比特数限制距离（0 = 不限制）。
- **激光雷达**：球楔视场。可按水平 / 垂直角分辨率估算落在目标上的点数，少于阈值即不可检测（0 = 不限制）。
- **毫米波雷达**：每个雷达可含多个波束（如远距窄波束 + 近距宽波束），各波束有自己的方位 / 俯仰视场与最大距离。距离按雷达方程对 RCS 缩放：R = R<sub>标称</sub> × (RCS / RCS<sub>标称</sub>)<sup>1/4</sup>，且不超过标称距离。属性面板会显示当前目标下各波束的有效距离。
- **遮挡**：安装点落在车身包围盒内部的传感器不做车身自遮挡（包围盒只是粗略外形，视为装在车身表面）。障碍物占地范围不计入覆盖统计。障碍物可设“对毫米波雷达透明”。
- **近场**：离车身包围盒 ≤ 近场距离（默认 3 m）的区域。**分区**：以车身中心为顶点的 8 个 45° 扇区。
- 预设型号参数为典型量级示例，请以实际数据手册为准。

## 场景文件（JSON）

```json
{
  "vehicle": {"origin": "rear_axle", "length": 4.8, "width": 1.9, "height": 1.45},
  "sensors": [
    {"name": "前向主雷达", "type": "radar",
     "pose": {"x": 3.72, "y": 0, "z": 0.6, "yaw": 0, "pitch": 0, "roll": 0},
     "range_min": 0.5, "rcs_ref": 10.0,
     "beams": [
       {"name": "远距", "az_center": 0, "az_fov": 20, "el_center": 0, "el_fov": 8, "range_max": 250},
       {"name": "近距", "az_center": 0, "az_fov": 90, "el_center": 0, "el_fov": 14, "range_max": 70}
     ]}
  ],
  "obstacles": [
    {"name": "卡车", "pose": {"x": 2.9, "y": 3.9, "yaw": 0}, "length": 12, "width": 2.5, "height": 4.0}
  ],
  "analysis": {"grid_res": 0.25, "x_min": -10, "x_max": 30, "y_min": -15, "y_max": 15, "target": "pedestrian"}
}
```

`type` 取 `camera` / `lidar` / `radar` / `ultrasonic`；相机用 `hfov`、`image_width`、`image_height`、`range_max`，其余类型用 `beams`。
未写的字段取默认值。完整示例见 `examples/demo_sedan.json`（或 `python -m app --demo 文件名.json` 导出）。

## 命令行批处理

```bash
cd ~/sensor-coverage-studio
.venv/bin/python -m app --demo examples/demo_sedan.json          # 导出示例场景
.venv/bin/python -m app --scene examples/demo_sedan.json --report out/ [--res 0.2] [--no-views]
.venv/bin/python -m app --scene 我的布局.json                    # 在界面中打开
```

`out/` 目录内容：

| 文件 | 内容 |
|---|---|
| `report.json` | 全部指标、分析设置、传感器位序（与位掩码对应） |
| `metrics_regions.csv` | 总体 / 近场 / 远场 / 8 分区的面积、覆盖率、冗余率 |
| `metrics_sensors.csv` | 每个传感器的位姿、视场面积、可检测面积、车身 / 障碍物遮挡 |
| `coverage_count.csv` | 覆盖该格的传感器数量矩阵（行 = y，列 = x，-1 = 车身或障碍物占地） |
| `coverage_type_count.csv` | 覆盖该格的传感器类型数量矩阵 |
| `coverage_sensor_bits.csv` | 位掩码矩阵，第 i 位 = `report.json` 中第 i 个传感器覆盖该格 |
| `top_view.png` / `near_view.png` / `iso_view.png` | 整个分析范围俯视图 / 车周 25 m 近场俯视图 / 等轴测图（带图例） |

CSV 为带 BOM 的 UTF-8，可直接用 Excel 打开。

## 性能

- **每个操作只重绘一帧**：点选、添加、拖动、改参数引起的所有图元变化先合并，再统一渲染（pyvista 默认每加一个图元就画一帧）。
- **只更新变化的部分**：添加 / 删除 / 撤销只动涉及的传感器或障碍物；拖动只是平移已有图元，不重建网格；点选只改颜色和不透明度。
- **覆盖图是一张贴图**：约 2 万个网格的颜色写在一张图片上，贴在一个平面上；新结果只改像素。
- **交互时自动降载**：旋转 / 平移 / 缩放相机时隐藏半透明视场体和名称标注，停止操作约 0.16 s 后恢复；拖动传感器时只保留它的视场体。
- 未启用深度剥离（它让每帧耗时翻倍），视场体只渲染正面。

实测（示例场景，WSLg + Mesa D3D12，窗口 1680×980）：点选传感器约 37 ms，添加约 70 ms，撤销约 25 ms，覆盖图更新约 15 ms，静止时单帧约 18 ms，相机操作时单帧约 10 ms。
可用 `tools/profile_ui.py` 重新测量。

- **毫米波雷达的多个波束**：属性面板里选中一个毫米波雷达后，波束表格下方有“添加波束 / 删除末尾波束”。添加会在表格末尾新增一个波束（参数复制自最后一个波束，可再修改），删除会去掉最后一个波束，至少保留一个。激光雷达和超声波只有一个波束，没有这两个按钮。

## 已知限制（WSLg 显示）

- WSLg 自己绘制窗口的标题栏，它用的字体没有汉字，中文标题会显示成方块（窗口内部的文字不受影响）。因此**窗口标题是英文**：主窗口为 `Sensor Coverage Studio`，帮助、打开 / 保存 / 导出等对话框同理。
- 新窗口（对话框）默认出现在屏幕左上角；帮助窗口已处理为居中到主窗口上。

## 测试

```bash
cd ~/sensor-coverage-studio
.venv/bin/python -m pytest tests -q     # 50 个单元测试：几何约定、视场、遮挡、RCS 缩放、指标一致性、渲染数据
bash tools/selftest.sh                  # 图形界面自检：启动、拖拽、键盘、撤销重做、增删对象、导出（窗口自动关闭）
```

## 目录结构

```
app/
  geometry.py     旋转与位姿、视场判定、射线–包围盒求交、视场网格生成
  model.py        车身 / 传感器 / 障碍物 / 分析设置的数据模型、预设、场景 JSON 读写
  evaluate.py     地面网格评估、指标计算
  render.py       3D 网格、覆盖图配色与图例、文字标注、离屏截图
  view3d.py       交互式 3D 视图：拾取、拖拽、键盘微调
  controller.py   场景状态、撤销重做、后台计算线程
  ui.py           主窗口与各面板、图形界面自检
  io_report.py    场景保存、报告 / 外参 / 覆盖网格导出
tests/            单元测试
tools/selftest.sh 图形界面自检脚本
tools/profile_ui.py 交互操作耗时剖析（各操作耗时与重绘次数）
```

## 局限

- 纯几何计算：不模拟天气、材质反射率、多径、目标遮挡目标等效应（雷达仅考虑 RCS 对距离的缩放）。
- 车身用单一包围盒，车顶传感器对近场的遮挡比真实车身更保守；需要更精细外形时可在 `geometry.py` 中扩展遮挡体。
- 评估只在地面网格的目标采样点上进行，不给出三维体积覆盖率。
- 分辨率越小越慢：示例场景 0.1 m 网格约 11.5 万格，单次计算约 0.2 s（0.25 m 网格约 0.02 s）。
