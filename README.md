# 传感器布局与盲区分析（Sensor Coverage Studio）

在车辆包围盒上摆放相机、激光雷达、毫米波雷达和超声波雷达，用鼠标拖动调整安装位置、放置障碍物，
实时计算每个传感器和整套方案的检测范围、车身盲区、冗余度和遮挡损失，并导出指标报告。
用于在方案设计阶段快速比较不同的传感器布置。

原生桌面程序（Python，PySide6 + VTK），运行在 WSL2 Ubuntu 22.04 中，窗口通过 WSLg 显示在 Windows 桌面上。

![俯视图：车身周围的覆盖情况](docs/screenshot_top.png)

## 作用

- **布置传感器**：输入车身长、宽、高，从预设库添加相机 / 激光雷达 / 毫米波雷达 / 超声波，填好视场、量程等参数；毫米波雷达支持多个波束。
- **看盲区**：地面上的彩色覆盖图实时显示哪些区域能检测到、哪些被车身或障碍物挡住。可按覆盖它的传感器数量（冗余度）、传感器类型、多个传感器的共同覆盖、单个传感器的盲区四种方式着色。
- **算指标**：自动给出总体、近场、远场、8 个方位分区以及每个传感器、每类传感器的覆盖率和盲区面积；检测目标可切换为行人、轿车、卡车或自定义尺寸。
- **摆障碍物**：放置轿车、卡车、护栏、行人等障碍物，模拟旁边有车挡住视线的情况，遮挡损失计入指标。
- **出报告**：保存场景文件；导出报告（JSON、可用 Excel 打开的 CSV、俯视和等轴测图片）和传感器外参（欧拉角、四元数、4×4 矩阵）。

## 部署

环境要求：Windows 10 / 11（WSL2，带 WSLg 图形支持）、WSL 里的 Ubuntu 22.04、Python 3.10。

在 WSL 的 Ubuntu 终端里执行：

```bash
# 1. 克隆项目
git clone https://github.com/byssZi/sensor-coverage-studio.git
cd sensor-coverage-studio

# 2. 安装系统依赖（python3-venv、Qt 在 X11 下需要的库）
sudo bash setup_system.sh

# 3. 创建虚拟环境并安装 Python 依赖（默认使用清华 PyPI 镜像）
bash setup_env.sh

# 4. 安装中文字体（3D 场景里的中文标注需要）
sudo apt install -y fonts-wqy-microhei
```

第 3 步最后打印 `ENV_OK …` 即安装成功。换 PyPI 镜像：`PIP_INDEX=https://pypi.org/simple bash setup_env.sh`；
使用已有的中文字体：`export SCS_FONT=/path/to/font.ttf`。

从 Windows 桌面启动：双击项目目录里的 `start_windows.bat`。其中的发行版名（`Ubuntu-22.04`）和路径
（`/home/czj/sensor-coverage-studio`）是写死的，请改成自己的，或者直接使用下面这行命令：

```bat
wsl.exe -d Ubuntu-22.04 -- bash /home/你的用户名/sensor-coverage-studio/run.sh
```

WSLg 的窗口标题栏字体不含中文，所以窗口标题是英文（Sensor Coverage Studio），窗口内的文字是中文。

## 使用

### 启动

```bash
bash run.sh                            # 打开界面，自带一个示例场景
bash run.sh --scene /路径/我的布局.json    # 打开已保存的场景
```

### 基本操作

1. **添加对象**：在左侧“传感器”或“障碍物”页签下点“添加 ▾”，从预设库选择。列表前的勾选框表示该对象是否参与计算。
2. **调整布局**：在 3D 场景中点击对象即可选中，按住拖动可移动；在右侧“属性”页填写安装位置、视场、量程等参数。
3. **查看覆盖**：用工具栏的“覆盖着色”切换四种着色方式；在右侧“分析”页设置网格分辨率、分析范围和检测目标，在“指标”页查看覆盖率、盲区面积等结果。
4. **保存与导出**：“保存 / 另存为…”保存场景（JSON），“导出报告…”输出报告文件，“导出传感器外参…”输出各传感器的位姿文件。

调整按键（方向键、A/D、T/G、Delete、Esc）需要先选中对象，并让鼠标位于 3D 视图内。

| 操作 | 作用 |
|---|---|
| 左键拖动空白处 / 中键或右键拖动 / 滚轮 | 旋转 / 平移 / 缩放视角 |
| 点击传感器或障碍物 | 选中，左侧列表和右侧属性页同步 |
| 按住传感器或障碍物拖动 | 移动；按住 Ctrl 只前后、Shift 只左右、Ctrl+Shift 只调传感器高度 |
| 方向键（按住 Ctrl） | 移动 0.1 m（0.5 m） |
| PageUp / PageDown | 升高 / 降低 0.1 m |
| A / D、T / G（按住 Shift） | 偏航、俯仰各 ±5°（按住 Shift 为 1°） |
| Delete / Esc | 删除 / 取消选中 |
| Ctrl+Z / Ctrl+Y | 撤销 / 重做 |
| Ctrl+1 … Ctrl+4 | 俯视 / 等轴测 / 侧视 / 后视 |
| Ctrl+S / Ctrl+E / Ctrl+P | 保存场景 / 导出报告 / 保存视图图片 |
| F1 | 程序内操作说明 |

### 命令行批处理

不开界面，直接对场景文件出报告：

```bash
.venv/bin/python -m app --demo 示例.json                  # 导出示例场景文件
.venv/bin/python -m app --scene 示例.json --report out/   # 评估并把报告写到 out/
```

`out/` 目录里有汇总数据 `report.json`、指标表 `metrics_regions.csv` 和 `metrics_sensors.csv`、覆盖数据 `coverage_*.csv`，
以及图片 `top_view.png`、`near_view.png`、`iso_view.png`。CSV 可直接用 Excel 打开。
