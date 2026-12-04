"""Desktop application window (PySide6): object lists, property editor, analysis settings, metrics, toolbars."""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
import traceback

from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from . import render
from .controller import Controller
from .evaluate import EvalResult, compute_metrics, effective_ranges
from .io_report import SCENE_FILTER, _rounded, export_report as write_report, load_scene, save_scene as write_scene, sensor_transforms
from .model import (OBSTACLE_PRESETS, SENSOR_PRESETS, TARGETS, TYPE_LABELS, Beam, Scene, Sensor, default_scene, make_obstacle,
                    make_sensor, validate_scene)
from .view3d import SceneView

APP_NAME = "传感器布局与盲区分析"
# WSLg draws the title bars of our windows itself, with a font that has no CJK glyphs (they show as boxes),
# while everything inside the windows is rendered by Qt. So window titles are ASCII; in-window text is Chinese.
APP_TITLE = "Sensor Coverage Studio"
Qt = QtCore.Qt

HELP_TEXT = """<h3>鼠标</h3>
<table cellspacing="4">
<tr><td>左键拖动空白处</td><td>旋转视角</td></tr>
<tr><td>中键 / 右键拖动</td><td>平移</td></tr>
<tr><td>滚轮</td><td>缩放</td></tr>
<tr><td>点击传感器或障碍物</td><td>选中（左侧列表和属性面板同步显示）</td></tr>
<tr><td>按住传感器或障碍物拖动</td><td>移动，覆盖图实时刷新</td></tr>
<tr><td>拖动时按住 Ctrl</td><td>仅沿车辆 x 方向移动</td></tr>
<tr><td>拖动时按住 Shift</td><td>仅沿车辆 y 方向移动</td></tr>
<tr><td>拖动时按住 Ctrl+Shift</td><td>仅改变传感器高度 z</td></tr>
</table>
<h3>键盘（需先选中一个对象，且鼠标位于 3D 视图内）</h3>
<table cellspacing="4">
<tr><td>方向键</td><td>移动 0.1 m（按住 Ctrl 为 0.5 m）</td></tr>
<tr><td>PageUp / PageDown</td><td>升高 / 降低 0.1 m</td></tr>
<tr><td>A / D</td><td>偏航角 ±5°（Shift 为 ±1°）</td></tr>
<tr><td>T / G</td><td>俯仰角 ±5°</td></tr>
<tr><td>Delete</td><td>删除选中对象</td></tr>
<tr><td>Esc</td><td>取消选中</td></tr>
<tr><td>Ctrl+Z / Ctrl+Y</td><td>撤销 / 重做</td></tr>
<tr><td>Ctrl+1 … Ctrl+4</td><td>俯视 / 等轴测 / 侧视 / 后视</td></tr>
<tr><td>Ctrl+S、Ctrl+E、Ctrl+P</td><td>保存场景、导出报告、保存视图图片</td></tr>
</table>
<h3>计算模型</h3>
<p>覆盖图在车辆周围的地面上逐格判断：站在该处的目标（默认行人）能否被传感器检测到，
即 <b>在视场内</b>、<b>在量程内</b> 且 <b>视线未被车身包围盒或障碍物遮挡</b>。</p>
<ul>
<li>相机：针孔视锥；可选按目标成像像素数限制距离。</li>
<li>激光雷达：方位 × 俯仰球楔；可选按目标上的点数限制距离。</li>
<li>毫米波雷达：支持多个波束；距离按 RCS 缩放 R = R<sub>标称</sub> × (RCS / RCS<sub>标称</sub>)<sup>1/4</sup>，不超过标称距离。</li>
<li>安装点位于车身包围盒内部的传感器不做车身自遮挡（视为装在车身表面）。</li>
</ul>"""


def _swatch(color: str) -> QtGui.QIcon:
    pix = QtGui.QPixmap(14, 14)
    pix.fill(QtGui.QColor(color))
    return QtGui.QIcon(pix)


def _bold(text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setStyleSheet("font-weight: bold; color: #3f3f46;")
    return label


def _form_layout(parent=None) -> QtWidgets.QFormLayout:
    layout = QtWidgets.QFormLayout(parent)
    layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
    layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return layout


# ============================================================================================
# Bound form widgets
# ============================================================================================
class Form:
    """Widgets bound to attributes of one object.

    Every edit goes through commit(): it records an undo step (repeats of the same field within about a
    second are merged) and then notifies the controller.
    """

    def __init__(self, controller: Controller, kind: str, obj_id: str, changed):
        self.c = controller
        self.kind = kind
        self.obj_id = obj_id
        self.changed = changed
        self.bindings = []  # (widget, getter, qt setter name)
        self.fields = {}  # label -> widget, so an input can be addressed by the name shown in the panel

    def target(self):
        scene = self.c.scene
        if self.kind == "analysis":
            return scene.analysis
        if self.kind == "vehicle":
            return scene.vehicle
        return scene.find(self.kind, self.obj_id)

    def commit(self, label: str, setter, value, coalesce: bool = True):
        obj = self.target()
        if obj is None:
            return
        self.c.begin_edit(f"{self.kind}:{self.obj_id}:{label}", coalesce=coalesce)
        setter(obj, value)
        self.changed()

    def refresh(self):
        obj = self.target()
        if obj is None:
            return
        for widget, getter, setter in self.bindings:
            widget.blockSignals(True)
            getattr(widget, setter)(getter(obj))
            widget.blockSignals(False)

    def _bind(self, widget, getter, setter: str, label: str):
        self.bindings.append((widget, getter, setter))
        self.fields[label] = widget
        return widget

    def spin(self, layout, label, getter, setter, decimals=2, step=0.1, lo=None, hi=None, suffix="", tooltip=""):
        box = QtWidgets.QDoubleSpinBox()
        box.setDecimals(decimals)
        box.setSingleStep(step)
        box.setKeyboardTracking(False)
        box.setRange(lo if lo is not None else -1e9, hi if hi is not None else 1e9)
        if suffix:
            box.setSuffix(suffix)
        if tooltip:
            box.setToolTip(tooltip)
        obj = self.target()
        box.setValue(float(getter(obj)) if obj is not None else 0.0)
        box.valueChanged.connect(lambda v, s=setter, l=label: self.commit(l, s, float(v)))
        layout.addRow(label, box)
        return self._bind(box, lambda o, g=getter: float(g(o)), "setValue", label)

    def ispin(self, layout, label, getter, setter, step=1, lo=0, hi=100000, tooltip=""):
        box = QtWidgets.QSpinBox()
        box.setSingleStep(step)
        box.setKeyboardTracking(False)
        box.setRange(lo, hi)
        if tooltip:
            box.setToolTip(tooltip)
        obj = self.target()
        box.setValue(int(getter(obj)) if obj is not None else 0)
        box.valueChanged.connect(lambda v, s=setter, l=label: self.commit(l, s, int(v)))
        layout.addRow(label, box)
        return self._bind(box, lambda o, g=getter: int(g(o)), "setValue", label)

    def check(self, layout, label, getter, setter, tooltip=""):
        box = QtWidgets.QCheckBox()
        if tooltip:
            box.setToolTip(tooltip)
        obj = self.target()
        box.setChecked(bool(getter(obj)) if obj is not None else False)
        box.toggled.connect(lambda v, s=setter, l=label: self.commit(l, s, bool(v), coalesce=False))
        layout.addRow(label, box)
        return self._bind(box, lambda o, g=getter: bool(g(o)), "setChecked", label)

    def text(self, layout, label, getter, setter):
        box = QtWidgets.QLineEdit()
        obj = self.target()
        box.setText(str(getter(obj)) if obj is not None else "")

        def edited():
            value = box.text().strip()
            if value and value != getter(self.target()):
                self.commit(label, setter, value, coalesce=False)

        box.editingFinished.connect(edited)
        layout.addRow(label, box)
        return self._bind(box, lambda o, g=getter: str(g(o)), "setText", label)

    def combo(self, layout, label, options, getter, setter):
        box = QtWidgets.QComboBox()
        for value, text in options:
            box.addItem(text, value)
        values = [v for v, _ in options]
        obj = self.target()
        current = getter(obj) if obj is not None else values[0]
        box.setCurrentIndex(max(0, values.index(current)))
        box.currentIndexChanged.connect(lambda _i, s=setter, l=label: self.commit(l, s, box.currentData(), coalesce=False))
        layout.addRow(label, box)
        return self._bind(box, lambda o, g=getter: max(0, values.index(g(o))), "setCurrentIndex", label)

    def color(self, layout, label, getter, setter, panel):
        box = QtWidgets.QPushButton()
        box.setObjectName("colorButton")

        def apply(hex_color):
            box.setText(hex_color)
            box.setStyleSheet(f"QPushButton#colorButton {{ background: {hex_color}; color: white; min-width: 90px; }}")

        obj = self.target()
        apply(str(getter(obj)) if obj is not None else "#000000")

        def pick():
            color = QtWidgets.QColorDialog.getColor(QtGui.QColor(box.text()), panel, "Select colour")
            if color.isValid():
                self.commit(label, setter, color.name(), coalesce=False)
                apply(color.name())

        box.clicked.connect(pick)
        layout.addRow(label, box)
        self.fields[label] = box
        return box


class BeamTable(QtWidgets.QTableWidget):
    """Editable table of the sensing lobes of a wedge-type sensor."""

    COLUMNS = ("名称", "水平中心 °", "水平视场 °", "垂直中心 °", "垂直视场 °", "最大距离 m")
    FIELDS = ("name", "az_center", "az_fov", "el_center", "el_fov", "range_max")

    def __init__(self, form: Form, panel):
        super().__init__(max(1, len(form.target().beams)), len(self.COLUMNS))
        self.form, self.panel = form, panel
        self.setHorizontalHeaderLabels(self.COLUMNS)
        self.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.verticalHeader().setVisible(False)
        self.setMinimumHeight(28 * (len(form.target().beams) + 1) + 8)
        self.fill()
        self.itemChanged.connect(self._on_changed)

    def fill(self):
        sensor = self.form.target()
        if sensor is None:
            return
        self.blockSignals(True)
        for row, beam in enumerate(sensor.beams):
            for col, field in enumerate(self.FIELDS):
                value = getattr(beam, field)
                self.setItem(row, col, QtWidgets.QTableWidgetItem(str(value) if col == 0 else f"{float(value):g}"))
        self.blockSignals(False)

    def _on_changed(self, item):
        sensor = self.form.target()
        if sensor is None or item.row() >= len(sensor.beams):
            return
        field = self.FIELDS[item.column()]
        value = item.text().strip()
        if field != "name":
            try:
                value = float(value)
            except ValueError:
                self.panel.message(f"请输入数字：{self.COLUMNS[item.column()]}")
                self.fill()
                return
        row = item.row()
        self.form.commit(f"beam{row}.{field}", lambda s, v: setattr(s.beams[row], field, v), value)
        self.panel.refresh_info()


# ============================================================================================
# Panels
# ============================================================================================
class ObjectListPanel(QtWidgets.QWidget):
    addRequested = QtCore.Signal(int)
    deleteRequested = QtCore.Signal()
    duplicateRequested = QtCore.Signal()
    selectionIdsChanged = QtCore.Signal(list)

    def __init__(self, kind: str, presets, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.presets = presets
        self.list = QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setSpacing(2)

        add_btn = QtWidgets.QToolButton()
        add_btn.setText("添加 ▾")
        add_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        add_btn.setMinimumHeight(28)
        menu = QtWidgets.QMenu(add_btn)
        last_type = None
        for index, preset in enumerate(presets):
            if kind == "sensor" and preset["type"] != last_type:
                menu.addSection(TYPE_LABELS[preset["type"]])
                last_type = preset["type"]
            menu.addAction(preset["label"], lambda _=False, i=index: self.addRequested.emit(i))
        add_btn.setMenu(menu)
        del_btn = QtWidgets.QPushButton("删除")
        del_btn.setMinimumHeight(28)
        del_btn.clicked.connect(self.deleteRequested)
        dup_btn = QtWidgets.QPushButton("复制")
        dup_btn.setMinimumHeight(28)
        dup_btn.setVisible(kind == "sensor")
        dup_btn.clicked.connect(self.duplicateRequested)
        hint = QtWidgets.QLabel("勾选 = 参与计算并显示\n多选传感器可查看“共同覆盖”")
        hint.setStyleSheet("color: #71717a;")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.list, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(add_btn)
        row.addWidget(del_btn)
        row.addWidget(dup_btn)
        layout.addLayout(row)
        layout.addWidget(hint)

        self.list.itemChanged.connect(self._on_item_changed)
        self.list.itemSelectionChanged.connect(lambda: self.selectionIdsChanged.emit(self.selected_ids()))
        delete_key = QtGui.QShortcut(QtGui.QKeySequence("Delete"), self.list)
        delete_key.activated.connect(self.deleteRequested)

    def _items(self, scene: Scene):
        return scene.sensors if self.kind == "sensor" else scene.obstacles

    def _describe(self, obj) -> str:
        if self.kind == "sensor":
            return TYPE_LABELS[obj.type]
        return f"{obj.length:g}×{obj.width:g}×{obj.height:g} m"

    def populate(self, scene: Scene, selected_ids):
        self.list.blockSignals(True)
        self.list.clear()
        for obj in self._items(scene):
            item = QtWidgets.QListWidgetItem(f"{obj.name}  ·  {self._describe(obj)}")
            item.setIcon(_swatch(obj.color))
            item.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if obj.enabled else Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, obj.id)
            self.list.addItem(item)
            item.setSelected(obj.id in selected_ids)
        self.list.blockSignals(False)

    def update_item(self, scene: Scene, obj_id: str):
        obj = scene.find(self.kind, obj_id)
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == obj_id:
                if obj is None:
                    return
                self.list.blockSignals(True)
                item.setText(f"{obj.name}  ·  {self._describe(obj)}")
                item.setIcon(_swatch(obj.color))
                item.setCheckState(Qt.CheckState.Checked if obj.enabled else Qt.CheckState.Unchecked)
                self.list.blockSignals(False)
                return

    def selected_ids(self):
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.list.selectedItems()]

    def set_selected_ids(self, ids):
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            self.list.item(i).setSelected(self.list.item(i).data(Qt.ItemDataRole.UserRole) in ids)
        self.list.blockSignals(False)

    def _on_item_changed(self, item):
        self.window().set_object_enabled(self.kind, item.data(Qt.ItemDataRole.UserRole),
                                         item.checkState() == Qt.CheckState.Checked)


class PropertyPanel(QtWidgets.QWidget):
    """Right-hand tab: properties of the selection (vehicle when nothing is selected)."""

    def __init__(self, controller: Controller, parent=None):
        super().__init__(parent)
        self.c = controller
        self.form: Form | None = None
        self._result: EvalResult | None = None
        self._range_label = None
        self._metric_label = None
        self._vfov_label = None
        self._info_sensor_id = None

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.body = QtWidgets.QWidget()
        self.layout = QtWidgets.QVBoxLayout(self.body)
        self.layout.setContentsMargins(8, 8, 8, 8)
        self.layout.setSpacing(8)
        self.scroll.setWidget(self.body)
        outer.addWidget(self.scroll)

    def message(self, text: str):
        self.window().status(text)

    def _section(self, title: str) -> QtWidgets.QFormLayout:
        box = QtWidgets.QGroupBox(title)
        self.layout.addWidget(box)
        return _form_layout(box)

    def _label(self, text: str = "") -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text)
        label.setWordWrap(True)
        self.layout.addWidget(label)
        return label

    def _clear(self):
        """Remove everything from the panel; widgets disappear at once and are deleted with the next event loop turn."""
        while self.layout.count():
            item = self.layout.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
            elif item.layout() is not None:
                self._delete_layout(item.layout())
        self._range_label = self._metric_label = self._vfov_label = None

    @classmethod
    def _delete_layout(cls, layout):
        """Delete a nested layout together with its widgets (takeAt() hands the ownership over to us).

        Forgetting this left the radar's beam buttons on the panel, on top of whatever was shown next.
        """
        while layout.count():
            item = layout.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
            elif item.layout() is not None:
                cls._delete_layout(item.layout())
        layout.deleteLater()

    def rebuild(self, scene: Scene, selection):
        self._clear()
        kind, obj_id = selection
        self.form = Form(self.c, kind or "vehicle", obj_id or "", self._changed)
        if kind == "sensor":
            self._build_sensor(scene.find("sensor", obj_id))
        elif kind == "obstacle":
            self._build_obstacle(scene.find("obstacle", obj_id))
        else:
            self._build_vehicle(scene.vehicle)
        self.layout.addStretch(1)
        self.refresh_info()

    def _changed(self):
        self._update_vfov()
        self.c.touch(structural=False, kind=self.form.kind, obj_id=self.form.obj_id)

    def _update_vfov(self):
        """The vertical field of view follows the horizontal one and the image size, so keep the hint current."""
        sensor = self.form.target() if self.form is not None else None
        if self._vfov_label is not None and isinstance(sensor, Sensor):
            self._vfov_label.setText(f"垂直视场角由图像长宽比决定：{sensor.vfov():.1f}°")

    def _build_vehicle(self, vehicle):
        self._label("<b>车身包围盒</b>　点击左侧列表或 3D 场景中的传感器 / 障碍物可编辑其属性。")
        f = self._section("尺寸与坐标原点")
        self.form.combo(f, "坐标原点", (("rear_axle", "后轴中心 (x = 0)"), ("center", "车身几何中心 (x = 0)")),
                        lambda v: v.origin, lambda v, x: setattr(v, "origin", x))
        self.form.spin(f, "车长", lambda v: v.length, lambda v, x: setattr(v, "length", x), 2, 0.1, 0.5, 30.0, " m")
        self.form.spin(f, "车宽", lambda v: v.width, lambda v, x: setattr(v, "width", x), 2, 0.1, 0.5, 6.0, " m")
        self.form.spin(f, "车高", lambda v: v.height, lambda v, x: setattr(v, "height", x), 2, 0.1, 0.5, 6.0, " m")
        self.form.spin(f, "后悬（车尾到后轴）", lambda v: v.rear_overhang, lambda v, x: setattr(v, "rear_overhang", x), 2, 0.1, 0.0, 10.0, " m",
                       "仅用于绘制车轮位置")
        self.form.spin(f, "前悬", lambda v: v.front_overhang, lambda v, x: setattr(v, "front_overhang", x), 2, 0.1, 0.0, 10.0, " m",
                       "仅用于绘制车轮位置")
        self._label("车身包围盒是所有传感器的遮挡体；传感器坐标均相对所选原点（x 向前，y 向左，z 向上）。")

    def _build_obstacle(self, obstacle):
        if obstacle is None:
            return
        f = self._section("障碍物")
        self.form.text(f, "名称", lambda o: o.name, lambda o, x: setattr(o, "name", x))
        self.form.check(f, "启用", lambda o: o.enabled, lambda o, x: setattr(o, "enabled", x))
        self.form.color(f, "颜色", lambda o: o.color, lambda o, x: setattr(o, "color", x), self)
        p = self._section("位置与尺寸")
        self.form.spin(p, "x", lambda o: o.pose.x, lambda o, x: setattr(o.pose, "x", x), 2, 0.1, suffix=" m")
        self.form.spin(p, "y", lambda o: o.pose.y, lambda o, x: setattr(o.pose, "y", x), 2, 0.1, suffix=" m")
        self.form.spin(p, "偏航角", lambda o: o.pose.yaw, lambda o, x: setattr(o.pose, "yaw", x), 1, 5.0, -180.0, 180.0, " °")
        self.form.spin(p, "长（沿自身 x）", lambda o: o.length, lambda o, x: setattr(o, "length", x), 2, 0.1, 0.05, 100.0, " m")
        self.form.spin(p, "宽", lambda o: o.width, lambda o, x: setattr(o, "width", x), 2, 0.1, 0.05, 100.0, " m")
        self.form.spin(p, "高", lambda o: o.height, lambda o, x: setattr(o, "height", x), 2, 0.1, 0.05, 50.0, " m")
        self.form.check(p, "对毫米波雷达透明", lambda o: o.radar_transparent, lambda o, x: setattr(o, "radar_transparent", x),
                        "雷达波可穿透的薄的非金属物体（如塑料隔离墩、灌木）；对相机和激光雷达仍然遮挡")
        self._label("障碍物会遮挡所有传感器的视线，其占地范围不计入覆盖统计。")

    def _build_sensor(self, sensor):
        if sensor is None:
            return
        g = self._section(f"传感器 · {TYPE_LABELS[sensor.type]}")
        self.form.text(g, "名称", lambda s: s.name, lambda s, x: setattr(s, "name", x))
        self.form.check(g, "启用", lambda s: s.enabled, lambda s, x: setattr(s, "enabled", x))
        self.form.color(g, "颜色", lambda s: s.color, lambda s, x: setattr(s, "color", x), self)

        p = self._section("安装位置与姿态")
        self.form.spin(p, "x（前）", lambda s: s.pose.x, lambda s, x: setattr(s.pose, "x", x), 2, 0.05, suffix=" m")
        self.form.spin(p, "y（左）", lambda s: s.pose.y, lambda s, x: setattr(s.pose, "y", x), 2, 0.05, suffix=" m")
        self.form.spin(p, "z（上）", lambda s: s.pose.z, lambda s, x: setattr(s.pose, "z", x), 2, 0.05, 0.0, suffix=" m")
        self.form.spin(p, "偏航角 yaw", lambda s: s.pose.yaw, lambda s, x: setattr(s.pose, "yaw", x), 1, 5.0, -180.0, 180.0, " °", "左转为正")
        self.form.spin(p, "俯仰角 pitch", lambda s: s.pose.pitch, lambda s, x: setattr(s.pose, "pitch", x), 1, 1.0, -90.0, 90.0, " °", "抬头为正")
        self.form.spin(p, "横滚角 roll", lambda s: s.pose.roll, lambda s, x: setattr(s.pose, "roll", x), 1, 1.0, -180.0, 180.0, " °", "右倾为正")

        t = self._section("视场与量程")
        self.form.spin(t, "最小距离", lambda s: s.range_min, lambda s, x: setattr(s, "range_min", x), 2, 0.1, 0.0, suffix=" m",
                       tooltip="小于该距离的目标不可见（近距离盲区）")
        if sensor.type == "camera":
            self.form.spin(t, "水平视场角", lambda s: s.hfov, lambda s, x: setattr(s, "hfov", x), 1, 1.0, 1.0, 179.9, " °")
            self.form.ispin(t, "图像宽（像素）", lambda s: s.image_width, lambda s, x: setattr(s, "image_width", x), 160, 16, 50000)
            self.form.ispin(t, "图像高（像素）", lambda s: s.image_height, lambda s, x: setattr(s, "image_height", x), 120, 16, 50000)
            self.form.spin(t, "最大距离", lambda s: s.range_max, lambda s, x: setattr(s, "range_max", x), 1, 5.0, 0.1, 10000.0, " m")
            self.form.ispin(t, "目标最少像素数", lambda s: int(s.min_pixels), lambda s, x: setattr(s, "min_pixels", x), 1, 0, 1000000,
                            "目标在图像上的宽或高少于该像素数时视为不可检测；0 = 不限制")
            self._vfov_label = self._label(f"垂直视场角由图像长宽比决定：{sensor.vfov():.1f}°")
        else:
            self.layout.addWidget(_bold("波束（球楔：方位 × 俯仰）"))
            self.layout.addWidget(BeamTable(self.form, self))
            if sensor.type == "radar":
                self._label("毫米波雷达可以有多个波束，例如一个远距窄波束加一个近距宽波束；每个波束有独立的"
                            "方位 / 俯仰视场和最大距离。激光雷达和超声波只有一个波束，不能增减。")
                row = QtWidgets.QHBoxLayout()
                add = QtWidgets.QPushButton("添加波束")
                add.setToolTip("在表格末尾新增一个波束，参数复制自最后一个波束，可再修改")
                add.clicked.connect(lambda: self._change_beams("add"))
                remove = QtWidgets.QPushButton("删除末尾波束")
                remove.setToolTip("删除表格中最后一个波束（至少保留一个）")
                remove.setEnabled(len(sensor.beams) > 1)
                remove.clicked.connect(lambda: self._change_beams("remove"))
                row.addWidget(add)
                row.addWidget(remove)
                self.layout.addLayout(row)
                r = self._section("毫米波雷达参数")
                self.form.spin(r, "标称 RCS", lambda s: s.rcs_ref, lambda s, x: setattr(s, "rcs_ref", x), 1, 1.0, 0.01, suffix=" m²",
                               tooltip="各波束最大距离所对应的目标雷达截面积；对其它目标按 (RCS / 标称 RCS)^0.25 缩放")
            if sensor.type == "lidar":
                r = self._section("激光雷达点密度")
                self.form.spin(r, "水平角分辨率", lambda s: s.h_res, lambda s, x: setattr(s, "h_res", x), 2, 0.1, 0.001, suffix=" °")
                self.form.spin(r, "垂直角分辨率", lambda s: s.v_res, lambda s, x: setattr(s, "v_res", x), 2, 0.1, 0.001, suffix=" °")
                self.form.ispin(r, "目标上最少点数", lambda s: int(s.min_points), lambda s, x: setattr(s, "min_points", x), 1, 0, 100000,
                                "目标上的点数少于该值时视为不可检测；0 = 不限制")

        self._range_label = self._label()
        self._metric_label = self._label()
        self._info_sensor_id = sensor.id

    def _change_beams(self, action: str):
        """Add a beam (a copy of the last one) to a radar, or remove its last beam; one beam always remains."""
        sensor = self.form.target()
        if not isinstance(sensor, Sensor) or sensor.type != "radar":
            return
        self.c.begin_edit(f"beams:{sensor.id}:{time.perf_counter()}")
        if action == "add":
            last = sensor.beams[-1] if sensor.beams else Beam(range_max=100.0)
            sensor.beams.append(dataclasses.replace(last, name=f"波束{len(sensor.beams) + 1}"))
        elif len(sensor.beams) > 1:
            sensor.beams.pop()
        self.rebuild(self.c.scene, ("sensor", sensor.id))
        self._changed()

    def refresh(self):
        if self.form is not None:
            self.form.refresh()

    def refresh_info(self, result: EvalResult | None = None):
        if result is not None:
            self._result = result
        if self._info_sensor_id is None:
            return
        scene = self.c.scene
        sensor = scene.find("sensor", self._info_sensor_id)
        if sensor is None:
            return
        target = scene.analysis.get_target()
        if self._range_label is not None:
            parts = []
            for name, r_eff, r_geo in effective_ranges(sensor, target):
                parts.append(f"{name} {r_eff:.1f} m" + (f"（标称 {r_geo:.0f} m）" if abs(r_eff - r_geo) > 0.05 else ""))
            self._range_label.setText(f"<b>对当前目标（{target.label if target else '几何点'}）的有效距离：</b><br>" + "<br>".join(parts))
        res = self._result
        index = res.sensor_index(self._info_sensor_id) if res is not None else -1
        if self._metric_label is None:
            return
        if index < 0:
            self._metric_label.setText("<b>该传感器的指标</b><br>传感器已禁用或不参与计算。")
            return
        area = res.grid.res ** 2
        fov = int((res.in_fov[index] & res.valid).sum()) * area
        det = int((res.det[index] & res.valid).sum()) * area
        veh = int((res.vehicle_blocked[index] & res.valid).sum()) * area
        obs = int((res.obstacle_blocked[index] & res.valid).sum()) * area
        self._metric_label.setText(
            f"<b>该传感器的指标</b>（网格 {res.grid.res:g} m）<br>"
            f"视场内面积 {fov:.1f} m² 　可检测 {det:.1f} m²<br>"
            f"被车身遮挡 {veh:.1f} m² 　被障碍物遮挡 {obs:.1f} m²<br>"
            f"遮挡比例 {100.0 * (fov - det) / fov if fov else 0.0:.1f}%"
        )


class AnalysisPanel(QtWidgets.QWidget):
    """Right-hand tab: analysis grid, detection target and near-field definition."""

    def __init__(self, controller: Controller, parent=None):
        super().__init__(parent)
        self.c = controller
        self.form = Form(controller, "analysis", "", self._changed)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        body = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(8)

        def section(title):
            box = QtWidgets.QGroupBox(title)
            col.addWidget(box)
            return _form_layout(box)

        grid = section("计算网格")
        self.form.spin(grid, "网格分辨率", lambda a: a.grid_res, lambda a, x: setattr(a, "grid_res", x), 2, 0.05, 0.02, 2.0, " m",
                       "越小越精细也越慢；编辑结束后按此分辨率计算")
        self.form.spin(grid, "拖拽预览分辨率", lambda a: a.preview_res, lambda a, x: setattr(a, "preview_res", x), 2, 0.25, 0.05, 5.0, " m",
                       "拖拽过程中按此粗分辨率实时预览")
        area = section("分析范围（车辆坐标系，m）")
        self.form.spin(area, "x 最小（后）", lambda a: a.x_min, lambda a, x: setattr(a, "x_min", x), 1, 1.0, -500.0, suffix=" m")
        self.form.spin(area, "x 最大（前）", lambda a: a.x_max, lambda a, x: setattr(a, "x_max", x), 1, 1.0, None, 1000.0, suffix=" m")
        self.form.spin(area, "y 最小（右）", lambda a: a.y_min, lambda a, x: setattr(a, "y_min", x), 1, 1.0, -500.0, suffix=" m")
        self.form.spin(area, "y 最大（左）", lambda a: a.y_max, lambda a, x: setattr(a, "y_max", x), 1, 1.0, None, 1000.0, suffix=" m")
        target = section("检测目标")
        self.form.combo(target, "目标类型", tuple((k, t.label) for k, t in TARGETS.items()), lambda a: a.target, lambda a, x: setattr(a, "target", x))
        self.form.spin(target, "自定义宽", lambda a: a.custom_width, lambda a, x: setattr(a, "custom_width", x), 2, 0.1, 0.0, 50.0, " m")
        self.form.spin(target, "自定义高", lambda a: a.custom_height, lambda a, x: setattr(a, "custom_height", x), 2, 0.1, 0.0, 50.0, " m")
        self.form.spin(target, "自定义 RCS", lambda a: a.custom_rcs, lambda a, x: setattr(a, "custom_rcs", x), 2, 0.5, 0.0, suffix=" m²")
        self.form.check(target, "宽松遮挡判断", lambda a: a.multi_sample, lambda a, x: setattr(a, "multi_sample", x),
                        "关闭：仅判断目标中心点可见；开启：目标中心 / 顶部 / 四侧任一点可见即算检测到")
        self.form.spin(target, "几何点高度", lambda a: a.point_height, lambda a, x: setattr(a, "point_height", x), 2, 0.1, 0.0, 50.0, " m",
                       "目标为“几何点”时采样点离地高度")
        near = section("近场")
        self.form.spin(near, "近场距离", lambda a: a.near_field_dist, lambda a, x: setattr(a, "near_field_dist", x), 1, 0.5, 0.0, 50.0, " m",
                       "离车身包围盒该距离以内的区域统计为“近场”")
        col.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll)

    def _changed(self):
        self.c.touch(structural=False, kind="analysis", obj_id="")


class MetricsPanel(QtWidgets.QWidget):
    """Right-hand tab: coverage numbers of the latest evaluation."""

    def __init__(self, controller: Controller, parent=None):
        super().__init__(parent)
        self.c = controller
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.summary = QtWidgets.QLabel("等待计算…")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.setStyleSheet("background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 6px;")
        layout.addWidget(self.summary)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        body = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        self.regions = self._table(col, "分区指标", ("区域", "总面积 m²", "覆盖 m²", "盲区 m²", "覆盖率 %", "冗余 %"))
        self.sensors = self._table(col, "各传感器", ("传感器", "类型", "视场 m²", "可检测 m²", "车身遮挡 m²", "障碍遮挡 m²", "遮挡 %"))
        self.types = self._table(col, "各类型传感器单独覆盖", ("类型", "数量", "覆盖率 %", "冗余覆盖 %"))
        col.addStretch(1)
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)

    @staticmethod
    def _table(col, title, headers):
        col.addWidget(_bold(title))
        table = QtWidgets.QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        col.addWidget(table)
        return table

    @staticmethod
    def _fill(table, rows):
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                table.setItem(r, c, QtWidgets.QTableWidgetItem(str(value)))

    @staticmethod
    def _row(block):
        return [f"{block['area_total']:.1f}", f"{block['area_covered']:.1f}", f"{block['area_blind']:.1f}",
                f"{block['coverage_pct']:.1f}", f"{block['redundant_pct']:.1f}"]

    def show_metrics(self, metrics: dict, preview: bool):
        o, n, f, r = metrics["overall"], metrics["near_field"], metrics["far_field"], metrics["redundancy"]
        tag = " <span style='color:#b45309'>[拖拽预览：粗网格]</span>" if preview else ""
        self.summary.setText(
            f"<b>总体</b>{tag}　目标：{metrics['target']}<br>"
            f"覆盖 <b>{o['coverage_pct']:.1f}%</b>　盲区 <b>{o['area_blind']:.1f}</b> m² / {o['area_total']:.1f} m²　"
            f"≥2 传感器冗余 {r['pct_ge2']:.1f}%　≥2 种类型 {r['pct_two_types']:.1f}%<br>"
            f"近场覆盖 <b>{n['coverage_pct']:.1f}%</b>（盲区 {n['area_blind']:.1f} m²）　"
            f"远场覆盖 {f['coverage_pct']:.1f}%（盲区 {f['area_blind']:.1f} m²）　"
            f"障碍物致 {metrics['obstacles']['area_lost']:.1f} m² 失去覆盖"
        )
        self._fill(self.regions, [["总体"] + self._row(o), ["近场"] + self._row(n), ["远场"] + self._row(f)]
                   + [[rg["name"]] + self._row(rg) for rg in metrics["regions"]])
        self._fill(self.sensors, [[s["name"], s["type_label"], f"{s['fov_area']:.1f}", f"{s['detected_area']:.1f}",
                                   f"{s['vehicle_occluded_area']:.1f}", f"{s['obstacle_occluded_area']:.1f}", f"{s['occluded_pct']:.1f}"]
                                  for s in metrics["sensors"]])
        self._fill(self.types, [[t["label"], t["sensors"], f"{t['coverage_pct']:.1f}", f"{t['redundant_pct']:.1f}"]
                                for t in metrics["by_type"].values()])


class LegendBar(QtWidgets.QWidget):
    """Colour legend of the current coverage overlay mode (a row of swatches under the 3D view)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.row = QtWidgets.QHBoxLayout(self)
        self.row.setContentsMargins(10, 4, 10, 4)
        self.row.setSpacing(6)
        title = QtWidgets.QLabel("覆盖图图例：")
        title.setStyleSheet("color: #52525b;")
        self.row.addWidget(title)

    def set_entries(self, entries):
        while self.row.count() > 1:
            item = self.row.takeAt(1)
            if item.widget() is not None:
                item.widget().deleteLater()
        for text, color in entries:
            if color is not None:
                swatch = QtWidgets.QFrame()
                swatch.setFixedSize(14, 14)
                swatch.setStyleSheet(f"background: {render.rgb_to_hex(color)}; border: 1px solid #52525b; border-radius: 2px;")
                self.row.addWidget(swatch)
            self.row.addWidget(QtWidgets.QLabel(text))
            self.row.addSpacing(14)
        self.row.addStretch(1)


# ============================================================================================
# Main window
# ============================================================================================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, scene: Scene):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1680, 980)
        self._file_path: str | None = None
        self._syncing_selection = False
        self.last_result: EvalResult | None = None
        self.last_is_preview = False
        self.result_counter = 0

        self.controller = Controller(scene, self)
        self.view = SceneView()
        self.legend = LegendBar()
        self.legend.set_entries(render.LEGENDS["redundancy"])
        central = QtWidgets.QWidget()
        central_layout = QtWidgets.QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.view, 1)
        central_layout.addWidget(self.legend)
        self.setCentralWidget(central)

        self.sensor_panel = ObjectListPanel("sensor", SENSOR_PRESETS)
        self.obstacle_panel = ObjectListPanel("obstacle", OBSTACLE_PRESETS)
        objects = QtWidgets.QTabWidget()
        objects.addTab(self.sensor_panel, "传感器")
        objects.addTab(self.obstacle_panel, "障碍物")
        left = QtWidgets.QDockWidget("对象", self)
        left.setWidget(objects)
        left.setMinimumWidth(260)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, left)

        self.props = PropertyPanel(self.controller)
        self.analysis_panel = AnalysisPanel(self.controller)
        self.metrics_panel = MetricsPanel(self.controller)
        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self.props, "属性")
        tabs.addTab(self.analysis_panel, "分析")
        tabs.addTab(self.metrics_panel, "指标")
        right = QtWidgets.QDockWidget("属性 / 分析 / 指标", self)
        right.setWidget(tabs)
        right.setMinimumWidth(340)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, right)

        bar = self.statusBar()
        self.warn_label = QtWidgets.QLabel()
        self.warn_label.setStyleSheet("color: #b45309;")
        bar.addPermanentWidget(self.warn_label)
        self.cursor_label = QtWidgets.QLabel(" ")
        bar.addPermanentWidget(self.cursor_label)
        self.compute_label = QtWidgets.QLabel(" ")
        bar.addPermanentWidget(self.compute_label)
        bar.showMessage("左键拖动旋转视角 · 滚轮缩放 · 点击或拖动传感器/障碍物进行编辑 · F1 查看操作说明")

        self._settings = QtCore.QSettings("SensorCoverageStudio", "SensorCoverageStudio")
        self._build_actions()
        self._build_toolbar()
        self._build_menu()
        self._wire()
        self.view.set_scene(scene)
        self.sync_structural()
        self.update_undo_actions()
        self.controller.schedule()

    # ------------------------------------------------------------------ menus and toolbar
    def _act(self, text, slot, shortcut=None, checkable=False):
        action = QtGui.QAction(text, self)
        if shortcut:
            action.setShortcut(QtGui.QKeySequence(shortcut))
            action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        if checkable:
            action.setCheckable(True)
        action.triggered.connect(slot)
        self.addAction(action)
        return action

    def _toggle(self, text, slot, checked=True):
        action = self._act(text, slot, None, True)
        action.triggered.disconnect(slot)
        action.setChecked(checked)  # before connecting: the view has no scene yet during start-up
        action.toggled.connect(slot)
        return action

    def _build_actions(self):
        self.act_new = self._act("新建示例布局", self.new_scene, "Ctrl+N")
        self.act_open = self._act("打开…", self.open_scene, "Ctrl+O")
        self.act_save = self._act("保存", self.save_scene, "Ctrl+S")
        self.act_save_as = self._act("另存为…", self.save_scene_as, "Ctrl+Shift+S")
        self.act_undo = self._act("撤销", self.undo, "Ctrl+Z")
        self.act_redo = self._act("重做", self.redo, "Ctrl+Y")
        self.act_view_top = self._act("俯视", lambda: self.view.apply_view("top"), "Ctrl+1")
        self.act_view_iso = self._act("等轴测", lambda: self.view.apply_view("iso"), "Ctrl+2")
        self.act_view_side = self._act("侧视", lambda: self.view.apply_view("side"), "Ctrl+3")
        self.act_view_rear = self._act("后视", lambda: self.view.apply_view("rear"), "Ctrl+4")
        self.act_fov = self._toggle("显示传感器视场体", lambda checked: self.view.set_fov_visible(checked))
        self.act_coverage = self._toggle("显示覆盖图", lambda checked: self.view.set_coverage_options(show=checked))
        self.act_labels = self._toggle("显示名称标签", lambda checked: self.view.set_labels_visible(checked))
        self.act_report = self._act("导出报告…", self.export_report, "Ctrl+E")
        self.act_transforms = self._act("导出传感器外参…", self.export_transforms)
        self.act_snapshot = self._act("保存当前视图为图片…", self.save_snapshot, "Ctrl+P")
        self.act_help = self._act("操作说明", self.show_help, "F1")

    def _build_toolbar(self):
        bar = self.addToolBar("主工具栏")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        for action in (self.act_new, self.act_open, self.act_save, self.act_save_as):
            bar.addAction(action)
        bar.addSeparator()
        bar.addAction(self.act_undo)
        bar.addAction(self.act_redo)
        bar.addSeparator()
        for action in (self.act_view_top, self.act_view_iso, self.act_view_side, self.act_view_rear):
            bar.addAction(action)
        bar.addSeparator()
        for action in (self.act_fov, self.act_coverage, self.act_labels):
            bar.addAction(action)
        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel(" 覆盖着色： "))
        self.mode_box = QtWidgets.QComboBox()
        for key, label in render.COVERAGE_MODES:
            self.mode_box.addItem(label, key)
        self.mode_box.currentIndexChanged.connect(lambda _i: self.set_coverage_mode(self.mode_box.currentData()))
        bar.addWidget(self.mode_box)
        bar.addSeparator()
        for action in (self.act_report, self.act_transforms, self.act_snapshot, self.act_help):
            bar.addAction(action)

    def _build_menu(self):
        m_file = self.menuBar().addMenu("文件(&F)")
        for action in (self.act_new, self.act_open, self.act_save, self.act_save_as):
            m_file.addAction(action)
        m_file.addSeparator()
        m_file.addAction(self.act_report)
        m_file.addAction(self.act_transforms)
        m_file.addAction(self.act_snapshot)
        m_file.addSeparator()
        m_file.addAction(self._act("退出", self.close, "Ctrl+Q"))
        m_edit = self.menuBar().addMenu("编辑(&E)")
        m_edit.addAction(self.act_undo)
        m_edit.addAction(self.act_redo)
        m_view = self.menuBar().addMenu("视图(&V)")
        for action in (self.act_view_top, self.act_view_iso, self.act_view_side, self.act_view_rear,
                       self.act_fov, self.act_coverage, self.act_labels):
            m_view.addAction(action)
        self.menuBar().addMenu("帮助(&H)").addAction(self.act_help)

    # ------------------------------------------------------------------ wiring
    def _wire(self):
        c, v = self.controller, self.view
        v.selectionChanged.connect(c.set_selection)
        c.selectionChanged.connect(self.on_selection_changed)
        v.editBeginning.connect(self.on_edit_beginning)
        v.objectMoved.connect(lambda _k, _i: c.schedule(preview=True))
        v.editCommitted.connect(self.on_edit_committed)
        v.deleteRequested.connect(c.delete_object)
        v.cursorMoved.connect(lambda x, y: self.cursor_label.setText(f"x = {x:.2f} m　y = {y:.2f} m"))
        c.sceneChanged.connect(self.on_scene_changed)
        c.resultReady.connect(self.on_result)
        c.historyChanged.connect(self.update_undo_actions)
        c.statusMessage.connect(lambda text, ms: self.statusBar().showMessage(text, ms))
        self.sensor_panel.addRequested.connect(self.add_sensor)
        self.sensor_panel.deleteRequested.connect(lambda: self.delete_selected("sensor"))
        self.sensor_panel.duplicateRequested.connect(self.duplicate_sensor)
        self.sensor_panel.selectionIdsChanged.connect(self.on_sensor_list_selection)
        self.obstacle_panel.addRequested.connect(self.add_obstacle)
        self.obstacle_panel.deleteRequested.connect(lambda: self.delete_selected("obstacle"))
        self.obstacle_panel.selectionIdsChanged.connect(self.on_obstacle_list_selection)

    def status(self, text: str, ms: int = 4000):
        self.statusBar().showMessage(text, ms)

    # ------------------------------------------------------------------ controller -> widgets
    def sync_structural(self):
        """Update every widget after lists, the vehicle or the whole scene changed."""
        scene, selection = self.controller.scene, self.controller.selection
        self.view.sync_scene()
        selected_sensors = self.sensor_panel.selected_ids() or ([selection[1]] if selection[0] == "sensor" else [])
        self.sensor_panel.populate(scene, selected_sensors)
        self.obstacle_panel.populate(scene, [selection[1]] if selection[0] == "obstacle" else [])
        self.props.rebuild(scene, selection)
        self._show_validation()
        self.update_title()

    def on_scene_changed(self, structural, kind, obj_id):
        if structural:
            self.sync_structural()
        elif kind in ("sensor", "obstacle"):
            self.view.refresh_object(kind, obj_id)
            (self.sensor_panel if kind == "sensor" else self.obstacle_panel).update_item(self.controller.scene, obj_id)
            self.props.refresh()
        elif kind == "vehicle":
            self.view.refresh_vehicle()
            self.props.refresh()
        elif kind == "analysis":
            self.view.refresh_ground()
            self.props.refresh()
        self._show_validation()

    def on_selection_changed(self, kind, obj_id):
        if self._syncing_selection:
            return  # the view echoes the selection back; one pass is enough
        self._syncing_selection = True
        try:
            selection = (kind or None, obj_id or None)
            if self.view.selection() != selection:
                self.view.set_selection(kind, obj_id)
            self.props.rebuild(self.controller.scene, selection)
            self.sensor_panel.set_selected_ids([obj_id] if kind == "sensor" else [])
            self.obstacle_panel.set_selected_ids([obj_id] if kind == "obstacle" else [])
            if self.view.common_ids != set(self.sensor_panel.selected_ids()):
                self.view.set_coverage_options(common_ids=self.sensor_panel.selected_ids())
        finally:
            self._syncing_selection = False

    def on_sensor_list_selection(self, ids):
        if self._syncing_selection:
            return
        self.view.set_coverage_options(common_ids=ids)
        if len(ids) == 1:
            self.controller.set_selection("sensor", ids[0])

    def on_obstacle_list_selection(self, ids):
        if len(ids) == 1:
            self.controller.set_selection("obstacle", ids[0])

    def on_edit_beginning(self, kind, obj_id, coalesce):
        key = f"nudge:{kind}:{obj_id}" if coalesce else f"drag:{kind}:{obj_id}:{time.perf_counter()}"
        self.controller.begin_edit(key, coalesce=coalesce)

    def on_edit_committed(self, kind, obj_id):
        self.controller.schedule(preview=False)
        self.props.refresh()

    def on_result(self, result, preview):
        self.last_result, self.last_is_preview = result, preview
        self.result_counter += 1
        self.view.set_result(result)
        metrics = compute_metrics(result, self.controller.scene)
        self.metrics_panel.show_metrics(metrics, preview)
        self.props.refresh_info(result)
        self.compute_label.setText(f"网格 {result.grid.res:g} m · {metrics['grid']['cells']} 格 · {metrics['grid']['elapsed_ms']:.0f} ms"
                                   + ("（预览）" if preview else ""))

    def _show_validation(self):
        problems = validate_scene(self.controller.scene)
        self.warn_label.setText((" ⚠ " + "；".join(problems)) if problems else "")
        self.warn_label.setToolTip("\n".join(problems))

    def update_undo_actions(self):
        self.act_undo.setEnabled(self.controller.can_undo())
        self.act_redo.setEnabled(self.controller.can_redo())

    def update_title(self):
        name = os.path.basename(self._file_path) if self._file_path else ""
        if not name:
            self.setWindowTitle(APP_TITLE)
        else:
            self.setWindowTitle(f"{APP_TITLE} - {name}" if name.isascii() else f"{APP_TITLE} - saved layout")

    def set_coverage_mode(self, mode):
        self.view.set_coverage_options(mode=mode, common_ids=self.sensor_panel.selected_ids())
        self.legend.set_entries(render.LEGENDS[mode])

    def set_object_enabled(self, kind, obj_id, enabled):
        obj = self.controller.scene.find(kind, obj_id)
        if obj is None or obj.enabled == enabled:
            return
        self.controller.begin_edit(f"enabled:{kind}:{obj_id}:{time.perf_counter()}")
        obj.enabled = enabled
        self.controller.touch(structural=True)

    # ------------------------------------------------------------------ file / export
    def _start_dir(self):
        return self._settings.value("last_dir", os.path.expanduser("~"))

    def _remember_dir(self, path):
        self._settings.setValue("last_dir", os.path.dirname(os.path.abspath(path)))

    def new_scene(self):
        self.controller.load(default_scene())
        self._file_path = None
        self.update_title()

    def open_scene(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open scene", self._start_dir(), SCENE_FILTER)
        if not path:
            return
        try:
            scene = load_scene(path)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Open failed", f"无法读取场景文件：\n{exc}")
            return
        self._remember_dir(path)
        self._file_path = path
        self.controller.load(scene)
        self.update_title()

    def save_scene(self):
        if not self._file_path:
            self.save_scene_as()
            return
        write_scene(self.controller.scene, self._file_path)
        self.status(f"已保存到 {self._file_path}")

    def save_scene_as(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save scene", os.path.join(self._start_dir(), "layout.json"), SCENE_FILTER)
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        self._file_path = path
        self._remember_dir(path)
        write_scene(self.controller.scene, path)
        self.update_title()
        self.status(f"已保存到 {path}")

    def export_report(self):
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(self, "Select report folder", self._start_dir())
        if not out_dir:
            return
        try:
            paths = write_report(self.controller.evaluate_now(), self.controller.scene, out_dir)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Export failed", str(exc))
            return
        self._remember_dir(out_dir)
        self.status(f"已导出 {len(paths)} 个文件到 {out_dir}", 8000)

    def export_transforms(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export sensor transforms",
                                                        os.path.join(self._start_dir(), "sensor_transforms.json"), "JSON (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_rounded(sensor_transforms(self.controller.scene)), f, ensure_ascii=False, indent=2)
        self._remember_dir(path)
        self.status(f"已导出 {path}")

    def save_snapshot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save view image", os.path.join(self._start_dir(), "view.png"), "PNG 图片 (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        self.view.snapshot(path)
        self._remember_dir(path)
        self.status(f"已保存 {path}")

    # ------------------------------------------------------------------ objects
    def add_sensor(self, preset_index):
        preset = SENSOR_PRESETS[preset_index]
        params = {k: v for k, v in preset.items() if k not in ("label", "type", "pose")}
        if "beams" in params:
            params["beams"] = [Beam(**b.__dict__) for b in params["beams"]]
        self.controller.add_sensor(make_sensor(preset["type"], preset["label"].split("（")[0],
                                               preset["pose"](self.controller.scene.vehicle), **params))

    def add_obstacle(self, preset_index):
        self.controller.add_obstacle(make_obstacle(OBSTACLE_PRESETS[preset_index], self.controller.scene))

    def duplicate_sensor(self):
        if self.controller.selection[0] == "sensor":
            self.controller.duplicate_sensor(self.controller.selection[1])

    def delete_selected(self, kind):
        panel = self.sensor_panel if kind == "sensor" else self.obstacle_panel
        obj_id = self.controller.selection[1] if self.controller.selection[0] == kind else None
        if obj_id is None and panel.selected_ids():
            obj_id = panel.selected_ids()[0]
        if obj_id:
            self.controller.delete_object(kind, obj_id)

    def undo(self):
        if not self.controller.undo():
            self.status("没有可撤销的操作")

    def redo(self):
        if not self.controller.redo():
            self.status("没有可重做的操作")

    def show_help(self):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Help")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(HELP_TEXT)
        box.addButton("确定", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        # WSLg opens new windows in the top-left corner of the screen; show it over the main window instead
        box.adjustSize()
        center = self.frameGeometry().center()
        box.move(center.x() - box.width() // 2, center.y() - box.height() // 2)
        box.exec()

    def closeEvent(self, event):
        self.view.shutdown()
        self.controller.shutdown()
        super().closeEvent(event)


# ============================================================================================
# Start-up and scripted self test
# ============================================================================================
def run_gui(scene_path: str | None = None, selftest_dir: str | None = None) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("SensorCoverageStudio")
    if "Microsoft YaHei" in QtGui.QFontDatabase.families():
        app.setFont(QtGui.QFont("Microsoft YaHei", 10))
    if scene_path:
        scene = load_scene(scene_path)
    else:
        scene = default_scene()
    window = MainWindow(scene)
    window.show()
    selftest = SelfTest(window, selftest_dir) if selftest_dir else None
    if selftest:
        selftest.start()
    try:
        rc = app.exec()
        return 1 if (selftest is not None and selftest.failed) else rc
    finally:
        # also runs when the interpreter exits without a close event (exception, signal)
        window.view.shutdown()
        window.controller.shutdown()


class SelfTest:
    """Scripted end-to-end check (``python -m app --selftest DIR``); exits the application with 0 or 1."""

    def __init__(self, window: MainWindow, out_dir: str):
        self.w = window
        self.out = out_dir
        self.failed = False
        self.app = QtWidgets.QApplication.instance()

    def start(self):
        self._later(1200, self.step_initial_result)

    def _check(self, condition, message):
        if not condition:
            raise AssertionError(message)

    def _later(self, ms, fn):
        QtCore.QTimer.singleShot(ms, lambda: self._guard(fn))

    def _guard(self, fn):
        try:
            print(f"selftest: {fn.__name__}", flush=True)
            fn()
        except Exception:
            traceback.print_exc()
            print("SELFTEST FAILED")
            self.failed = True
            self.w.close()
            self.app.exit(1)

    def _wait_result(self, fn, timeout_s=8.0):
        target = self.w.result_counter + 1
        deadline = time.perf_counter() + timeout_s

        def poll():
            if self.w.result_counter >= target and not self.w.last_is_preview:
                fn()
            elif time.perf_counter() > deadline:
                raise AssertionError("timed out waiting for an evaluation")
            else:
                self._later(100, poll)

        self._later(60, poll)

    @property
    def _keys(self):
        return self.w.view.iren.interactor

    def step_initial_result(self):
        self._check(isinstance(self.w.last_result, EvalResult), "no evaluation result after start-up")
        self._check(not self.w.last_is_preview, "start-up result should be final, not a preview")
        self._check(len(self.w.controller.scene.sensors) == 13, "demo scene sensor count")
        self.w.view.apply_view("iso")
        self.app.processEvents()
        self._later(400, self.step_drag)

    def step_drag(self):
        w, c = self.w, self.w.controller
        sensor = c.scene.sensors[0]
        c.set_selection("sensor", sensor.id)
        self.app.processEvents()
        x0, y0, _ = w.view._to_display(render.handle_position(c.scene, "sensor", sensor.id))
        x0, y0 = int(x0), int(y0)
        before = (sensor.pose.x, sensor.pose.y)
        keys = self._keys
        keys.SetEventPosition(x0, y0)
        keys.InvokeEvent("LeftButtonPressEvent")
        self._check(w.view._drag is not None, "press on the sensor handle did not start a drag")
        for k in range(1, 6):
            keys.SetEventPosition(x0 + 12 * k, y0 + 5 * k)
            keys.InvokeEvent("MouseMoveEvent")
        keys.InvokeEvent("LeftButtonReleaseEvent")
        self.app.processEvents()
        after = (sensor.pose.x, sensor.pose.y)
        self._check(w.view._drag is None, "drag did not end")
        self._check(after != before, "drag did not move the sensor")
        self._check(c.can_undo(), "drag was not recorded in the undo history")
        self.dragged_x = after[0]
        self._wait_result(self.step_nudge)

    def step_nudge(self):
        sensor = self.w.controller.scene.sensors[0]
        self._keys.SetKeySym("Right")
        self._keys.InvokeEvent("KeyPressEvent")
        self.app.processEvents()
        self._check(abs(sensor.pose.x - self.dragged_x - 0.1) < 1e-9, "arrow key did not nudge the sensor by 0.1 m")
        # the q key goes through Qt (that is where VTK's quit shortcut is blocked)
        QtTest.QTest.keyClick(self.w.view, Qt.Key.Key_Q)
        self.app.processEvents()
        self._check(self.w.isVisible(), "the window was closed by the q key")
        self._wait_result(self.step_orbit)

    def step_orbit(self):
        keys = self._keys
        camera = self.w.view.camera.position
        keys.SetEventPosition(5, 5)
        keys.InvokeEvent("LeftButtonPressEvent")
        keys.SetEventPosition(110, 80)
        keys.InvokeEvent("MouseMoveEvent")
        keys.InvokeEvent("LeftButtonReleaseEvent")
        self.app.processEvents()
        self._check(tuple(camera) != tuple(self.w.view.camera.position), "camera orbit no longer works")
        self._check(self.w.view.selection() == (None, None), "click on empty space should clear the selection")
        self._later(300, self.step_delete_undo)

    def step_delete_undo(self):
        c = self.w.controller
        sensor = c.scene.sensors[0]
        count = len(c.scene.sensors)
        c.set_selection("sensor", sensor.id)
        self.app.processEvents()
        self._keys.SetKeySym("Delete")
        self._keys.InvokeEvent("KeyPressEvent")
        self.app.processEvents()
        self._check(len(c.scene.sensors) == count - 1, "Delete key did not remove the sensor")
        self._check(self.w.view.scene.find("sensor", sensor.id) is None, "3D view still holds the removed sensor")
        c.undo()
        self.app.processEvents()
        self._check(len(c.scene.sensors) == count, "undo did not restore the sensor")
        c.redo()
        self.app.processEvents()
        self._check(len(c.scene.sensors) == count - 1, "redo did not re-apply the deletion")
        c.undo()
        self.app.processEvents()
        self._wait_result(self.step_add_obstacle)

    def step_add_obstacle(self):
        c = self.w.controller
        count = len(c.scene.obstacles)
        self.w.add_obstacle([p["kind"] for p in OBSTACLE_PRESETS].index("wall"))
        self.app.processEvents()
        self._check(len(c.scene.obstacles) == count + 1, "obstacle was not added")
        self._check(c.selection[0] == "obstacle", "new obstacle is not selected")
        self._check(self.w.props.form is not None and self.w.props.form.kind == "obstacle", "property panel did not switch to the obstacle")
        self._wait_result(self.step_property_panel)

    def _beam_buttons(self):
        self.app.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        self.app.processEvents()
        return [b for b in self.w.props.findChildren(QtWidgets.QPushButton) if b.text() in ("添加波束", "删除末尾波束")]

    def step_property_panel(self):
        """The radar's beam buttons must only exist while a radar is selected (they used to linger and overlap)."""
        c, props = self.w.controller, self.w.props
        by_type = lambda t: next(s for s in c.scene.sensors if s.type == t)  # noqa: E731
        radar = by_type("radar")
        c.set_selection("sensor", radar.id)
        buttons = self._beam_buttons()
        self._check(len(buttons) == 2 and all(b.isVisible() for b in buttons), "beam buttons missing for a radar")
        self._check(all(b.isEnabled() for b in buttons), "removing a beam should be allowed while several remain")
        for selection in (by_type("ultrasonic"), by_type("camera"), by_type("lidar"), None):
            c.set_selection("sensor", selection.id) if selection else c.set_selection(None, None)
            self._check(not self._beam_buttons(), "beam buttons stayed on the panel after the selection changed")
        c.set_selection("sensor", radar.id)
        count = len(radar.beams)
        props._change_beams("add")
        self._check(len(radar.beams) == count + 1 and radar.beams[-1].az_fov == radar.beams[-2].az_fov, "add beam copies the last beam")
        props._change_beams("remove")
        self._check(len(radar.beams) == count, "remove last beam")
        radar.beams = radar.beams[:1]
        props._change_beams("remove")
        self._check(len(radar.beams) == 1, "a radar must keep at least one beam")
        props.form.kind = "vehicle"  # a stale click on the vehicle panel must not raise
        props._change_beams("add")
        self._check(len(radar.beams) == 1, "beam buttons must ignore non-radar objects")
        self._wait_result(self.step_exports)

    def _window_shot(self, name):
        """Whole-window PNG: Qt grabs the chrome, VTK's own screenshot fills the 3D view."""
        self.app.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        self.app.processEvents()
        pixmap = self.w.grab()
        tmp = os.path.join(self.out, "_view_tmp.png")
        self.w.view.snapshot(tmp)
        painter = QtGui.QPainter(pixmap)
        painter.drawPixmap(self.w.view.mapTo(self.w, QtCore.QPoint(0, 0)), QtGui.QPixmap(tmp))
        painter.end()
        pixmap.save(os.path.join(self.out, name))
        os.remove(tmp)

    def step_exports(self):
        c, out = self.w.controller, self.out
        os.makedirs(out, exist_ok=True)
        result = c.evaluate_now()
        paths = write_report(result, c.scene, out)
        self._check(all(os.path.getsize(p) > 0 for p in paths), "report file is empty")
        transforms = sensor_transforms(c.scene)
        self._check(len(transforms["sensors"]) == len(c.scene.sensors), "transform export sensor count")
        scene_path = os.path.join(out, "selftest_scene.json")
        write_scene(c.scene, scene_path)
        # save_scene rounds floats to 6 decimals, so compare the rounded content
        self._check(_rounded(load_scene(scene_path).to_dict()) == _rounded(c.scene.to_dict()), "scene round-trip changed the content")
        for mode, _label in render.COVERAGE_MODES:
            self.w.set_coverage_mode(mode)
            self.app.processEvents()
        self.w.view.apply_view("iso")
        self.w.controller.set_selection("sensor", c.scene.sensors[0].id)
        self.app.processEvents()
        self.w.view.snapshot(os.path.join(out, "selftest_view.png"))
        self.w.resize(1800, 1000)
        self.app.processEvents()
        self._window_shot("selftest_window.png")
        self.w.act_fov.setChecked(False)
        self.w.set_coverage_mode("redundancy")
        self.w.view.apply_view("top")
        self.app.processEvents()
        self._window_shot("selftest_window_top.png")
        print("SELFTEST OK")
        self.w.close()
        self.app.exit(0)
