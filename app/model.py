"""Scene model: vehicle, sensors, obstacles and analysis settings, with JSON round-tripping."""
from __future__ import annotations

import copy
import math
import uuid
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from . import geometry as geo

SENSOR_TYPES = ("camera", "lidar", "radar", "ultrasonic")
TYPE_LABELS = {"camera": "相机", "lidar": "激光雷达", "radar": "毫米波雷达", "ultrasonic": "超声波"}
TYPE_COLORS = {"camera": "#3b82f6", "lidar": "#10b981", "radar": "#f59e0b", "ultrasonic": "#ec4899"}

SCENE_VERSION = 1


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:6]}"


@dataclass
class Pose:
    """Position (m) and orientation (deg) in the vehicle frame."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0

    def origin(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)

    def frame(self):
        return geo.pose_frame(self.origin(), self.yaw, self.pitch, self.roll)


@dataclass
class Vehicle:
    """Bounding-box vehicle standing on z = 0."""

    origin: str = "rear_axle"  # "rear_axle": x = 0 at the rear axle; "center": x = 0 at the box centre
    length: float = 4.8
    width: float = 1.9
    height: float = 1.45
    rear_overhang: float = 1.0
    front_overhang: float = 0.9

    @property
    def x_rear(self) -> float:
        return -self.rear_overhang if self.origin == "rear_axle" else -self.length / 2.0

    @property
    def x_front(self) -> float:
        return self.x_rear + self.length

    @property
    def x_center(self) -> float:
        return self.x_rear + self.length / 2.0

    @property
    def rear_axle_x(self) -> float:
        return 0.0 if self.origin == "rear_axle" else self.x_rear + self.rear_overhang

    @property
    def front_axle_x(self) -> float:
        return self.x_front - self.front_overhang

    def bounds(self):
        return (self.x_rear, self.x_front, -self.width / 2.0, self.width / 2.0, 0.0, self.height)

    def box(self) -> geo.Box:
        return geo.Box((self.x_center, 0.0, self.height / 2.0), (self.length, self.width, self.height), 0.0, False, "ego")


@dataclass
class Beam:
    """One sensing lobe of a wedge-type sensor (azimuth/elevation aperture in degrees)."""

    name: str = "波束"
    az_center: float = 0.0
    az_fov: float = 60.0
    el_center: float = 0.0
    el_fov: float = 10.0
    range_max: float = 100.0


@dataclass
class Sensor:
    id: str
    name: str
    type: str
    enabled: bool = True
    color: str = "#3b82f6"
    pose: Pose = field(default_factory=Pose)
    range_min: float = 0.5
    range_max: float = 150.0
    # camera
    hfov: float = 60.0
    image_width: int = 1920
    image_height: int = 1080
    min_pixels: float = 0.0
    # lidar point density (angular resolution, deg) and minimum points on the target
    h_res: float = 0.2
    v_res: float = 2.0
    min_points: float = 0.0
    # radar: range_max is specified for a target of rcs_ref square metres
    rcs_ref: float = 10.0
    beams: list = field(default_factory=list)

    def vfov(self) -> float:
        return geo.camera_vfov(self.hfov, self.image_width, self.image_height)

    def is_wedge(self) -> bool:
        return self.type != "camera"


@dataclass
class Obstacle:
    """Box-shaped object standing on the ground that blocks lines of sight."""

    id: str
    name: str
    kind: str = "custom"
    enabled: bool = True
    color: str = "#64748b"
    pose: Pose = field(default_factory=Pose)
    length: float = 4.6
    width: float = 1.8
    height: float = 1.45
    radar_transparent: bool = False  # radar waves pass through (non-metallic, thin objects)

    def box(self) -> geo.Box:
        return geo.Box(
            (self.pose.x, self.pose.y, self.height / 2.0), (self.length, self.width, self.height),
            self.pose.yaw, self.radar_transparent, self.name,
        )


@dataclass
class Target:
    key: str
    label: str
    width: float
    height: float
    rcs: float | None  # radar cross-section in m^2 (None: pure geometric point)


TARGETS: dict[str, Target] = {
    t.key: t
    for t in (
        Target("point", "几何点（仅视场+遮挡）", 0.0, 0.0, None),
        Target("pedestrian", "行人（0.5×1.7 m，RCS 1 m²）", 0.5, 1.7, 1.0),
        Target("cyclist", "骑行人（0.6×1.7 m，RCS 2 m²）", 0.6, 1.7, 2.0),
        Target("car", "轿车（1.8×1.45 m，RCS 10 m²）", 1.8, 1.45, 10.0),
        Target("truck", "卡车（2.5×4.0 m，RCS 100 m²）", 2.5, 4.0, 100.0),
        Target("custom", "自定义目标", 0.0, 0.0, 0.0),
    )
}


@dataclass
class Analysis:
    grid_res: float = 0.25
    preview_res: float = 0.5
    x_min: float = -10.0
    x_max: float = 30.0
    y_min: float = -15.0
    y_max: float = 15.0
    target: str = "pedestrian"
    custom_width: float = 0.5
    custom_height: float = 1.5
    custom_rcs: float = 5.0
    multi_sample: bool = False
    point_height: float = 0.5
    near_field_dist: float = 3.0

    def get_target(self) -> Target | None:
        key = self.target if self.target in TARGETS else "pedestrian"
        t = TARGETS[key]
        if key == "custom":
            return Target("custom", t.label, self.custom_width, self.custom_height, self.custom_rcs)
        return t


@dataclass
class Scene:
    vehicle: Vehicle = field(default_factory=Vehicle)
    sensors: list = field(default_factory=list)
    obstacles: list = field(default_factory=list)
    analysis: Analysis = field(default_factory=Analysis)

    def find(self, kind: str, obj_id: str):
        if kind == "sensor":
            return next((s for s in self.sensors if s.id == obj_id), None)
        if kind == "obstacle":
            return next((o for o in self.obstacles if o.id == obj_id), None)
        return None

    def to_dict(self) -> dict:
        return {
            "version": SCENE_VERSION,
            "vehicle": asdict(self.vehicle),
            "sensors": [asdict(s) for s in self.sensors],
            "obstacles": [asdict(o) for o in self.obstacles],
            "analysis": asdict(self.analysis),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Scene":
        def pick(dc, src):
            known = {f.name for f in fields(dc)}
            return {k: v for k, v in (src or {}).items() if k in known}

        def pose_of(src):
            return Pose(**pick(Pose, src.get("pose")))

        vehicle = Vehicle(**pick(Vehicle, data.get("vehicle")))

        sensors = []
        for raw in data.get("sensors", []):
            kw = pick(Sensor, raw)
            stype = kw.get("type", "camera")
            if stype not in SENSOR_TYPES:
                raise ValueError(f"未知传感器类型: {stype}")
            kw["id"] = str(kw.get("id") or new_id("s"))
            kw["name"] = str(kw.get("name") or kw["id"])
            kw["pose"] = pose_of(raw)
            kw["beams"] = [Beam(**pick(Beam, b)) for b in raw.get("beams", [])]
            sensors.append(Sensor(**kw))

        obstacles = []
        for raw in data.get("obstacles", []):
            kw = pick(Obstacle, raw)
            kw["id"] = str(kw.get("id") or new_id("o"))
            kw["name"] = str(kw.get("name") or kw["id"])
            kw["pose"] = pose_of(raw)
            obstacles.append(Obstacle(**kw))

        return cls(vehicle, sensors, obstacles, Analysis(**pick(Analysis, data.get("analysis"))))

    def copy(self) -> "Scene":
        return Scene.from_dict(self.to_dict())


# --------------------------------------------------------------------------------------------
# Factories and presets (typical datasheet-like values; adjust to the real product)
# --------------------------------------------------------------------------------------------
def make_sensor(stype: str, name: str, pose: Pose | None = None, color: str | None = None, **params) -> Sensor:
    if stype not in SENSOR_TYPES:
        raise ValueError(stype)
    kw = dict(id=new_id("s"), name=name, type=stype, color=color or TYPE_COLORS[stype], pose=pose or Pose())
    beams = kw["beams"] = params.pop("beams", [])
    kw.update(params)
    sensor = Sensor(**kw)
    if sensor.is_wedge() and not beams:
        sensor.beams = [Beam(range_max=sensor.range_max)]
    return sensor


def _beam(az_fov: float, el_fov: float, range_max: float, name: str = "波束", az_center: float = 0.0, el_center: float = 0.0) -> Beam:
    return Beam(name, az_center, az_fov, el_center, el_fov, range_max)


def front_corner(v: Vehicle, z: float, dx: float = 0.08) -> Pose:
    return Pose(v.x_front - dx, 0.0, z)


def rear_center(v: Vehicle, z: float) -> Pose:
    return Pose(v.x_rear + 0.05, 0.0, z, 180.0)


# Each preset: label, type, pose builder and sensor parameters.
SENSOR_PRESETS: list[dict] = [
    {"label": "前视广角相机（120° / 60 m）", "type": "camera", "pose": lambda v: front_corner(v, v.height - 0.3),
     "hfov": 120.0, "range_min": 0.3, "range_max": 60.0},
    {"label": "前视主相机（60° / 150 m）", "type": "camera", "pose": lambda v: front_corner(v, v.height - 0.3),
     "hfov": 60.0, "range_min": 0.5, "range_max": 150.0},
    {"label": "后视相机（120° / 50 m）", "type": "camera", "pose": lambda v: rear_center(v, v.height - 0.2),
     "hfov": 120.0, "range_min": 0.3, "range_max": 50.0},
    {"label": "侧视相机（90° / 80 m）", "type": "camera",
     "pose": lambda v: Pose(v.x_front - 0.3, -v.width / 2.0, v.height - 0.5, -90.0),
     "hfov": 90.0, "range_min": 0.3, "range_max": 80.0},

    {"label": "车顶 360° 激光雷达（垂直 40° / 200 m）", "type": "lidar", "pose": lambda v: Pose(v.x_center + 0.2, 0.0, v.height + 0.15),
     "range_min": 0.5, "range_max": 200.0, "h_res": 0.2, "v_res": 2.0,
     "beams": [_beam(360.0, 40.0, 200.0, "360°")], "color": TYPE_COLORS["lidar"]},
    {"label": "半固态激光雷达（120°×25° / 200 m）", "type": "lidar", "pose": lambda v: front_corner(v, v.height - 0.3),
     "range_min": 0.5, "range_max": 200.0, "h_res": 0.1, "v_res": 0.6,
     "beams": [_beam(120.0, 25.0, 200.0, "前向")], "color": TYPE_COLORS["lidar"]},
    {"label": "补盲激光雷达（180°×45° / 50 m）", "type": "lidar",
     "pose": lambda v: Pose(v.x_rear + 0.3, -v.width / 2.0 + 0.05, 0.6, -90.0),
     "range_min": 0.1, "range_max": 50.0, "h_res": 0.5, "v_res": 1.0,
     "beams": [_beam(180.0, 45.0, 50.0, "侧后向")], "color": "#34d399"},

    {"label": "前向主雷达（远距 ±10°/250 m + 近距 ±45°/70 m）", "type": "radar", "pose": lambda v: front_corner(v, 0.6),
     "range_min": 0.5, "rcs_ref": 10.0,
     "beams": [_beam(20.0, 8.0, 250.0, "远距"), _beam(90.0, 14.0, 70.0, "近距")]},
    {"label": "角雷达（150°×20° / 80 m）", "type": "radar",
     "pose": lambda v: Pose(v.x_rear + 0.15, -v.width / 2.0 + 0.1, 0.6, -135.0),
     "range_min": 0.2, "rcs_ref": 10.0, "beams": [_beam(150.0, 20.0, 80.0, "主波束")], "color": "#fb923c"},
    {"label": "后向雷达（120°×14° / 70 m）", "type": "radar", "pose": lambda v: rear_center(v, 0.6),
     "range_min": 0.5, "rcs_ref": 10.0, "beams": [_beam(120.0, 14.0, 70.0, "后向")], "color": "#fb923c"},

    {"label": "超声波（水平 100° / 5 m）", "type": "ultrasonic", "pose": lambda v: Pose(v.x_front - 0.02, -0.5, 0.55),
     "range_min": 0.15, "range_max": 5.0, "beams": [_beam(100.0, 60.0, 5.0, "超声波")]},
]

OBSTACLE_PRESETS: list[dict] = [
    {"kind": "car", "label": "轿车（4.6×1.8×1.45 m）", "length": 4.6, "width": 1.8, "height": 1.45, "color": "#64748b"},
    {"kind": "suv", "label": "SUV（4.7×1.95×1.75 m）", "length": 4.7, "width": 1.95, "height": 1.75, "color": "#475569"},
    {"kind": "truck", "label": "卡车（12×2.5×4.0 m）", "length": 12.0, "width": 2.5, "height": 4.0, "color": "#334155"},
    {"kind": "bus", "label": "公交车（12×2.55×3.2 m）", "length": 12.0, "width": 2.55, "height": 3.2, "color": "#0e7490"},
    {"kind": "wall", "label": "墙 / 护栏（6×0.3×1.2 m）", "length": 6.0, "width": 0.3, "height": 1.2, "color": "#a8a29e"},
    {"kind": "pedestrian", "label": "行人（0.5×0.4×1.7 m）", "length": 0.5, "width": 0.4, "height": 1.7, "color": "#c2410c"},
    {"kind": "pillar", "label": "立柱（0.4×0.4×3 m）", "length": 0.4, "width": 0.4, "height": 3.0, "color": "#57534e"},
    {"kind": "custom", "label": "自定义方块（2×1×1.5 m）", "length": 2.0, "width": 1.0, "height": 1.5, "color": "#7c3aed"},
]


def _footprints_overlap(a, al, aw, b, bl, bw, margin=1.0) -> bool:
    return abs(a[0] - b[0]) < (al + bl) / 2.0 + margin and abs(a[1] - b[1]) < (aw + bw) / 2.0 + margin


def _free_spot(scene: Scene, length: float, width: float) -> tuple:
    """First free position around the vehicle: a ring of typical spots (right side first), then outwards."""
    vehicle = scene.vehicle
    taken = [(o.pose.x, o.pose.y, o.length, o.width) for o in scene.obstacles]
    taken.append((vehicle.x_center, 0.0, vehicle.length, vehicle.width))
    near = max(vehicle.length, vehicle.width) / 2.0 + 1.0 + 0.5 * max(length, width)
    angles = (-90, 90, -45, 45, -135, 135, 0, 180, -22, 22, -158, 158, -67, 67, -112, 112)
    for step in range(0, 24):
        radius = near + 1.5 * step
        for deg in angles:
            x = vehicle.x_center + radius * math.cos(math.radians(deg))
            y = radius * math.sin(math.radians(deg))
            if not any(_footprints_overlap((x, y), length, width, t[:2], t[2], t[3]) for t in taken):
                return x, y
    return vehicle.x_center, near + 40.0


def make_obstacle(preset: dict, scene: Scene, pose: Pose | None = None) -> Obstacle:
    """Create an obstacle from a preset; by default parked at the first free spot around the vehicle."""
    if pose is None:
        free = _free_spot(scene, preset["length"], preset["width"])
        pose = Pose(free[0], free[1])
    return Obstacle(
        id=new_id("o"), name=preset["label"].split("（")[0], kind=preset["kind"], color=preset["color"], pose=pose,
        length=preset["length"], width=preset["width"], height=preset["height"],
    )


def default_scene() -> Scene:
    """Demo layout: mid-size sedan with camera / lidar / radar / ultrasonic coverage."""
    v = Vehicle()
    scene = Scene(vehicle=v)

    def add(index: int, **pose_kw):
        preset = SENSOR_PRESETS[index]
        pose = preset["pose"](v)
        for k, val in pose_kw.items():
            setattr(pose, k, val)
        params = {k: val for k, val in preset.items() if k not in ("label", "type", "pose")}
        if "beams" in params:
            params["beams"] = [copy.deepcopy(b) for b in params["beams"]]
        scene.sensors.append(make_sensor(preset["type"], preset["label"].split("（")[0], pose, **params))
        return scene.sensors[-1]

    add(0, z=v.height - 0.3, y=-0.4)                       # 前视广角相机
    add(1, z=v.height - 0.3, y=0.4)                        # 前视主相机
    add(2)                                                 # 后视相机
    add(4)                                                 # 车顶激光雷达
    add(7)                                                 # 前向主雷达
    left = add(8)                                          # 角雷达 -> 左后角
    left.pose = Pose(v.x_rear + 0.15, v.width / 2.0 - 0.1, 0.6, 135.0)
    left.name = "左后角雷达"
    right = add(8)                                         # 右后角
    right.name = "右后角雷达"
    for i, y in enumerate((-0.75, -0.25, 0.25, 0.75)):     # 后保险杠超声波
        s = add(10, y=y, x=v.x_rear + 0.02, yaw=180.0)
        s.name = f"后超声波 {i + 1}"
    for i, y in enumerate((-0.5, 0.5)):                    # 前保险杠超声波
        s = add(10, y=y, x=v.x_front - 0.02, yaw=0.0)
        s.name = f"前超声波 {i + 1}"

    truck = make_obstacle(OBSTACLE_PRESETS[2], scene, Pose(v.x_center + 1.5, 3.9))
    truck.name = "右侧卡车"
    scene.obstacles.append(truck)
    car = make_obstacle(OBSTACLE_PRESETS[0], scene, Pose(v.x_front + 10.0, -1.2, 0.0, 0.0))
    car.name = "前方车辆"
    scene.obstacles.append(car)
    return scene


def validate_scene(scene: Scene) -> list[str]:
    """Human-readable problems that make an evaluation meaningless (empty list = fine)."""
    issues = []
    a = scene.analysis
    if a.grid_res <= 0 or a.preview_res <= 0:
        issues.append("网格分辨率必须大于 0")
    if a.x_max <= a.x_min or a.y_max <= a.y_min:
        issues.append("分析范围的 max 必须大于 min")
    for s in scene.sensors:
        if not s.enabled:
            continue
        if s.range_min >= s.range_max:
            issues.append(f"{s.name}: 最小距离大于等于最大距离")
        if s.type == "camera" and not 0.0 < s.hfov < 180.0:
            issues.append(f"{s.name}: 相机水平视场角必须在 0°~180° 之间")
        if s.type != "camera" and not s.beams:
            issues.append(f"{s.name}: 没有任何波束，检测不到目标")
        for b in s.beams:
            if not 0.0 < b.az_fov <= 360.0:
                issues.append(f"{s.name}/{b.name}: 水平视场角必须在 0°~360° 之间")
            if not 0.0 < b.el_fov <= 180.0:
                issues.append(f"{s.name}/{b.name}: 垂直视场角必须在 0°~180° 之间")
            if b.range_max <= s.range_min:
                issues.append(f"{s.name}/{b.name}: 波束最大距离小于最小距离")
    t = a.get_target()
    if t is not None and t.key != "point" and (t.width <= 0 or t.height <= 0):
        issues.append("自定义目标的宽度和高度必须大于 0")
    if t is not None and t.key == "custom" and t.rcs <= 0:
        issues.append("自定义目标的 RCS 必须大于 0")
    return issues
