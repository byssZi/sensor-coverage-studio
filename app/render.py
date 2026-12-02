"""Meshes, colours and text labels shared by the interactive 3D view and the off-screen snapshots."""
from __future__ import annotations

import glob
import os

import numpy as np
import pyvista as pv
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from . import geometry as geo
from .evaluate import EvalResult
from .model import TYPE_COLORS, Obstacle, Scene, Sensor, Vehicle

VEHICLE_COLOR = "#cbd5e1"
GRID_COLOR = "#d4d4d8"
GRID_Z = 0.02      # grid lines, above the coverage map
OUTLINE_Z = 0.03  # outline of the analysis area
FOOT_Z = 0.03     # ground discs under the sensors

# coverage overlay palette (RGB 0..1)
C_BLIND = (0.86, 0.13, 0.13)
C_SINGLE = (0.97, 0.66, 0.11)
C_DOUBLE = (0.30, 0.80, 0.42)
C_MULTI = (0.12, 0.50, 0.90)
C_VOID = (0.93, 0.93, 0.93)
C_COMMON = (0.50, 0.30, 0.95)
C_PARTIAL = (0.82, 0.73, 0.98)
C_SEEN = (0.62, 0.90, 0.68)
C_OCCL_VEH = (0.86, 0.13, 0.13)
C_OCCL_OBS = (0.98, 0.49, 0.10)

TYPE_RGB = {t: tuple(int(c[i:i + 2], 16) / 255.0 for i in (1, 3, 5)) for t, c in TYPE_COLORS.items()}

COVERAGE_MODES = (
    ("redundancy", "冗余度（覆盖的传感器数量）"),
    ("types", "传感器类型"),
    ("common", "选中传感器共同覆盖"),
    ("blind", "选中传感器的盲区"),
)

LEGENDS = {
    "redundancy": (
        ("盲区（无传感器覆盖）", C_BLIND), ("1 个传感器", C_SINGLE),
        ("2 个传感器", C_DOUBLE), ("3 个及以上传感器", C_MULTI),
    ),
    "types": (
        ("盲区", C_BLIND), ("相机", TYPE_RGB["camera"]), ("激光雷达", TYPE_RGB["lidar"]),
        ("毫米波雷达", TYPE_RGB["radar"]), ("超声波", TYPE_RGB["ultrasonic"]), ("多种类型（混色）", None),
    ),
    "common": (("选中传感器全部可见", C_COMMON), ("部分选中传感器可见", C_PARTIAL), ("均不可见", C_BLIND)),
    "blind": (("可检测", C_SEEN), ("被车身遮挡", C_OCCL_VEH), ("被障碍物遮挡", C_OCCL_OBS), ("视场外", C_VOID)),
}


def hex_to_rgb(value: str):
    return tuple(int(value.lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def rgb_to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(round(max(0.0, min(1.0, c)) * 255)) for c in rgb)


def find_cjk_font() -> str | None:
    """First CJK-capable font file found on the machine (VTK has no CJK glyphs built in)."""
    env = os.environ.get("SCS_FONT")
    if env and os.path.isfile(env):
        return env
    home = os.path.expanduser("~")
    keys = ("yahei", "msyh", "simhei", "simsun", "wqy", "cjk", "droid", "sourcehan", "notosanssc", "sarasa")
    patterns = (
        f"{home}/.fonts/*", f"{home}/.fonts/*/*", f"{home}/.local/share/fonts/*", f"{home}/.local/share/fonts/*/*",
        "/usr/share/fonts/truetype/*/*", "/usr/share/fonts/opentype/*/*", "/usr/share/fonts/*/*",
    )
    for pattern in patterns:
        for path in sorted(glob.glob(pattern, recursive=True)):
            name = os.path.basename(path).lower()
            if name.endswith((".ttf", ".ttc", ".otf")) and any(k in name for k in keys):
                return path
    return None


# --------------------------------------------------------------------------------------------
# Geometry of the scene objects
# --------------------------------------------------------------------------------------------
def vehicle_parts(vehicle: Vehicle):
    """Body box, a dark windscreen slab near the front edge and four decorative wheels."""
    x_rear, x_front, y_min, y_max, _, h = vehicle.bounds()
    body = geo.box_mesh(x_rear, x_front, y_min, y_max, 0.0, h)
    glass = geo.box_mesh(x_front - min(1.35, vehicle.length * 0.25), x_front - 0.45, y_min + 0.12, y_max - 0.12, h, h + 0.015)
    radius = min(0.34, h * 0.22, vehicle.length * 0.08)
    wheels = []
    for axle_x in (vehicle.rear_axle_x, vehicle.front_axle_x):
        axle_x = min(max(axle_x, x_rear + radius), x_front - radius)
        for y in (y_min + 0.12, y_max - 0.12):
            wheels.append(pv.Cylinder(center=(axle_x, y, radius), direction=(0, 1, 0), radius=radius, height=0.22))
    return body, glass, wheels


def sensor_fov_meshes(sensor: Sensor) -> list:
    """Translucent sensing volumes of a sensor (one frustum, or one wedge per beam)."""
    origin, R = sensor.pose.frame()
    if sensor.type == "camera":
        return [geo.camera_frustum_mesh(origin, R, sensor.hfov, sensor.vfov(), sensor.range_min, sensor.range_max)]
    meshes = []
    for beam in sensor.beams:
        meshes.append(geo.wedge_mesh(
            origin, R, beam.az_center, beam.az_fov, beam.el_center, beam.el_fov,
            sensor.range_min, max(beam.range_max, sensor.range_min + 1e-3),
        ))
    return meshes


def sensor_marker(sensor: Sensor, radius: float = 0.10) -> pv.PolyData:
    return pv.Sphere(radius, center=sensor.pose.origin(), theta_resolution=16, phi_resolution=12)


def sensor_heading_arrow(sensor: Sensor) -> pv.PolyData:
    origin, R = sensor.pose.frame()
    return pv.Arrow(start=origin, direction=R[:, 0], scale=0.5, shaft_radius=0.025, tip_length=0.35, tip_radius=0.08)


def sensor_body_mesh(sensor: Sensor, radius: float = 0.10) -> pv.PolyData:
    """Marker, heading arrow and ground disc of a sensor as one mesh: one actor instead of three."""
    p = sensor.pose
    disc = pv.Disc(center=(p.x, p.y, FOOT_Z), inner=0.0, outer=0.16)
    return pv.merge([sensor_marker(sensor, radius), sensor_heading_arrow(sensor), disc], merge_points=False)


def sensor_stem(sensor: Sensor) -> pv.PolyData | None:
    """Vertical line from the ground disc up to the sensor (None when the sensor sits on the ground)."""
    p = sensor.pose
    if p.z <= FOOT_Z + 0.02:
        return None
    return pv.Line((p.x, p.y, FOOT_Z), (p.x, p.y, p.z))


def sensor_label_anchor(sensor: Sensor):
    return (sensor.pose.x, sensor.pose.y, sensor.pose.z + 0.3)


def obstacle_mesh(obstacle: Obstacle) -> pv.PolyData:
    return geo.oriented_box_mesh(obstacle.pose.x, obstacle.pose.y, obstacle.pose.yaw,
                                 obstacle.length, obstacle.width, obstacle.height)


def obstacle_label_anchor(obstacle: Obstacle):
    return (obstacle.pose.x, obstacle.pose.y, obstacle.height + 0.25)


def handle_position(scene: Scene, kind: str, obj_id: str):
    """World position of the drag handle of an object (None if the object does not exist)."""
    obj = scene.find(kind, obj_id)
    if obj is None or not obj.enabled:
        return None
    if kind == "sensor":
        return tuple(obj.pose.origin())
    return (obj.pose.x, obj.pose.y, obj.height + 0.15)


# --------------------------------------------------------------------------------------------
# Coverage overlay
# --------------------------------------------------------------------------------------------
class CoverageOverlay:
    """Coverage map drawn as one textured quad.

    One quad per grid cell (20k translucent cells) cost several milliseconds per frame; a single textured
    plane costs almost nothing, and a new result only writes the pixels of the image in place.
    """

    Z = 0.012  # above the ground, below the grid lines and the sensor foot discs

    def __init__(self):
        self._key = None
        self._image = None
        self._pixels = None  # numpy view of the image scalars, shape (ny, nx, 4)
        self.plane = None
        self.texture = None

    def set_grid(self, grid) -> bool:
        """(Re)create image and quad for ``grid``; True if they are new and have to be re-added to a plotter."""
        x0, x1 = grid.x_range
        y0, y1 = grid.y_range
        key = (grid.nx, grid.ny, round(x0, 6), round(y0, 6), round(grid.res, 6))
        if key == self._key:
            return False
        self._key = key
        image = vtk.vtkImageData()
        image.SetDimensions(grid.nx, grid.ny, 1)
        image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 4)
        self._pixels = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(grid.ny, grid.nx, 4)
        self._pixels[..., 3] = 255
        self._image = image
        texture = vtk.vtkTexture()
        texture.SetInputData(image)
        texture.SetInterpolate(False)  # nearest neighbour: crisp cells
        texture.SetColorModeToDirectScalars()  # the scalars are the colours
        texture.SetBlendingMode(vtk.vtkTexture.VTK_TEXTURE_BLENDING_MODE_REPLACE)
        texture.SetRepeat(False)
        self.texture = texture
        self.plane = pv.Plane(center=((x0 + x1) / 2.0, (y0 + y1) / 2.0, self.Z), i_size=x1 - x0, j_size=y1 - y0,
                              i_resolution=1, j_resolution=1)
        return True

    def set_colors(self, rgb: np.ndarray) -> None:
        """rgb: (N, 3) in 0..1, flat cell order of EvalResult (row = y, column = x)."""
        ny, nx = self._pixels.shape[:2]
        self._pixels[..., :3] = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8).reshape(ny, nx, 3)
        self._image.GetPointData().GetScalars().Modified()
        self._image.Modified()
        self.texture.Modified()


def coverage_colors(res: EvalResult, mode: str, common_ids=(), focus_id: str | None = None) -> np.ndarray:
    """RGB (N, 3) colour of every cell for the selected overlay mode."""
    n = res.count.size
    rgb = np.tile(np.array(C_VOID), (n, 1))
    valid = res.valid

    if mode == "redundancy":
        c = res.count
        rgb[valid & (c == 0)] = C_BLIND
        rgb[valid & (c == 1)] = C_SINGLE
        rgb[valid & (c == 2)] = C_DOUBLE
        rgb[valid & (c >= 3)] = C_MULTI
    elif mode == "types":
        acc, num = np.zeros((n, 3)), np.zeros(n)
        for stype, color in TYPE_RGB.items():
            rows = [i for i, t in enumerate(res.sensor_types) if t == stype]
            if rows:
                hit = valid & res.det[rows].any(axis=0)
                acc[hit] += color
                num[hit] += 1
        seen = valid & (num > 0)
        rgb[seen] = acc[seen] / num[seen, None]
        rgb[valid & (num == 0)] = C_BLIND
    elif mode == "common":
        rows = [i for i, sid in enumerate(res.sensor_ids) if sid in set(common_ids)] or list(range(len(res.sensor_ids)))
        if rows:
            all_det = res.det[rows].all(axis=0)
            any_det = res.det[rows].any(axis=0)
            rgb[valid & all_det] = C_COMMON
            rgb[valid & ~all_det & any_det] = C_PARTIAL
            rgb[valid & ~any_det] = C_BLIND
    elif mode == "blind":
        i = res.sensor_index(focus_id or "")
        if i >= 0:
            rgb[valid & res.det[i]] = C_SEEN
            rgb[valid & res.vehicle_blocked[i]] = C_OCCL_VEH
            rgb[valid & res.obstacle_blocked[i]] = C_OCCL_OBS
    return rgb


def add_coverage(pl, res: EvalResult, mode: str, common_ids=(), focus_id=None) -> None:
    """Add the coverage map of ``res`` to a plotter (snapshots); the interactive view keeps a CoverageOverlay alive."""
    overlay = CoverageOverlay()
    overlay.set_grid(res.grid)
    overlay.set_colors(coverage_colors(res, mode, common_ids, focus_id))
    pl.add_mesh(overlay.plane, texture=overlay.texture, color="white", lighting=False, pickable=False, name="coverage")


def add_ground(pl, scene: Scene) -> None:
    """One-metre grid and the outline of the analysis area, just above the coverage map."""
    a = scene.analysis
    x0, x1, y0, y1 = a.x_min - 2.0, a.x_max + 2.0, a.y_min - 2.0, a.y_max + 2.0
    xs = np.arange(np.ceil(x0), np.floor(x1) + 1e-6)
    ys = np.arange(np.ceil(y0), np.floor(y1) + 1e-6)
    segs = []
    for x in xs:
        segs += [(x, y0, GRID_Z), (x, y1, GRID_Z)]
    for y in ys:
        segs += [(x0, y, GRID_Z), (x1, y, GRID_Z)]
    pl.add_mesh(pv.line_segments_from_points(np.array(segs, float)), color=GRID_COLOR, line_width=1, pickable=False,
                render=False, name="ground.grid")
    outline = np.array([(a.x_min, a.y_min, OUTLINE_Z), (a.x_max, a.y_min, OUTLINE_Z), (a.x_max, a.y_max, OUTLINE_Z),
                        (a.x_min, a.y_max, OUTLINE_Z), (a.x_min, a.y_min, OUTLINE_Z)])
    pl.add_mesh(pv.lines_from_points(outline), color="#71717a", line_width=2, pickable=False, render=False, name="ground.outline")


# --------------------------------------------------------------------------------------------
# Text labels (2D actors positioned by projecting 3D anchor points)
# --------------------------------------------------------------------------------------------
class LabelLayer:
    """Screen-space text labels that follow 3D anchors; needs a CJK font file for Chinese text.

    Overlapping labels are hidden greedily, earlier entries win.
    """

    CHAR_W = 7.2
    CJK_W = 13.5
    LINE_H = 19

    def __init__(self, renderer, font: str | None):
        self.renderer = renderer
        self.font = font
        self.actors: dict = {}

    def _make(self, key):
        actor = vtk.vtkTextActor()
        prop = actor.GetTextProperty()
        prop.SetFontSize(13)
        prop.SetColor(0.08, 0.08, 0.1)
        prop.SetBackgroundColor(1.0, 1.0, 1.0)
        prop.SetBackgroundOpacity(0.72)
        if self.font:
            prop.SetFontFamily(vtk.VTK_FONT_FILE)
            prop.SetFontFile(self.font)
        self.renderer.AddViewProp(actor)
        self.actors[key] = actor
        return actor

    @staticmethod
    def _width(text: str) -> int:
        return int(sum(LabelLayer.CJK_W if ord(ch) > 127 else LabelLayer.CHAR_W for ch in text)) + 8

    def update(self, entries) -> bool:
        """entries: ordered iterable of (key, text, ascii_fallback, (x, y, z)). Returns True if anything changed."""
        ren = self.renderer
        width, height = ren.GetSize()
        changed = False
        placed: list = []
        live = set()
        for key, text, fallback, anchor in entries:
            live.add(key)
            actor = self.actors.get(key)
            if actor is None:
                actor = self._make(key)
                changed = True
            shown = text if (self.font or text.isascii()) else fallback
            if actor.GetInput() != shown:
                actor.SetInput(shown)
                changed = True
            ren.SetWorldPoint(*anchor, 1.0)
            ren.WorldToDisplay()
            dx, dy, dz = ren.GetDisplayPoint()
            px, py = int(dx) + 9, int(dy) + 6
            rect = (px - 4, py - 4, px + self._width(shown), py + self.LINE_H)
            visible = 0.0 <= dz <= 1.0 and -300 <= dx <= width + 300 and -60 <= dy <= height + 60
            if visible:
                visible = not any(rect[0] < r[2] and r[0] < rect[2] and rect[1] < r[3] and r[1] < rect[3] for r in placed)
                if visible:
                    placed.append(rect)
            if actor.GetVisibility() != visible or actor.GetPosition() != (px, py):
                actor.SetVisibility(visible)
                actor.SetPosition(px, py)
                changed = True
        for key, actor in self.actors.items():
            if key not in live and actor.GetVisibility():
                actor.VisibilityOff()
                changed = True
        return changed

    def clear(self) -> None:
        for actor in self.actors.values():
            self.renderer.RemoveViewProp(actor)
        self.actors.clear()


def scene_label_entries(scene: Scene, prioritize=None):
    """(key, text, ascii fallback, anchor) of every enabled sensor and obstacle.

    ``prioritize`` = (kind, id) is listed first so that its label wins against overlaps.
    """
    from .model import TYPE_LABELS

    entries = []
    counters: dict = {}
    for sensor in scene.sensors:
        if sensor.enabled:
            counters[sensor.type] = counters.get(sensor.type, 0) + 1
            entries.append((f"s.{sensor.id}", sensor.name, f"{TYPE_LABELS[sensor.type]}{counters[sensor.type]}", sensor_label_anchor(sensor)))
    for i, obstacle in enumerate(o for o in scene.obstacles if o.enabled):
        entries.append((f"o.{obstacle.id}", obstacle.name, f"Obstacle {i + 1}", obstacle_label_anchor(obstacle)))
    if prioritize and prioritize[0]:
        first = f"{'s' if prioritize[0] == 'sensor' else 'o'}.{prioritize[1]}"
        entries.sort(key=lambda e: e[0] != first)
    return entries


# --------------------------------------------------------------------------------------------
# Static drawing (snapshots, command line batch mode)
# --------------------------------------------------------------------------------------------
def set_top_camera(pl, scene: Scene, half_extent: float | None = None) -> None:
    """Orthographic top view (x to the right, y up): whole analysis area, or ``half_extent`` metres around the vehicle."""
    a = scene.analysis
    if half_extent is None:
        cx, cy = (a.x_min + a.x_max) / 2.0, (a.y_min + a.y_max) / 2.0
        hx, hy = (a.x_max - a.x_min) / 2.0, (a.y_max - a.y_min) / 2.0
    else:
        cx, cy, hx, hy = scene.vehicle.x_center, 0.0, half_extent, half_extent
    width, height = pl.renderer.GetSize()
    aspect = (width / height) if height else 4.0 / 3.0
    pl.camera_position = [(cx, cy, 60.0), (cx, cy, 0.0), (0.0, 1.0, 0.0)]
    pl.camera.parallel_projection = True
    pl.camera.parallel_scale = max(hy, hx / aspect) * 1.05


ISO_POSITION = (-24.0, -30.0, 31.0)  # relative to the vehicle centre


def set_perspective_camera(pl, scene: Scene, view: str) -> None:
    vx = scene.vehicle.x_center
    position = {"iso": (vx + ISO_POSITION[0], ISO_POSITION[1], ISO_POSITION[2]),
                "side": (vx, -75.0, 3.0), "rear": (vx - 75.0, 0.0, 3.0)}[view]
    pl.camera_position = [position, (vx, 0.0, 1.0), (0.0, 0.0, 1.0)]


def apply_view(pl, scene: Scene, view: str, half_extent: float | None = None) -> None:
    """Position the camera: orthographic top view, or a perspective view (iso, side, rear)."""
    if view in ("top", "near"):
        set_top_camera(pl, scene, half_extent)
    else:
        pl.camera.parallel_projection = False
        set_perspective_camera(pl, scene, view)


def draw_scene(pl, scene: Scene, result: EvalResult | None, mode: str = "redundancy", common_ids=(), show_fov: bool = False) -> None:
    pl.set_background("white")
    add_ground(pl, scene)
    body, glass, wheels = vehicle_parts(scene.vehicle)
    pl.add_mesh(body, color=VEHICLE_COLOR, show_edges=True, edge_color="#475569", line_width=1.5, pickable=False)
    pl.add_mesh(glass, color="#1e293b", opacity=0.9, pickable=False)
    for wheel in wheels:
        pl.add_mesh(wheel, color="#1f2937", pickable=False)
    if result is not None:
        add_coverage(pl, result, mode, common_ids)
    for obstacle in scene.obstacles:
        if obstacle.enabled:
            pl.add_mesh(obstacle_mesh(obstacle), color=obstacle.color, opacity=0.92, show_edges=True, edge_color="#0f172a", pickable=False)
    for sensor in scene.sensors:
        if not sensor.enabled:
            continue
        if show_fov:
            for mesh in sensor_fov_meshes(sensor):
                pl.add_mesh(mesh, color=sensor.color, opacity=0.15, pickable=False, culling=True)
        pl.add_mesh(sensor_body_mesh(sensor), color=sensor.color, edge_color="white", line_width=1.5, smooth_shading=True,
                    pickable=False)
        stem = sensor_stem(sensor)
        if stem is not None:
            pl.add_mesh(stem, color=sensor.color, line_width=1.5, pickable=False)


def render_snapshot(scene: Scene, result: EvalResult | None, path: str, view: str = "top", mode: str = "redundancy",
                    common_ids=(), show_fov: bool = False, size=(1600, 1200), legend: bool = True, font: str | None = None) -> None:
    """Render the scene off-screen to a PNG (view: top, near = top view around the vehicle, iso, side, rear)."""
    pl = pv.Plotter(off_screen=True, window_size=size)
    draw_scene(pl, scene, result, mode, common_ids, show_fov)
    pl.enable_depth_peeling(4, 0.0)
    pl.render()
    apply_view(pl, scene, view, 12.5 if view == "near" else None)
    pl.add_axes(line_width=2)
    pl.render()
    labels = LabelLayer(pl.renderer, font)
    labels.update(scene_label_entries(scene))
    if legend and font:
        y = size[1] - 30
        for text, color in LEGENDS[mode]:
            actor = vtk.vtkTextActor()
            actor.SetInput(("\u25a0 " if color else "") + text)
            prop = actor.GetTextProperty()
            prop.SetFontSize(18)
            prop.SetFontFamily(vtk.VTK_FONT_FILE)
            prop.SetFontFile(font)
            prop.SetColor(*(color or (0.2, 0.2, 0.2)))
            prop.SetBackgroundColor(1.0, 1.0, 1.0)
            prop.SetBackgroundOpacity(0.8)
            actor.SetPosition(24, y)
            pl.renderer.AddViewProp(actor)
            y -= 28
    pl.screenshot(path)
    pl.close()
