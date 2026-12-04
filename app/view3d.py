"""Interactive 3D view: incremental scene rendering, picking, drag & drop and keyboard nudging.

Mouse: left-drag on empty space orbits, wheel zooms; press a sensor / obstacle to select and drag it.
Modifier keys while dragging: Ctrl = x only, Shift = y only, Ctrl+Shift = height (sensors only).

Performance rules, from measurements on the WSLg / Mesa D3D12 stack (1680x980 window):
  * presenting a frame costs ~6 ms before anything is drawn, every visible actor adds ~0.06 ms
    (translucent ones ~0.13 ms) and depth peeling doubles the frame -> one coalesced render per
    operation instead of one per actor, few actors, no depth peeling;
  * the coverage map is a single textured quad whose pixels are rewritten in place;
  * moved objects are translated with AddPosition instead of being rebuilt;
  * while the camera is moved the FoV volumes and the labels are hidden and restored shortly after.
"""
from __future__ import annotations

import dataclasses
import math
import time
from functools import partial

import numpy as np
import pyvista as pv
import vtk
from pyvista.core.utilities.misc import try_callback
from PySide6 import QtCore, QtWidgets
from pyvistaqt import BackgroundPlotter
from pyvistaqt.plotting import QtInteractor

from . import render
from .evaluate import EvalResult
from .model import Pose, Scene

# one-key shortcuts of VTK's camera style that would surprise the user (q/e quit, w/s wireframe, p pick, ...)
_BLOCKED_KEYS = set("qQeEpPwWsS3oOuUlLnN+-")

# (dx, dy, dz) in move steps, (dyaw, dpitch) in degrees
_NUDGES = {
    "Right": (1, 0, 0, 0, 0), "Left": (-1, 0, 0, 0, 0), "Up": (0, 1, 0, 0, 0), "Down": (0, -1, 0, 0, 0),
    "Prior": (0, 0, 1, 0, 0), "Next": (0, 0, -1, 0, 0),
    "a": (0, 0, 0, 5, 0), "d": (0, 0, 0, -5, 0), "t": (0, 0, 0, 0, 5), "g": (0, 0, 0, 0, -5),
    "A": (0, 0, 0, 1, 0), "D": (0, 0, 0, -1, 0), "T": (0, 0, 0, 0, 1), "G": (0, 0, 0, 0, -1),
}


def _shape_signature(obj) -> str:
    """repr() of the object with its position zeroed: equal signatures mean "only translated"."""
    pose = obj.pose
    return repr(dataclasses.replace(obj, pose=Pose(0.0, 0.0, 0.0, pose.yaw, pose.pitch, pose.roll)))


def _keyboard_modifiers():
    """Modifier keys currently held down (kept as a function so tests can substitute them)."""
    return QtWidgets.QApplication.keyboardModifiers()


class SceneView(BackgroundPlotter):
    """3D window embedded in the main window. Every slot runs on the Qt main thread."""

    selectionChanged = QtCore.Signal(str, str)  # kind ('sensor' | 'obstacle' | ''), id
    editBeginning = QtCore.Signal(str, str, bool)  # kind, id, coalesce with the previous undo step
    objectMoved = QtCore.Signal(str, str)  # pose changed: preview recompute
    editCommitted = QtCore.Signal(str, str)  # drag released / nudge applied: full recompute
    deleteRequested = QtCore.Signal(str, str)
    cursorMoved = QtCore.Signal(float, float)

    HANDLE_PX = 20
    PICK_TOLERANCE = 0.01  # fraction of the window: clicks this close to an object still count as hits
    Z_MIN, Z_MAX = 0.05, 12.0
    LOD_DELAY_MS = 160  # FoV volumes and labels come back this long after the last camera interaction
    MARKER, MARKER_SELECTED = 0.10, 0.17
    FOV_OPACITY, FOV_OPACITY_SELECTED = 0.07, 0.28

    def __init__(self, parent=None):
        super().__init__(show=False, toolbar=False, menu_bar=False, editor=False,
                         allow_quit_keypress=False, multi_samples=4, auto_update=False)
        self.setParent(parent)
        self.scene: Scene | None = None
        self.result: EvalResult | None = None
        self.coverage_mode = "redundancy"
        self.common_ids: set = set()
        self.show_fov = True
        self.show_coverage = True
        self.show_labels = True
        self.cjk_font = render.find_cjk_font()

        self._actors: dict = {}  # actor name -> Actor
        self._pick_map: dict = {}  # Actor -> (kind, id)
        self._objects: dict = {}  # (kind, id) -> drawing record, see _register()
        self._vehicle_signature = None
        self._ground_signature = None
        self._coverage = render.CoverageOverlay()
        self._selection = (None, None)
        self._drag = None
        self._camera_ready = False
        self._camera_press = False  # left button is down on empty space (orbiting)
        self._style = None
        self._style_armed = False
        self._last_cursor = 0.0
        self._lod = None  # None | "camera" | "object": interaction that temporarily hides expensive actors
        self._picker = vtk.vtkCellPicker()
        self._picker.SetTolerance(self.PICK_TOLERANCE)
        self._coord = vtk.vtkCoordinate()
        self._labels = render.LabelLayer(self.renderer, self.cjk_font)

        self._render_timer = QtCore.QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(0)
        self._render_timer.timeout.connect(self.render)
        self._lod_timer = QtCore.QTimer(self)
        self._lod_timer.setSingleShot(True)
        self._lod_timer.setInterval(self.LOD_DELAY_MS)
        self._lod_timer.timeout.connect(self._end_lod)
        self._label_timer = QtCore.QTimer(self)
        self._label_timer.setInterval(80)
        self._label_timer.timeout.connect(self._update_labels)

        self.set_background("white")
        self.add_axes(line_width=2)
        self._install_style()
        self._install_handlers()
        self._label_timer.start()

    # ------------------------------------------------------------------ set-up
    def _install_style(self):
        """Take over the left-button handling of pyvista's camera style.

        VTK forwards mouse events to the style's own observers instead of calling Python overrides of
        OnLeftButtonDown. pyvista's observers hand every left press to the trackball camera, which then grabs
        the focus and swallows all mouse moves until the release. Our observers do the same, except for a
        press that drags an object (``_drag`` is already set, our interactor observer runs first).
        """
        style = self.iren.style
        self._style = style
        self._style_armed = False
        trackball = next(c for c in type(style).__mro__ if c.__name__.startswith("vtkInteractorStyle"))
        style.remove_observers()
        style.add_observer("LeftButtonPressEvent", partial(try_callback, self._style_press, trackball))
        style.add_observer("LeftButtonReleaseEvent", partial(try_callback, self._style_release, trackball))

    def _style_press(self, trackball, *_args):
        self._style_armed = self._drag is None
        if self._style_armed:
            trackball.OnLeftButtonDown(self._style)

    def _style_release(self, trackball, *_args):
        if self._style_armed:
            self._style_armed = False
            trackball.OnLeftButtonUp(self._style)

    def showEvent(self, event):
        super().showEvent(event)
        # synthetic events (self test) never reach Qt's initialisation path
        if self._style is not None and not self._style.GetEnabled():
            self._style.SetEnabled(1)

    def _install_handlers(self):
        # Priority 0.5 puts these before the camera style (priority 0): the drag is already active
        # when _style_press runs, so the style ignores that press.
        interactor = self.iren.interactor
        for event, handler in (("LeftButtonPressEvent", self._on_left_down), ("LeftButtonReleaseEvent", self._on_left_up),
                               ("MouseMoveEvent", self._on_mouse_move), ("KeyPressEvent", self._on_key)):
            interactor.AddObserver(event, handler, 0.5)
        interactor.AddObserver("MouseWheelForwardEvent", self._on_wheel)
        interactor.AddObserver("MouseWheelBackwardEvent", self._on_wheel)

    def keyPressEvent(self, event):
        text = event.text()
        if text and text[0] in _BLOCKED_KEYS:
            return  # VTK's one-key shortcuts: quit, wireframe, pick, stereo, ...
        super().keyPressEvent(event)

    def shutdown(self):
        """Release VTK/Qt resources; call once before the main window closes."""
        self._drag = None
        for timer in (self._render_timer, self._lod_timer, self._label_timer):
            timer.stop()
        self._labels.clear()
        QtInteractor.close(self)

    # ------------------------------------------------------------------ actor bookkeeping
    def _add(self, name, mesh, pick_target=None, **kw):
        kw["render"] = False  # the caller coalesces all changes into a single render
        actor = self.add_mesh(mesh, pickable=pick_target is not None, name=name, **kw)
        self._actors[name] = actor
        if pick_target is not None:
            self._pick_map[actor] = pick_target
        return actor

    def _remove(self, *names):
        for name in names:
            actor = self._actors.pop(name, None)
            if actor is not None:
                self._pick_map.pop(actor, None)
                self.remove_actor(name, render=False)

    def _remove_prefix(self, prefix: str):
        for name in [n for n in self._actors if n.startswith(prefix)]:
            self._remove(name)

    def _render_soon(self):
        """Render once the current batch of changes is complete (many calls -> one frame)."""
        self._render_timer.start(0)

    # ------------------------------------------------------------------ scene synchronisation
    def set_scene(self, scene: Scene):
        self.scene = scene
        self.rebuild()

    def rebuild(self):
        """Draw everything from scratch (start-up only; later changes go through sync_scene())."""
        self._remove(*list(self._actors))
        self._objects.clear()
        self._vehicle_signature = None
        self._ground_signature = None
        self.sync_scene()
        if not self._camera_ready:
            self._camera_ready = True
            self.apply_view("iso")
        self._update_labels(force=True)
        self.render()

    def sync_scene(self):
        """Draw only what changed since the last call (added / removed / edited objects, vehicle, ground)."""
        scene = self.scene
        before = set(self._actors)
        vehicle_signature, ground_signature = self._vehicle_signature, self._ground_signature
        live = set()
        for sensor in scene.sensors:
            live.add(("sensor", sensor.id))
            self._sync_object("sensor", sensor)
        for obstacle in scene.obstacles:
            live.add(("obstacle", obstacle.id))
            self._sync_object("obstacle", obstacle)
        for key in [k for k in self._objects if k not in live]:
            self._forget_object(key)
        a = scene.analysis
        if self._ground_key() != ground_signature:
            self._draw_ground()
        if repr(scene.vehicle) != vehicle_signature:
            self._draw_vehicle()
        if self.result is not None and "coverage" not in self._actors:
            self._update_coverage()  # only after rebuild(); otherwise the next result refreshes the pixels
        self._update_labels(force=set(self._actors) != before)
        if set(self._actors) != before or self._vehicle_signature != vehicle_signature or self._ground_signature != ground_signature:
            self._render_soon()

    def _sync_object(self, kind, obj):
        key = (kind, obj.id)
        if not obj.enabled:
            self._forget_object(key)
            return
        entry = self._objects.get(key)
        if entry is None or entry["signature"] != repr(obj):
            self._update_object(kind, obj, entry)

    def _update_object(self, kind, obj, entry):
        """Bring the drawing of ``obj`` in line with its state; a pure translation only moves the actors."""
        if entry is not None and entry["shape"] == _shape_signature(obj):
            dx, dy, dz = (obj.pose.x - entry["pose"][0], obj.pose.y - entry["pose"][1], obj.pose.z - entry["pose"][2])
            if dz == 0.0:
                for actor, _follows_z in entry["movable"]:
                    actor.AddPosition(dx, dy, 0.0)
                entry["signature"], entry["pose"] = repr(obj), (obj.pose.x, obj.pose.y, obj.pose.z)
                return
        self._draw_sensor(obj) if kind == "sensor" else self._draw_obstacle(obj)

    def _register(self, key, obj, names, movable, fov=(), body=None):
        self._objects[key] = {
            "signature": repr(obj), "shape": _shape_signature(obj), "pose": (obj.pose.x, obj.pose.y, obj.pose.z),
            "names": names, "movable": movable, "fov": list(fov), "body": body,
        }

    def _forget_object(self, key):
        entry = self._objects.pop(key, None)
        if entry is not None:
            self._remove(*entry["names"])

    def refresh_object(self, kind: str, obj_id: str):
        obj = self.scene.find(kind, obj_id)
        if obj is None or not obj.enabled:
            self._forget_object((kind, obj_id))
        else:
            self._sync_object(kind, obj)
        self._render_soon()

    def refresh_vehicle(self):
        self._draw_vehicle()
        self._render_soon()

    def _draw_vehicle(self):
        self._remove_prefix("vehicle.")
        body, glass, wheels = render.vehicle_parts(self.scene.vehicle)
        self._add("vehicle.body", body, color=render.VEHICLE_COLOR, show_edges=True, edge_color="#475569", line_width=1.5)
        self._add("vehicle.glass", glass, color="#1e293b", opacity=0.9)
        for i, wheel in enumerate(wheels):
            self._add(f"vehicle.wheel{i}", wheel, color="#1f2937")
        self._vehicle_signature = repr(self.scene.vehicle)

    def _ground_key(self):
        a = self.scene.analysis
        return (round(a.x_min, 3), round(a.x_max, 3), round(a.y_min, 3), round(a.y_max, 3))

    def _draw_ground(self):
        self._remove("ground.grid", "ground.outline")
        render.add_ground(self, self.scene)
        for name in ("ground.grid", "ground.outline"):
            self._actors[name] = self.renderer.actors[name]
        self._ground_signature = self._ground_key()

    def refresh_ground(self):
        self._draw_ground()
        self._render_soon()

    def _draw_sensor(self, sensor):
        key = ("sensor", sensor.id)
        selected = self._selection == key
        sid = sensor.id
        self._forget_object(key)
        names, movable, fov_names = [], [], []
        fov_visible = self._fov_visible(key)
        if self.show_fov:
            for i, mesh in enumerate(render.sensor_fov_meshes(sensor)):
                name = f"fov.{sid}.{i}"
                actor = self._add(name, mesh, color=sensor.color,
                                  opacity=self.FOV_OPACITY_SELECTED if selected else self.FOV_OPACITY, culling=True)
                actor.SetVisibility(1 if fov_visible else 0)
                names.append(name)
                fov_names.append(name)
                movable.append((actor, True))
        body_name = f"body.{sid}"
        body = self._add(body_name, render.sensor_body_mesh(sensor, self.MARKER_SELECTED if selected else self.MARKER),
                         ("sensor", sid), color=sensor.color, edge_color="black" if selected else "white",
                         line_width=2, smooth_shading=True)
        names.append(body_name)
        movable.append((body, True))
        stem = render.sensor_stem(sensor)
        if stem is not None:
            name = f"stem.{sid}"
            movable.append((self._add(name, stem, ("sensor", sid), color=sensor.color, line_width=2, opacity=0.7), True))
            names.append(name)
        self._register(key, sensor, names, movable, fov_names, body_name)

    def _draw_obstacle(self, obstacle):
        key = ("obstacle", obstacle.id)
        selected = self._selection == key
        oid = obstacle.id
        self._forget_object(key)
        actor = self._add(f"obs.{oid}", render.obstacle_mesh(obstacle), ("obstacle", oid), color=obstacle.color, opacity=0.92,
                          show_edges=True, edge_color="#facc15" if selected else "#0f172a", line_width=3 if selected else 1.2)
        names, movable = [f"obs.{oid}"], [(actor, True)]
        if selected:
            names.append(f"handle.{oid}")
            movable.append((self._add_handle(obstacle), True))
        self._register(key, obstacle, names, movable)

    def _add_handle(self, obstacle):
        return self._add(f"handle.{obstacle.id}", pv.Sphere(0.18, center=render.handle_position(self.scene, "obstacle", obstacle.id)),
                         color="white", edge_color="black", line_width=2, smooth_shading=True)

    # ------------------------------------------------------------------ coverage overlay, layers, level of detail
    def set_result(self, result: EvalResult | None):
        self.result = result
        self._update_coverage()

    def set_coverage_options(self, mode: str | None = None, common_ids=None, show: bool | None = None):
        changed = False
        if mode and mode != self.coverage_mode:
            self.coverage_mode = mode
            changed = True
        if common_ids is not None and set(common_ids) != self.common_ids:
            self.common_ids = set(common_ids)
            changed = True
        if show is not None and show != self.show_coverage:
            self.show_coverage = show
            changed = True
        if changed:
            self._update_coverage()

    def _update_coverage(self):
        actor = self._actors.get("coverage")
        if self.result is None:
            self._remove("coverage")
        else:
            if self._coverage.set_grid(self.result.grid) or actor is None:
                self._remove("coverage")
                actor = self._add("coverage", self._coverage.plane, texture=self._coverage.texture, color="white", lighting=False)
            focus = self._selection[1] if self._selection[0] == "sensor" else None
            self._coverage.set_colors(render.coverage_colors(self.result, self.coverage_mode, self.common_ids, focus))
            actor.SetVisibility(1 if self.show_coverage else 0)
        self._render_soon()

    def set_fov_visible(self, show: bool):
        self.show_fov = show
        if self.scene is not None:
            self._apply_fov_visibility()
            self._render_soon()

    def _fov_visible(self, key) -> bool:
        if not self.show_fov:
            return False
        if self._lod is None:
            return True
        return self._lod == "object" and key == self._selection  # while dragging only the dragged sensor keeps its volume

    def _apply_fov_visibility(self):
        for key, entry in self._objects.items():
            if key[0] == "sensor":
                visible = 1 if self._fov_visible(key) else 0
                for name in entry["fov"]:
                    self._actors[name].SetVisibility(visible)

    def _begin_lod(self, what):
        """Hide the expensive actors while the user is moving the camera or an object."""
        if self._lod == what:
            return
        self._lod = what
        self._apply_fov_visibility()
        self._update_labels(force=True)

    def _end_lod(self):
        self._lod = None
        self._apply_fov_visibility()
        self._update_labels(force=True)

    def set_labels_visible(self, show: bool):
        self.show_labels = show
        if self.scene is not None:
            self._update_labels(force=True)

    def _update_labels(self, force: bool = False):
        if self.scene is None:
            return
        shown = self.show_labels and self._lod != "camera"  # while orbiting they would lag behind anyway
        entries = render.scene_label_entries(self.scene, self._selection) if shown else []
        changed = self._labels.update(entries)
        if changed or force:
            self._render_soon()

    def apply_view(self, name: str):
        render.apply_view(self, self.scene, name)
        self.render()

    def snapshot(self, path: str):
        self.render()
        self.screenshot(path)

    # ------------------------------------------------------------------ selection
    def selection(self):
        return self._selection

    def set_selection(self, kind, obj_id):
        new = (kind or None, obj_id or None)
        if new == self._selection:
            return
        old = self._selection
        self._selection = new
        for k, i in (old, new):
            if k in ("sensor", "obstacle"):
                self._update_highlight(k, i)
        if self.coverage_mode in ("common", "blind"):
            self._update_coverage()
        self._update_labels(force=True)
        self._render_soon()
        self.selectionChanged.emit(kind or "", obj_id or "")

    def _update_highlight(self, kind, obj_id):
        """Selected sensors get a bigger marker and a more opaque volume, obstacles a yellow outline."""
        entry = self._objects.get((kind, obj_id))
        if entry is None:
            return
        obj = self.scene.find(kind, obj_id)
        if obj is None or not obj.enabled:  # deleted / disabled before the scene was synced
            self._forget_object((kind, obj_id))
            return
        selected = self._selection == (kind, obj_id)
        if kind == "sensor":
            for name in entry["fov"]:
                self._actors[name].GetProperty().SetOpacity(self.FOV_OPACITY_SELECTED if selected else self.FOV_OPACITY)
            old = self._actors.get(entry["body"])
            self._remove(entry["body"])
            body = self._add(entry["body"], render.sensor_body_mesh(obj, self.MARKER_SELECTED if selected else self.MARKER),
                             ("sensor", obj_id), color=obj.color, edge_color="black" if selected else "white",
                             line_width=2, smooth_shading=True)
            entry["movable"] = [(a, follows) for a, follows in entry["movable"] if a is not old] + [(body, True)]
        else:
            prop = self._actors[f"obs.{obj_id}"].GetProperty()
            prop.SetEdgeColor(*render.hex_to_rgb("#facc15" if selected else "#0f172a"))
            prop.SetLineWidth(3 if selected else 1.2)
            handle_name = f"handle.{obj_id}"
            if selected and handle_name not in self._actors:
                entry["names"].append(handle_name)
                entry["movable"].append((self._add_handle(obj), True))
            elif not selected and handle_name in self._actors:
                handle = self._actors[handle_name]
                self._remove(handle_name)
                entry["names"].remove(handle_name)
                entry["movable"] = [(a, follows) for a, follows in entry["movable"] if a is not handle]

    def _pick(self, x, y):
        """Object under the mouse. An object hit right at the click wins over one that is merely nearby:
           the loose tolerance alone let a thin sensor stem passing within a few pixels steal the click."""
        for tolerance in (0.002, self.PICK_TOLERANCE):
            self._picker.SetTolerance(tolerance)
            self._picker.Pick(x, y, 0.0, self.renderer)
            kind, obj_id = self._pick_map.get(self._picker.GetActor(), (None, None))
            if kind:
                return kind, obj_id
        return None, None

    # ------------------------------------------------------------------ coordinates
    def _to_display(self, world) -> np.ndarray:
        """(x, y, depth) in display coordinates; depth is in [0, 1] only for points in front of the camera."""
        ren = self.renderer
        ren.SetWorldPoint(*[float(v) for v in world], 1.0)
        ren.WorldToDisplay()
        return np.array(ren.GetDisplayPoint(), dtype=float)

    def _ray(self, x, y):
        """World-space ray (point on the near plane, direction) through display position (x, y)."""
        c = self._coord
        c.SetCoordinateSystemToDisplay()
        c.SetValue(float(x), float(y), 0.0)
        p0 = np.array(c.GetComputedWorldValue(self.renderer), dtype=float)
        c.SetValue(float(x), float(y), 1.0)
        p1 = np.array(c.GetComputedWorldValue(self.renderer), dtype=float)
        return p0, p1 - p0

    def _hit_plane(self, x, y, point, normal):
        """World point where the mouse ray crosses the plane, None when parallel to it."""
        p0, d = self._ray(x, y)
        n = np.asarray(normal, dtype=float)
        denom = float(d @ n)
        if abs(denom) < 1e-9:
            return None
        return p0 + d * (float((np.asarray(point, dtype=float) - p0) @ n) / denom)

    def _view_normal(self) -> np.ndarray:
        focal, position = np.array(self.camera.focal_point), np.array(self.camera.position)
        n = focal - position
        n[2] = 0.0
        return n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-6 else np.array([0.0, 1.0, 0.0])

    def _over_handle(self, x, y) -> bool:
        pos = render.handle_position(self.scene, self._selection[0], self._selection[1])
        if pos is None:
            return False
        d = self._to_display(pos)
        return d[2] <= 1.0 and math.hypot(d[0] - x, d[1] - y) <= self.HANDLE_PX

    # ------------------------------------------------------------------ mouse
    def _on_left_down(self, *_args):
        x, y = self.iren.get_event_position()
        kind, obj_id = self._selection
        if kind and self._over_handle(x, y):
            self._begin_lod("object")
            self._start_drag(x, y, kind, obj_id)
            return
        kind, obj_id = self._pick(x, y)
        if kind:
            self.set_selection(kind, obj_id)
            self._begin_lod("object")
            self._start_drag(x, y, kind, obj_id)
        else:
            self.set_selection(None, None)
            self._camera_press = True

    def _on_left_up(self, *_args):
        self._camera_press = False
        if self._drag:
            kind, obj_id = self._drag["kind"], self._drag["id"]
            self._drag = None
            self.editCommitted.emit(kind, obj_id)
        if self._lod is not None:
            self._lod_timer.start()

    def _on_wheel(self, *_args):
        self._begin_lod("camera")
        self._lod_timer.start()

    def _start_drag(self, x, y, kind, obj_id):
        obj = self.scene.find(kind, obj_id)
        if obj is None:
            return
        mods = _keyboard_modifiers()
        ctrl = bool(mods & QtCore.Qt.ControlModifier)
        shift = bool(mods & QtCore.Qt.ShiftModifier)
        vertical = ctrl and shift and kind == "sensor"
        self._drag = {
            "kind": kind, "id": obj_id, "ctrl": ctrl, "shift": shift, "vertical": vertical,
            "plane_z": obj.pose.z, "grab": np.zeros(2), "grab_z": 0.0, "normal": self._view_normal(),
        }
        if vertical:
            hit = self._hit_plane(x, y, obj.pose.origin(), self._drag["normal"])
            self._drag["grab_z"] = obj.pose.z - hit[2] if hit is not None else 0.0
        else:
            hit = self._hit_plane(x, y, (obj.pose.x, obj.pose.y, obj.pose.z), (0.0, 0.0, 1.0))
            if hit is not None:
                self._drag["grab"] = np.array([obj.pose.x, obj.pose.y]) - hit[:2]
        # no undo step yet: a plain click only selects, the step opens with the first real movement

    def _on_mouse_move(self, *_args):
        x, y = self.iren.get_event_position()
        drag = self._drag
        if not drag:
            if self._camera_press:
                self._begin_lod("camera")
            now = time.perf_counter()
            if now - self._last_cursor > 0.08:
                self._last_cursor = now
                hit = self._hit_plane(x, y, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
                if hit is not None:
                    self.cursorMoved.emit(float(hit[0]), float(hit[1]))
            return
        obj = self.scene.find(drag["kind"], drag["id"])
        if obj is None:
            self._drag = None
            return
        if not drag.get("begun"):
            drag["begun"] = True
            self.editBeginning.emit(drag["kind"], drag["id"], False)
        if drag["vertical"]:
            hit = self._hit_plane(x, y, obj.pose.origin(), drag["normal"])
            if hit is not None:
                obj.pose.z = float(np.clip(hit[2] + drag["grab_z"], self.Z_MIN, self.Z_MAX))
        else:
            hit = self._hit_plane(x, y, (obj.pose.x, obj.pose.y, drag["plane_z"]), (0.0, 0.0, 1.0))
            if hit is None:
                return
            nx, ny = hit[0] + drag["grab"][0], hit[1] + drag["grab"][1]
            if drag["ctrl"] and not drag["shift"]:
                obj.pose.x = float(nx)
            elif drag["shift"] and not drag["ctrl"]:
                obj.pose.y = float(ny)
            else:
                obj.pose.x, obj.pose.y = float(nx), float(ny)
        self.refresh_object(drag["kind"], drag["id"])
        self.objectMoved.emit(drag["kind"], drag["id"])

    # ------------------------------------------------------------------ keyboard
    def _on_key(self, *_args):
        key = self.iren.interactor.GetKeySym()
        kind, obj_id = self._selection
        if key == "Escape":
            self.set_selection(None, None)
            return
        if not kind:
            return
        if key in ("Delete", "Backspace"):
            self.deleteRequested.emit(kind, obj_id)
            return
        if key not in _NUDGES:
            return
        obj = self.scene.find(kind, obj_id)
        if obj is None:
            return
        mods = _keyboard_modifiers()
        step = 0.5 if mods & QtCore.Qt.ControlModifier else 0.1
        mx, my, mz, dyaw, dpitch = _NUDGES[key]
        if kind == "obstacle":
            mz = dpitch = 0
        self.editBeginning.emit(kind, obj_id, True)
        obj.pose.x, obj.pose.y = obj.pose.x + mx * step, obj.pose.y + my * step
        obj.pose.z = float(np.clip(obj.pose.z + mz * step, 0.0, self.Z_MAX))
        obj.pose.yaw = float(((obj.pose.yaw + dyaw + 180.0) % 360.0) - 180.0)
        obj.pose.pitch = float(np.clip(obj.pose.pitch + dpitch, -90.0, 90.0))
        self.refresh_object(kind, obj_id)
        self.objectMoved.emit(kind, obj_id)
        self.editCommitted.emit(kind, obj_id)
