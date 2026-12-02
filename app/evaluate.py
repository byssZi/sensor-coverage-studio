"""Coverage evaluation on a ground grid and the metrics derived from it."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import geometry as geo
from .model import SENSOR_TYPES, TYPE_LABELS, Scene, Target

REGION_NAMES = ("前", "左前", "左", "左后", "后", "右后", "右", "右前")


@dataclass
class Grid:
    """Cell-centre coordinates of the analysis area; flat cell index = iy * nx + ix."""

    res: float
    x0: float
    y0: float
    nx: int
    ny: int
    X: np.ndarray  # (ny, nx)
    Y: np.ndarray  # (ny, nx)

    @property
    def x_range(self):
        return (self.x0, self.x0 + self.nx * self.res)

    @property
    def y_range(self):
        return (self.y0, self.y0 + self.ny * self.res)


def make_grid(a, res: float) -> Grid:
    # the tiny tolerance keeps exact multiples (3.3 / 0.3 == 11.000...002) on the intended side
    x0, y0 = math.floor(a.x_min / res + 1e-9) * res, math.floor(a.y_min / res + 1e-9) * res
    x1, y1 = math.ceil(a.x_max / res - 1e-9) * res, math.ceil(a.y_max / res - 1e-9) * res
    nx = max(1, int(round((x1 - x0) / res)))
    ny = max(1, int(round((y1 - y0) / res)))
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * res, y0 + (np.arange(ny) + 0.5) * res)
    return Grid(res, x0, y0, nx, ny, X, Y)


def target_samples(target: Target | None, a, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Sample points of the detection target standing in every cell, shape (K, N, 3)."""
    x, y = X.ravel(), Y.ravel()
    n = x.size
    if target is None or (target.width <= 0 and target.height <= 0):
        return np.column_stack([x, y, np.full(n, a.point_height)])[None]
    w, h = target.width, target.height
    centre = np.column_stack([x, y, np.full(n, h / 2.0)])
    if not a.multi_sample:
        return centre[None]
    top = np.column_stack([x, y, np.full(n, h)])
    sides = [
        np.column_stack([x + sx * w / 2.0, y + sy * w / 2.0, np.full(n, h / 2.0)])
        for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1))
    ]
    return np.stack([centre, top] + sides)


def _camera_max_range(sensor, target: Target | None) -> float:
    r_max = sensor.range_max
    if target is not None and target.width > 0 and target.height > 0 and sensor.min_pixels > 0:
        f_px = (sensor.image_width / 2.0) / math.tan(sensor.hfov * geo.DEG / 2.0)
        r_max = min(r_max, f_px * target.width / sensor.min_pixels, f_px * target.height / sensor.min_pixels)
    return r_max


def _beam_max_range(sensor, beam, target: Target | None) -> float:
    """Maximum range of one lobe for ``target`` (never beyond the lobe's geometric range)."""
    has_size = target is not None and target.width > 0 and target.height > 0
    r_max = beam.range_max
    if sensor.type == "radar" and target is not None and target.rcs and sensor.rcs_ref > 0:
        r_max = min(r_max, beam.range_max * (target.rcs / sensor.rcs_ref) ** 0.25)
    if sensor.type == "lidar" and has_size and sensor.min_points > 0 and sensor.h_res > 0 and sensor.v_res > 0:
        solid = sensor.h_res * geo.DEG * sensor.v_res * geo.DEG
        r_max = min(r_max, math.sqrt(target.width * target.height / (sensor.min_points * solid)))
    return r_max


def effective_ranges(sensor, target: Target | None) -> list:
    """[(lobe name, effective max range for ``target``, geometric max range)] of a sensor."""
    if sensor.type == "camera":
        return [("视锥", _camera_max_range(sensor, target), sensor.range_max)]
    return [(beam.name, _beam_max_range(sensor, beam, target), beam.range_max) for beam in sensor.beams]


def sensor_fov_mask(sensor, pts: np.ndarray, target: Target | None) -> np.ndarray:
    """Points (vehicle frame) that fall inside the sensing volume of ``sensor``.

    Type specific limits on top of the pure geometry:
      * camera  - range limited by the number of pixels the target covers (``min_pixels``)
      * lidar   - range limited by the number of points falling on the target (``min_points``)
      * radar   - beam range scales with target RCS: R = R_ref * (rcs / rcs_ref) ** 0.25, capped at R_ref
    """
    origin, R = sensor.pose.frame()
    local = geo.to_local(pts, origin, R)

    if sensor.type == "camera":
        return geo.camera_mask(local, sensor.hfov, sensor.vfov(), sensor.range_min, _camera_max_range(sensor, target))

    mask = np.zeros(pts.shape[0], dtype=bool)
    for beam in sensor.beams:
        r_max = _beam_max_range(sensor, beam, target)
        if r_max <= sensor.range_min:
            continue
        mask |= geo.wedge_mask(local, beam.az_center, beam.az_fov, beam.el_center, beam.el_fov, sensor.range_min, r_max)
    return mask


def rect_distance(X: np.ndarray, Y: np.ndarray, bounds) -> np.ndarray:
    """Distance from 2D points to an axis-aligned rectangle (0 inside)."""
    x_min, x_max, y_min, y_max = bounds[:4]
    dx = np.maximum(np.maximum(x_min - X, X - x_max), 0.0)
    dy = np.maximum(np.maximum(y_min - Y, Y - y_max), 0.0)
    return np.hypot(dx, dy)


def region_index(X: np.ndarray, Y: np.ndarray, centre_x: float) -> np.ndarray:
    """One of eight 45-degree sectors around the vehicle centre, see REGION_NAMES."""
    theta = np.degrees(np.arctan2(Y, X - centre_x))
    return (np.floor((theta + 22.5) / 45.0).astype(np.int64)) % 8


@dataclass
class EvalResult:
    grid: Grid
    sensor_ids: list
    sensor_names: list
    sensor_types: list
    target_label: str
    valid: np.ndarray  # (N,) outside the vehicle and obstacle footprints
    region: np.ndarray  # (N,) int8 0..7, -1 when invalid
    near: np.ndarray  # (N,) inside the near-field band
    in_fov: np.ndarray  # (S, N) target inside the FoV, occlusion ignored
    det: np.ndarray  # (S, N) detected: inside the FoV and line of sight free
    det_no_obs: np.ndarray  # (S, N) detected when obstacles are ignored
    vehicle_blocked: np.ndarray  # (S, N) inside the FoV, blocked by the ego vehicle
    obstacle_blocked: np.ndarray  # (S, N) visible without obstacles, blocked by an obstacle
    count: np.ndarray  # (N,) number of sensors detecting the cell
    type_count: np.ndarray  # (N,) number of sensor types detecting the cell
    elapsed_ms: float = 0.0
    warnings: list = field(default_factory=list)

    @property
    def covered(self) -> np.ndarray:
        return self.det.any(axis=0)

    def sensor_index(self, sensor_id: str) -> int:
        return self.sensor_ids.index(sensor_id) if sensor_id in self.sensor_ids else -1


def evaluate(scene: Scene, res: float | None = None) -> EvalResult:
    """Evaluate the coverage of every enabled sensor over the analysis grid."""
    t_start = time.perf_counter()
    a = scene.analysis
    res = float(a.grid_res if res is None else res)
    if res <= 0:
        raise ValueError("grid resolution must be positive")
    grid = make_grid(a, res)
    target = a.get_target()
    sensors = [s for s in scene.sensors if s.enabled]
    vehicle_box = scene.vehicle.box()
    obstacle_boxes = [o.box() for o in scene.obstacles if o.enabled]

    n = grid.nx * grid.ny
    valid = ~geo.box_contains_xy(vehicle_box, grid.X, grid.Y)
    for box in obstacle_boxes:
        valid &= ~geo.box_contains_xy(box, grid.X, grid.Y)
    valid = valid.ravel()
    near = (rect_distance(grid.X, grid.Y, scene.vehicle.bounds()) <= a.near_field_dist).ravel()
    region = region_index(grid.X, grid.Y, scene.vehicle.x_center).ravel().astype(np.int8)
    region[~valid] = -1

    pts = target_samples(target, a, grid.X, grid.Y)
    k = pts.shape[0]
    pts = pts.reshape(-1, 3)

    shape = (len(sensors), n)
    in_fov, det, det_no_obs = np.zeros(shape, bool), np.zeros(shape, bool), np.zeros(shape, bool)
    for i, sensor in enumerate(sensors):
        fov_flat = sensor_fov_mask(sensor, pts, target)
        idx = np.nonzero(fov_flat)[0]
        vis_all_full = np.ones((k, n), bool)
        vis_veh_full = np.ones((k, n), bool)
        if idx.size:
            origin, _ = sensor.pose.frame()
            sub = pts[idx]
            vis_veh = geo.line_of_sight(origin, sub, [vehicle_box])
            boxes = [vehicle_box]
            if sensor.type != "radar":
                boxes += obstacle_boxes
            else:
                boxes += [b for b in obstacle_boxes if not b.radar_transparent]
            vis_all = geo.line_of_sight(origin, sub, boxes) if len(boxes) > 1 else vis_veh
            rows, cols = np.unravel_index(idx, (k, n))
            vis_all_full[rows, cols] = vis_all
            vis_veh_full[rows, cols] = vis_veh
        fov = fov_flat.reshape(k, n)
        in_fov[i] = fov.any(axis=0)
        det_no_obs[i] = (fov & vis_veh_full).any(axis=0)
        det[i] = (fov & vis_all_full).any(axis=0)

    for arr in (in_fov, det, det_no_obs):
        arr[:, ~valid] = False
    vehicle_blocked = in_fov & ~det_no_obs
    obstacle_blocked = det_no_obs & ~det
    count = det.sum(axis=0).astype(np.int32)
    type_count = np.zeros(n, np.int32)
    for stype in sorted(set(sensor.type for sensor in sensors)):
        rows = [i for i, s in enumerate(sensors) if s.type == stype]
        type_count += det[rows].any(axis=0)

    return EvalResult(
        grid=grid,
        sensor_ids=[s.id for s in sensors],
        sensor_names=[s.name for s in sensors],
        sensor_types=[s.type for s in sensors],
        target_label=target.label if target else "几何点",
        valid=valid, region=region, near=near,
        in_fov=in_fov, det=det, det_no_obs=det_no_obs,
        vehicle_blocked=vehicle_blocked, obstacle_blocked=obstacle_blocked,
        count=count, type_count=type_count,
        elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
    )


def compute_metrics(res: EvalResult, scene: Scene) -> dict:
    """Aggregate numbers of one evaluation (areas in m^2, percentages in 0..100)."""
    area = res.grid.res ** 2
    valid = res.valid
    covered = res.count >= 1
    total_area = int(valid.sum()) * area

    def block(mask):
        total = int((mask & valid).sum())
        cov = int((mask & valid & covered).sum())
        red = int((mask & valid & (res.count >= 2)).sum())
        return {
            "area_total": total * area,
            "area_covered": cov * area,
            "area_blind": (total - cov) * area,
            "coverage_pct": 100.0 * cov / total if total else 0.0,
            "redundant_pct": 100.0 * red / total if total else 0.0,
        }

    def pct(mask):
        return 100.0 * int((mask & valid).sum()) / int(valid.sum()) if valid.any() else 0.0

    sensors = []
    for i, sid in enumerate(res.sensor_ids):
        sensor = scene.find("sensor", sid)
        fov_area = int((res.in_fov[i] & valid).sum()) * area
        det_area = int((res.det[i] & valid).sum()) * area
        beams = sensor.beams if sensor.is_wedge() else []
        sensors.append({
            "id": sid,
            "name": sensor.name,
            "type": sensor.type,
            "type_label": TYPE_LABELS[sensor.type],
            "pose": {"x": sensor.pose.x, "y": sensor.pose.y, "z": sensor.pose.z,
                     "yaw": sensor.pose.yaw, "pitch": sensor.pose.pitch, "roll": sensor.pose.roll},
            "range_min": sensor.range_min,
            "range_max": max((b.range_max for b in beams), default=sensor.range_max),
            "fov_area": fov_area,
            "detected_area": det_area,
            "detected_pct": 100.0 * det_area / total_area if total_area else 0.0,
            "vehicle_occluded_area": int((res.vehicle_blocked[i] & valid).sum()) * area,
            "obstacle_occluded_area": int((res.obstacle_blocked[i] & valid).sum()) * area,
            "occluded_pct": 100.0 * (fov_area - det_area) / fov_area if fov_area else 0.0,
        })

    by_type = {}
    for stype in SENSOR_TYPES:
        rows = [i for i, t in enumerate(res.sensor_types) if t == stype]
        if rows:
            by_type[stype] = {"label": TYPE_LABELS[stype], "sensors": len(rows),
                              "coverage_pct": pct(res.det[rows].any(axis=0)),
                              "redundant_pct": pct(res.det[rows].sum(axis=0) >= 2)}

    lost = int((res.det_no_obs.any(axis=0) & valid).sum()) - int((res.det.any(axis=0) & valid).sum())
    return {
        "grid": {
            "res": res.grid.res, "nx": res.grid.nx, "ny": res.grid.ny, "cells": int(valid.sum()),
            "x_range": list(res.grid.x_range), "y_range": list(res.grid.y_range),
            "elapsed_ms": round(res.elapsed_ms, 1),
        },
        "target": res.target_label,
        "overall": block(np.ones_like(valid)),
        "near_field": block(res.near),
        "far_field": block(~res.near),
        "regions": [dict(name=REGION_NAMES[i], **block(res.region == i)) for i in range(len(REGION_NAMES))],
        "redundancy": {
            "pct_ge1": pct(res.count >= 1),
            "pct_ge2": pct(res.count >= 2),
            "pct_ge3": pct(res.count >= 3),
            "pct_two_types": pct(res.type_count >= 2),
        },
        "by_type": by_type,
        "sensors": sensors,
        "obstacles": {
            "count": sum(1 for o in scene.obstacles if o.enabled),
            "area_lost": max(0, lost) * area,
        },
        "warnings": list(res.warnings),
    }
