"""Pure-numpy geometry: poses, field-of-view tests, ray/box occlusion and mesh building.

Frame convention (ISO 8855 vehicle frame): x forward, y left, z up; metres and degrees.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyvista as pv

DEG = math.pi / 180.0
_TINY = 1e-9


# --------------------------------------------------------------------------------------------
# Poses
# --------------------------------------------------------------------------------------------
def rotation(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Rotation of a sensor frame expressed in the vehicle frame.

    Yaw is positive to the left, pitch positive nose-up, roll positive right-side-down
    (ISO 8855).  The columns of the result are the local x/y/z axes in vehicle coordinates.
    """
    cy, sy = math.cos(yaw * DEG), math.sin(yaw * DEG)
    cp, sp = math.cos(pitch * DEG), math.sin(pitch * DEG)
    cr, sr = math.cos(roll * DEG), math.sin(roll * DEG)
    # Rz(yaw) @ Ry(-pitch) @ Rx(roll) expanded
    return np.array(
        [
            [cy * cp, -cy * sp * sr - sy * cr, -cy * sp * cr + sy * sr],
            [sy * cp, -sy * sp * sr + cy * cr, -sy * sp * cr - cy * sr],
            [sp, cp * sr, cp * cr],
        ]
    )


def pose_frame(origin, yaw: float, pitch: float = 0.0, roll: float = 0.0):
    """Return (origin, R) for a pose given as position and Euler angles."""
    return np.asarray(origin, dtype=float), rotation(yaw, pitch, roll)


def to_local(points: np.ndarray, origin: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World/vehicle frame -> sensor frame."""
    return (points - origin) @ R


def to_world(points: np.ndarray, origin: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Sensor frame -> world/vehicle frame."""
    return points @ R.T + origin


def matrix_to_quaternion(R: np.ndarray):
    """(x, y, z, w) quaternion of a 3x3 rotation matrix."""
    m = R
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        return (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        return ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
    return ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)


def transform_matrix(origin, yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """4x4 homogeneous transform of a pose (sensor frame -> vehicle frame)."""
    T = np.eye(4)
    T[:3, :3] = rotation(yaw, pitch, roll)
    T[:3, 3] = origin
    return T


def wrap_deg(a):
    """Wrap angles to (-180, 180]."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------------------------
# Field-of-view tests (input: points in the sensor frame)
# --------------------------------------------------------------------------------------------
def camera_mask(local: np.ndarray, hfov: float, vfov: float, r_min: float, r_max: float) -> np.ndarray:
    """Pinhole-camera frustum: rectangular pyramid around local +x."""
    x = local[:, 0]
    th, tv = math.tan(hfov * DEG / 2.0), math.tan(vfov * DEG / 2.0)
    return (
        (x >= r_min)
        & (x <= r_max)
        & (np.abs(local[:, 1]) <= x * th)
        & (np.abs(local[:, 2]) <= x * tv)
    )


def camera_vfov(hfov: float, image_width: int, image_height: int) -> float:
    """Vertical aperture of a rectilinear camera with square pixels."""
    if image_width <= 0 or image_height <= 0:
        return hfov
    return 2.0 * math.atan(math.tan(hfov * DEG / 2.0) * image_height / image_width) / DEG


def wedge_mask(
    local: np.ndarray, az_center: float, az_fov: float, el_center: float, el_fov: float,
    r_min: float, r_max: float,
) -> np.ndarray:
    """Spherical wedge around the local x axis (azimuth in the x-y plane, elevation above it)."""
    r = np.linalg.norm(local, axis=1)
    az = np.degrees(np.arctan2(local[:, 1], local[:, 0]))
    el = np.degrees(np.arcsin(np.clip(local[:, 2] / np.where(r > _TINY, r, 1.0), -1.0, 1.0)))
    in_range = (r >= r_min) & (r <= r_max)
    in_az = np.abs(wrap_deg(az - az_center)) <= az_fov / 2.0 if az_fov < 360.0 else np.ones(r.shape, bool)
    in_el = np.abs(el - el_center) <= el_fov / 2.0
    return in_range & in_az & in_el


# --------------------------------------------------------------------------------------------
# Occlusion by boxes
# --------------------------------------------------------------------------------------------
@dataclass
class Box:
    """Yaw-oriented box occluder. ``center`` is the geometric centre, ``size`` = (L, W, H)."""

    center: tuple
    size: tuple
    yaw: float = 0.0
    radar_transparent: bool = False
    name: str = ""

    @property
    def half(self) -> np.ndarray:
        return np.asarray(self.size, dtype=float) / 2.0


def _rotate_xy(xy: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw * DEG), math.sin(yaw * DEG)
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], axis=-1)


def box_contains(box: Box, point, margin: float = 0.0) -> bool:
    """Is a 3D point inside the box (expanded by ``margin``)?"""
    rel = _rotate_xy(np.asarray(point[:2], float) - np.asarray(box.center[:2], float), -box.yaw)
    half = box.half
    return (
        abs(rel[0]) <= half[0] + margin
        and abs(rel[1]) <= half[1] + margin
        and abs(point[2] - box.center[2]) <= half[2] + margin
    )


def box_contains_xy(box: Box, X: np.ndarray, Y: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Boolean mask of 2D points whose (x, y) lies inside the box footprint."""
    rel = _rotate_xy(np.stack([X - box.center[0], Y - box.center[1]], axis=-1), -box.yaw)
    half = box.half
    return (np.abs(rel[..., 0]) <= half[0] + margin) & (np.abs(rel[..., 1]) <= half[1] + margin)


def segment_box_hit(origin, ends: np.ndarray, box: Box, t0: float = 1e-6, t1: float = 1.0 - 1e-6) -> np.ndarray:
    """Does the segment origin -> ends[i] cross ``box`` strictly between its end points?

    A sensor mounted inside the box is treated as sitting on the body surface: the box is then
    not an occluder for that sensor (the box is only a coarse bounding volume).
    """
    n = ends.shape[0]
    origin = np.asarray(origin, dtype=float)
    if box_contains(box, origin, margin=1e-6):
        return np.zeros(n, dtype=bool)
    rel_o = _rotate_xy(np.asarray(origin[:2]) - np.asarray(box.center[:2]), -box.yaw)
    o = np.array([rel_o[0], rel_o[1], origin[2] - box.center[2]])
    d_xy = _rotate_xy(ends[:, :2] - origin[:2], -box.yaw)
    d = np.stack([d_xy[:, 0], d_xy[:, 1], ends[:, 2] - origin[2]], axis=1)

    tmin = np.full(n, t0)
    tmax = np.full(n, t1)
    miss = np.zeros(n, dtype=bool)
    for i in range(3):
        di, oi, e = d[:, i], o[i], box.half[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (-e - oi) / di
            tb = (e - oi) / di
        small = np.abs(di) < _TINY
        lo = np.where(small, -np.inf, np.minimum(ta, tb))
        hi = np.where(small, np.inf, np.maximum(ta, tb))
        miss |= small & (np.abs(oi) > e)
        tmin = np.maximum(tmin, lo)
        tmax = np.minimum(tmax, hi)
    return (tmax >= tmin) & ~miss


def line_of_sight(origin, ends: np.ndarray, boxes) -> np.ndarray:
    """True where the segment origin -> ends[i] is not blocked by any of ``boxes``."""
    free = np.ones(ends.shape[0], dtype=bool)
    for box in boxes:
        free &= ~segment_box_hit(origin, ends, box)
    return free


# --------------------------------------------------------------------------------------------
# Meshes (returned in vehicle coordinates)
# --------------------------------------------------------------------------------------------
def _polydata(points: np.ndarray, quads: list) -> pv.PolyData:
    faces = np.concatenate([q.ravel() for q in quads]) if quads else np.empty(0, dtype=np.int64)
    return pv.PolyData(np.asarray(points, dtype=float), faces.astype(np.int64))


def _grid_quads(offset: int, na: int, nb: int) -> np.ndarray:
    """Quads of an (na+1) x (nb+1) vertex grid stored row-major with ``b`` varying fastest."""
    idx = np.arange((na + 1) * (nb + 1)).reshape(na + 1, nb + 1) + offset
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    return np.column_stack([np.full(a.size, 4, dtype=np.int64), a, b, c, d])


def _direction(az, el) -> np.ndarray:
    az, el = np.broadcast_arrays(np.deg2rad(az), np.deg2rad(el))
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)


def camera_frustum_mesh(origin, R, hfov: float, vfov: float, r_min: float, r_max: float) -> pv.PolyData:
    """Closed frustum of a pinhole camera."""
    th, tv = math.tan(hfov * DEG / 2.0), math.tan(vfov * DEG / 2.0)

    def rect(r):
        return np.array([[r, -r * th, -r * tv], [r, r * th, -r * tv], [r, r * th, r * tv], [r, -r * th, r * tv]])

    r0 = max(r_min, 0.0)
    local = np.vstack([rect(r0), rect(r_max)]) if r0 > _TINY else np.vstack([np.zeros((1, 3)), rect(r_max)])
    if r0 > _TINY:
        quads = [np.array([[4, 0, 1, 2, 3], [4, 4, 5, 6, 7], [4, 0, 1, 5, 4], [4, 1, 2, 6, 5], [4, 2, 3, 7, 6], [4, 3, 0, 4, 7]], dtype=np.int64)]
    else:
        quads = [np.array([[3, 0, 1, 2], [3, 0, 2, 3], [3, 0, 3, 4], [3, 0, 4, 1], [4, 1, 2, 3, 4]], dtype=np.int64)]
    return _polydata(to_world(local, np.asarray(origin, float), R), quads)


def wedge_mesh(
    origin, R, az_center: float, az_fov: float, el_center: float, el_fov: float, r_min: float, r_max: float,
    deg_per_segment: float = 7.5,
) -> pv.PolyData:
    """Bounding surface of a spherical wedge (lidar / radar / ultrasonic sensing volume)."""
    az0, az1 = az_center - az_fov / 2.0, az_center + az_fov / 2.0
    el0, el1 = el_center - el_fov / 2.0, el_center + el_fov / 2.0
    full_az, full_el = az_fov >= 360.0 - 1e-6, el_fov >= 180.0 - 1e-6
    n_az = max(2, int(math.ceil(min(az_fov, 360.0) / deg_per_segment)))
    n_el = max(1, int(math.ceil(min(el_fov, 180.0) / deg_per_segment)))
    A = np.linspace(az0, az1, n_az + 1)
    E = np.linspace(el0, el1, n_el + 1)

    pts, quads = [], []

    def add(P: np.ndarray) -> None:
        """Append a structured (na+1) x (nb+1) x 3 patch and its quads."""
        na, nb = P.shape[0] - 1, P.shape[1] - 1
        offset = sum(p.shape[0] for p in pts)
        P = P.reshape(-1, 3)
        quads.append(_grid_quads(offset, na, nb))
        pts.append(P)

    add(_direction(A[:, None], E[None, :]) * r_max)
    if r_min > _TINY and r_min < r_max:
        add(_direction(A[:, None], E[None, :]) * r_min)
    if not full_az and not full_el:
        Rg = np.array([max(r_min, 0.0), r_max])
        for a in (az0, az1):
            add(_direction(np.full((n_el + 1, 1), a), E[:, None]) * Rg[None, :, None])
        for e in (el0, el1):
            add(_direction(A[:, None], np.full((1, 1), e)) * Rg[None, :, None])
    return _polydata(to_world(np.vstack(pts), np.asarray(origin, float), R), quads)


def box_mesh(x_min, x_max, y_min, y_max, z_min, z_max) -> pv.PolyData:
    """Axis-aligned box made of six quads."""
    corners = np.array([
        [x_min, y_min, z_min], [x_max, y_min, z_min], [x_max, y_max, z_min], [x_min, y_max, z_min],
        [x_min, y_min, z_max], [x_max, y_min, z_max], [x_max, y_max, z_max], [x_min, y_max, z_max],
    ])
    quads = [np.array(
        [[4, 0, 3, 2, 1], [4, 4, 5, 6, 7], [4, 0, 1, 5, 4], [4, 1, 2, 6, 5], [4, 2, 3, 7, 6], [4, 3, 0, 4, 7]],
        dtype=np.int64,
    )]
    return _polydata(corners, quads)


def oriented_box_mesh(x: float, y: float, yaw: float, length: float, width: float, height: float, z0: float = 0.0) -> pv.PolyData:
    """Box standing on the ground, footprint centred at (x, y), rotated by yaw about z."""
    mesh = box_mesh(-length / 2.0, length / 2.0, -width / 2.0, width / 2.0, z0, z0 + height)
    return mesh.rotate_z(yaw, inplace=False).translate((x, y, 0.0), inplace=False)
