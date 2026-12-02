"""Saving / loading scenes and exporting reports, sensor transforms and coverage grids."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import geometry as geo
from . import render
from .evaluate import EvalResult, compute_metrics
from .model import SCENE_VERSION, Scene

SCENE_FILTER = "传感器布局场景 (*.json);;所有文件 (*)"


def _rounded(value, digits: int = 6):
    """Copy of a JSON-compatible structure with floats rounded (keeps 3.72 instead of 3.7199999999999998)."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v, digits) for v in value]
    return value


def save_scene(scene: Scene, path) -> None:
    Path(path).write_text(json.dumps(_rounded(scene.to_dict()), ensure_ascii=False, indent=2), encoding="utf-8")


def load_scene(path) -> Scene:
    return Scene.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def sensor_transforms(scene: Scene) -> dict:
    """Mounting poses of all sensors in the vehicle frame (Euler, quaternion, 4x4 matrix)."""
    vehicle = scene.vehicle
    sensors = []
    for s in scene.sensors:
        origin, R = s.pose.frame()
        q = geo.matrix_to_quaternion(R)
        sensors.append({
            "id": s.id, "name": s.name, "type": s.type, "enabled": s.enabled,
            "position_m": [s.pose.x, s.pose.y, s.pose.z],
            "euler_deg": {"yaw": s.pose.yaw, "pitch": s.pose.pitch, "roll": s.pose.roll},
            "quaternion_xyzw": [round(v, 9) for v in q],
            "matrix4x4": [[round(float(v), 9) for v in row] for row in geo.transform_matrix(origin, s.pose.yaw, s.pose.pitch, s.pose.roll)],
        })
    return {
        "version": SCENE_VERSION,
        "frame": {
            "convention": "ISO 8855 vehicle frame: x forward, y left, z up",
            "origin": "rear axle centre" if vehicle.origin == "rear_axle" else "vehicle box centre",
            "rear_axle_x_m": vehicle.rear_axle_x,
            "vehicle_box_m": {"length": vehicle.length, "width": vehicle.width, "height": vehicle.height},
        },
        "sensor_axes": "local x = optical / boresight axis, y left, z up",
        "rotation": "R = Rz(yaw) @ Ry(-pitch) @ Rx(roll); yaw + turns left, pitch + looks up, roll + right side down",
        "matrix": "row-major 4x4, maps sensor-frame points to the vehicle frame",
        "sensors": sensors,
    }


def _write_csv(path: Path, header, rows) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _grid_csv_rows(res: EvalResult, values: np.ndarray, invalid=-1):
    g = res.grid
    mat = np.where(res.valid, values, invalid).reshape(g.ny, g.nx)
    xs = [f"{g.x0 + (i + 0.5) * g.res:.3f}" for i in range(g.nx)]
    rows = [[f"{g.y0 + (j + 0.5) * g.res:.3f}"] + [f"{int(v)}" for v in mat[j]] for j in range(g.ny - 1, -1, -1)]
    return ["y \\ x"] + xs, rows


def export_report(res: EvalResult, scene: Scene, out_dir, views=("top", "near", "iso"), font: str | None = None) -> list:
    """Write report.json, CSV tables, coverage grids and PNG views into ``out_dir``; returns the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(res, scene)
    written = []

    bit_order = [{"bit": i, "id": sid, "name": name, "type": stype}
                 for i, (sid, name, stype) in enumerate(zip(res.sensor_ids, res.sensor_names, res.sensor_types))]
    bits = np.zeros(res.count.size, dtype=np.int64)
    for i in range(len(res.sensor_ids)):
        bits |= res.det[i].astype(np.int64) << i

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
        "analysis": scene.analysis.__dict__,
        "vehicle": scene.vehicle.__dict__,
        "sensor_bit_order": bit_order,
        "files": {},
    }
    report_path = out / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    written.append(report_path)

    table = [
        ("metrics_regions.csv", ["区域", "总面积 m²", "覆盖面积 m²", "盲区面积 m²", "覆盖率 %", "冗余覆盖率 %"],
         [["总体"] + _row(metrics["overall"]), ["近场 (≤ %.1f m)" % scene.analysis.near_field_dist] + _row(metrics["near_field"]),
          ["远场"] + _row(metrics["far_field"])] + [[r["name"]] + _row(r) for r in metrics["regions"]]),
        ("metrics_sensors.csv", ["传感器", "类型", "启用", "x", "y", "z", "yaw", "pitch", "roll", "视场面积 m²", "检测面积 m²",
                                 "检测占比 %", "车身遮挡 m²", "障碍物遮挡 m²", "遮挡比例 %"],
         _sensor_rows(metrics, scene)),
    ]
    for name, header, rows in table:
        path = out / name
        _write_csv(path, header, rows)
        written.append(path)

    for name, values in (("coverage_count.csv", res.count), ("coverage_type_count.csv", res.type_count), ("coverage_sensor_bits.csv", bits)):
        header, rows = _grid_csv_rows(res, values)
        path = out / name
        _write_csv(path, header, rows)
        written.append(path)

    if font is None:
        font = render.find_cjk_font()
    for view in views:
        path = out / f"{view}_view.png"
        render.render_snapshot(scene, res, str(path), view=view, font=font)
        written.append(path)

    report["files"] = {p.name: p.stat().st_size for p in written}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return written


def _row(block: dict):
    return [round(block["area_total"], 2), round(block["area_covered"], 2), round(block["area_blind"], 2),
            round(block["coverage_pct"], 2), round(block["redundant_pct"], 2)]


def _sensor_rows(metrics: dict, scene: Scene):
    rows = []
    for s in metrics["sensors"]:
        p = s["pose"]
        rows.append([s["name"], s["type_label"], "是", round(p["x"], 3), round(p["y"], 3), round(p["z"], 3),
                     round(p["yaw"], 2), round(p["pitch"], 2), round(p["roll"], 2), round(s["fov_area"], 2),
                     round(s["detected_area"], 2), round(s["detected_pct"], 2), round(s["vehicle_occluded_area"], 2),
                     round(s["obstacle_occluded_area"], 2), round(s["occluded_pct"], 2)])
    for s in scene.sensors:
        if not s.enabled:
            p = s.pose
            rows.append([s.name, s.type, "否", p.x, p.y, p.z, p.yaw, p.pitch, p.roll, "", "", "", "", "", ""])
    return rows


def summary_text(metrics: dict) -> str:
    o, n, f, r = metrics["overall"], metrics["near_field"], metrics["far_field"], metrics["redundancy"]
    lines = [
        f"网格 {metrics['grid']['res']} m，{metrics['grid']['cells']} 格，计算耗时 {metrics['grid']['elapsed_ms']:.0f} ms；检测目标：{metrics['target']}",
        f"总体：覆盖 {o['coverage_pct']:.1f}%，盲区 {o['area_blind']:.1f} m² / {o['area_total']:.1f} m²",
        f"近场：覆盖 {n['coverage_pct']:.1f}%，盲区 {n['area_blind']:.1f} m²    远场：覆盖 {f['coverage_pct']:.1f}%，盲区 {f['area_blind']:.1f} m²",
        f"冗余：≥2 个传感器覆盖 {r['pct_ge2']:.1f}%，≥2 种传感器类型覆盖 {r['pct_two_types']:.1f}%",
        f"障碍物：{metrics['obstacles']['count']} 个启用，导致 {metrics['obstacles']['area_lost']:.1f} m² 失去覆盖",
    ]
    return "\n".join(lines)
