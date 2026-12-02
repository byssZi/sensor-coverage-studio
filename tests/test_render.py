import numpy as np
import pytest

from app import model as m
from app import render
from app.evaluate import evaluate
from app.model import OBSTACLE_PRESETS, Scene, Vehicle, default_scene, make_obstacle, make_sensor


def test_coverage_overlay_is_one_textured_quad_in_grid_order():
    scene = default_scene()
    scene.analysis.grid_res = 0.5
    res = evaluate(scene)
    g = res.grid
    overlay = render.CoverageOverlay()
    assert overlay.set_grid(g) is True
    assert overlay.set_grid(g) is False  # same grid: the actor stays, only pixels change
    colors = np.zeros((res.count.size, 3))
    colors[:, 0] = 1.0
    overlay.set_colors(colors)
    assert overlay.plane.n_points == 4
    assert overlay.plane.bounds[:2] == pytest.approx(g.x_range)
    assert overlay.plane.bounds[2:4] == pytest.approx(g.y_range)
    assert overlay.plane.active_t_coords is not None
    image = overlay._image
    assert image.GetDimensions() == (g.nx, g.ny, 1)
    # image pixel (ix, iy) is grid cell iy * nx + ix
    assert image.GetPointData().GetScalars().GetTuple4(g.ny * g.nx - 1) == (255, 0, 0, 255)


def test_redundancy_colours_follow_sensor_count():
    scene = Scene(vehicle=Vehicle(origin="center"))
    scene.analysis.x_min, scene.analysis.x_max, scene.analysis.y_min, scene.analysis.y_max = -1.0, 1.0, -1.0, 1.0
    scene.analysis.grid_res = 0.5
    res = evaluate(scene)  # no sensors at all
    rgb = render.coverage_colors(res, "redundancy")
    assert (rgb[res.valid] == render.C_BLIND).all()
    assert (rgb[~res.valid] == render.C_VOID).all()


def test_type_mode_mixes_colours_of_covering_types():
    scene = Scene(vehicle=Vehicle(origin="center", length=2, width=1.5, height=1.2))
    scene.analysis.x_min, scene.analysis.x_max, scene.analysis.y_min, scene.analysis.y_max = -1.0, 12.0, -6.0, 6.0
    scene.analysis.grid_res = 0.5
    scene.analysis.target = "point"
    scene.sensors = [
        make_sensor("camera", "cam", m.Pose(1.6, 0, 1.0), hfov=90, range_min=0.2, range_max=10),
        make_sensor("radar", "radar", m.Pose(1.6, 0, 0.6), beams=[m.Beam(az_fov=60, el_fov=30, range_max=10)]),
    ]
    res = evaluate(scene)
    rgb = render.coverage_colors(res, "types")
    idx = lambda x, y: int((y - res.grid.y0) // res.grid.res) * res.grid.nx + int((x - res.grid.x0) // res.grid.res)  # noqa: E731
    cam_only = render.TYPE_RGB["camera"]
    both = tuple((np.array(cam_only) + np.array(render.TYPE_RGB["radar"])) / 2.0)
    assert tuple(rgb[idx(5.6, 3.0)]) == pytest.approx(cam_only)  # 37 deg off axis: camera (45), outside radar (30)
    assert tuple(rgb[idx(8.0, 0.0)]) == pytest.approx(both)  # seen by both


def test_common_and_blind_modes():
    scene = default_scene()
    res = evaluate(scene, res=0.5)
    ids = res.sensor_ids[:2]
    common = render.coverage_colors(res, "common", ids)
    all_det = res.det[:2].all(axis=0) & res.valid
    assert (common[all_det] == render.C_COMMON).all()
    lidar = next(i for i, t in enumerate(res.sensor_types) if t == "lidar")
    blind = render.coverage_colors(res, "blind", None, res.sensor_ids[lidar])
    assert (blind[res.det[lidar] & res.valid] == render.C_SEEN).all()
    assert (blind[res.vehicle_blocked[lidar] & res.valid] == render.C_OCCL_VEH).all()


def test_cjk_font_lookup_uses_env_override(tmp_path):
    import os
    fake = tmp_path / "SomeCJK.ttf"
    fake.write_bytes(b"\0")
    os.environ["SCS_FONT"] = str(fake)
    try:
        assert render.find_cjk_font() == str(fake)
    finally:
        del os.environ["SCS_FONT"]


def test_obstacle_preset_avoids_occupied_spots():
    scene = default_scene()  # truck on the left, car ahead
    wall = make_obstacle(OBSTACLE_PRESETS[4], scene)
    x, y = wall.pose.x, wall.pose.y
    assert not (abs(y - 3.9) < 2.0)  # not inside the truck
    assert not (x > 10 and abs(y + 1.2) < 2.0)  # not inside the car ahead
    assert y < 0 or x < -4 or x > 20
