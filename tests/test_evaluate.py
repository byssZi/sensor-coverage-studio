import copy

import numpy as np
import pytest

from app import evaluate as ev
from app import model as m


def cell(res, x, y):
    """Flat index of the cell containing (x, y)."""
    g = res.grid
    return int((y - g.y0) // g.res) * g.nx + int((x - g.x0) // g.res)


def single_sensor_scene(sensor, res=0.25, **analysis):
    scene = m.Scene(vehicle=m.Vehicle(origin="center", length=4.0, width=2.0, height=1.5), sensors=[sensor])
    scene.analysis.x_min, scene.analysis.x_max = -6.0, 60.0
    scene.analysis.y_min, scene.analysis.y_max = -10.0, 10.0
    scene.analysis.grid_res = res
    scene.analysis.target = "point"
    for k, v in analysis.items():
        setattr(scene.analysis, k, v)
    return scene


def long_range_scene(sensor, target):
    scene = single_sensor_scene(sensor, res=1.0)
    scene.analysis.x_min, scene.analysis.x_max = -5.0, 260.0
    scene.analysis.y_min, scene.analysis.y_max = -5.0, 5.0
    scene.analysis.target = target
    return scene


def test_lidar_elevation_limit_makes_a_near_field_blind_ring():
    lidar = m.make_sensor("lidar", "bumper", m.Pose(2.1, 0, 1.6), beams=[m.Beam(range_max=200, az_fov=360, el_fov=40)])
    res = ev.evaluate(single_sensor_scene(lidar))
    # point target at 0.5 m: the ray is too steep (more than 20 deg down) within 1.1 / tan(20) = 3.0 m
    assert res.det[0, cell(res, 2.1 + 4.0, 0)]
    assert not res.in_fov[0, cell(res, 2.1 + 2.5, 0)]


def test_roof_sensor_is_blocked_by_its_own_vehicle():
    lidar = m.make_sensor("lidar", "roof", m.Pose(0, 0, 1.65), beams=[m.Beam(range_max=200, az_fov=360, el_fov=40)])
    res = ev.evaluate(single_sensor_scene(lidar))
    i = cell(res, 6, 0)
    assert res.in_fov[0, i] and not res.det[0, i] and res.vehicle_blocked[0, i]
    assert not res.valid[cell(res, 0, 0)]  # the vehicle footprint is excluded
    assert not res.vehicle_blocked[0, cell(res, 0, 0)]


def test_front_camera_fov_and_range():
    cam = m.make_sensor("camera", "cam", m.Pose(2.1, 0, 1.0), hfov=60, range_min=0.5, range_max=50)
    res = ev.evaluate(single_sensor_scene(cam))
    assert res.det[0, cell(res, 10, 0)]
    assert res.det[0, cell(res, 10, 4)]  # 26.8 deg off axis
    assert not res.det[0, cell(res, 10, 8)]  # 45 deg off axis
    assert not res.det[0, cell(res, -5, 0)]  # behind the camera
    assert not res.det[0, cell(res, 53, 0)]  # 50.9 m away


def test_vehicle_body_blocks_sensor_on_the_rear_edge():
    sensor = m.make_sensor("lidar", "rear roof", m.Pose(-2.05, 0, 1.6), beams=[m.Beam(az_fov=60, el_fov=60, range_max=60)])
    res = ev.evaluate(single_sensor_scene(sensor))
    i = cell(res, 5, 0)
    assert res.in_fov[0, i] and not res.det[0, i] and res.vehicle_blocked[0, i]


def test_sensor_inside_bounding_box_is_not_self_occluded():
    sensor = m.make_sensor("lidar", "in body", m.Pose(0, 0, 1.0), beams=[m.Beam(az_fov=60, el_fov=60, range_max=60)])
    res = ev.evaluate(single_sensor_scene(sensor))
    assert res.det[0, cell(res, 5, 0)]


def test_obstacle_blocks_but_can_be_transparent_to_radar():
    cam = m.make_sensor("camera", "cam", m.Pose(2.1, 0, 1.0), hfov=60, range_min=0.5, range_max=50)
    scene = single_sensor_scene(cam)
    scene.obstacles.append(m.Obstacle(m.new_id("o"), "wall", pose=m.Pose(6, 0), length=0.3, width=6, height=2.5))
    res = ev.evaluate(scene)
    i = cell(res, 10, 0)
    assert res.det_no_obs[0, i] and not res.det[0, i] and res.obstacle_blocked[0, i]
    assert not res.valid[cell(res, 6, 0)]  # the wall's footprint is excluded from the statistics

    scene.sensors = [m.make_sensor("radar", "radar", m.Pose(2.1, 0, 0.6), beams=[m.Beam(az_fov=60, el_fov=30, range_max=50)])]
    scene.obstacles[0].radar_transparent = True
    assert ev.evaluate(scene).det[0, cell(res, 10, 0)]
    scene.obstacles[0].radar_transparent = False
    assert not ev.evaluate(scene).det[0, cell(res, 10, 0)]


@pytest.mark.parametrize("rcs,factor", [(10, 1.0), (1, 0.5623), (160, 1.0), (0.001, 0.1)])
def test_radar_range_scales_with_fourth_root_of_rcs(rcs, factor):
    radar = m.make_sensor("radar", "front", m.Pose(2.1, 0, 0.6), beams=[m.Beam(az_fov=20, el_fov=30, range_max=250)], rcs_ref=10)
    scene = long_range_scene(radar, "custom")
    scene.analysis.custom_width, scene.analysis.custom_height, scene.analysis.custom_rcs = 1.8, 1.45, rcs
    res = ev.evaluate(scene)
    reach = 2.1 + 250 * factor
    assert res.det[0, cell(res, reach - 3, 0)]
    assert not res.det[0, cell(res, reach + 3, 0)]


def test_camera_range_limited_by_pixel_count():
    cam = m.make_sensor("camera", "cam", m.Pose(2.1, 0, 1.0), hfov=60, range_min=0.5, range_max=150, min_pixels=20)
    res = ev.evaluate(single_sensor_scene(cam, target="pedestrian"))
    # focal length 1663 px * 0.5 m / 20 px = 41.6 m
    assert res.det[0, cell(res, 2.1 + 40, 0)]
    assert not res.det[0, cell(res, 2.1 + 44, 0)]


def test_lidar_range_limited_by_point_density():
    lidar = m.make_sensor("lidar", "lidar", m.Pose(2.1, 0, 0.8), beams=[m.Beam(az_fov=60, el_fov=30, range_max=200)],
                          h_res=0.2, v_res=2.0, min_points=3)
    res = ev.evaluate(long_range_scene(lidar, "pedestrian"))
    # 3 points on a 0.5 x 1.7 m target need r <= sqrt(0.5 * 1.7 / (3 * 0.2deg * 2deg)) = 48.2 m
    assert res.det[0, cell(res, 2.1 + 40, 0)]
    assert not res.det[0, cell(res, 2.1 + 60, 0)]
    lidar.min_points = 0  # without the density limit the geometric range applies
    assert ev.evaluate(long_range_scene(lidar, "pedestrian")).det[0, cell(res, 2.1 + 100, 0)]


def test_multi_sample_target_sees_over_a_low_car():
    cam = m.make_sensor("camera", "cam", m.Pose(2.1, 0, 1.0), hfov=90, range_min=0.5, range_max=50)
    scene = single_sensor_scene(cam, target="truck")  # 4 m tall target behind a 1.5 m tall car
    scene.obstacles.append(m.Obstacle(m.new_id("o"), "car", pose=m.Pose(6, 0), length=4, width=3, height=1.5))
    i = cell(ev.evaluate(scene), 10, 0)
    assert not ev.evaluate(scene).det[0, i]
    scene.analysis.multi_sample = True
    assert ev.evaluate(scene).det[0, i]


def test_metrics_are_consistent():
    scene = m.default_scene()
    res = ev.evaluate(scene, res=0.5)
    mt = ev.compute_metrics(res, scene)
    assert mt["near_field"]["area_total"] + mt["far_field"]["area_total"] == pytest.approx(mt["overall"]["area_total"])
    assert sum(r["area_total"] for r in mt["regions"]) == pytest.approx(mt["overall"]["area_total"])
    o = mt["overall"]
    assert o["area_covered"] + o["area_blind"] == pytest.approx(o["area_total"])
    assert 0 < o["coverage_pct"] < 100
    assert mt["obstacles"]["count"] == 2
    assert mt["obstacles"]["area_lost"] > 0  # the truck next to the car hides part of the scene
    assert len(mt["sensors"]) == len(res.sensor_ids) == len(scene.sensors) == 13
    assert set(mt["by_type"]) == {"camera", "lidar", "radar", "ultrasonic"}
    for s in mt["sensors"]:
        seen = s["detected_area"] + s["vehicle_occluded_area"] + s["obstacle_occluded_area"]
        assert seen == pytest.approx(s["fov_area"])


def test_obstacle_impact_is_zero_without_obstacles():
    scene = m.default_scene()
    for o in scene.obstacles:
        o.enabled = False
    mt = ev.compute_metrics(ev.evaluate(scene, res=0.5), scene)
    assert mt["obstacles"]["area_lost"] == 0 and mt["obstacles"]["count"] == 0


def test_disabled_sensors_are_excluded():
    scene = single_sensor_scene(m.make_sensor("camera", "cam", m.Pose(2.1, 0, 1.0), hfov=60, range_max=50))
    scene.sensors.append(m.make_sensor("lidar", "off", m.Pose(0, 0, 2), beams=[m.Beam(range_max=50)]))
    scene.sensors[1].enabled = False
    assert ev.evaluate(scene).sensor_ids == [scene.sensors[0].id]


def test_grid_covers_the_requested_area():
    scene = single_sensor_scene(m.make_sensor("camera", "c"), res=0.3)
    scene.analysis.x_min, scene.analysis.x_max, scene.analysis.y_min, scene.analysis.y_max = -1.0, 4.1, -2.2, 3.3
    g = ev.make_grid(scene.analysis, 0.3)
    assert g.x_range[0] <= -1.0 and g.x_range[1] >= 4.1 and g.y_range[0] <= -2.2 and g.y_range[1] >= 3.3
    assert g.nx == 18 and g.ny == 19


def test_json_roundtrip_and_validation():
    scene = m.default_scene()
    assert m.Scene.from_dict(scene.to_dict()).to_dict() == scene.to_dict()
    assert copy.deepcopy(scene).to_dict() == scene.to_dict()
    assert scene.copy().to_dict() == scene.to_dict()
    assert m.validate_scene(scene) == []
    scene.sensors[0].range_min = 500
    scene.analysis.x_max = -20.0
    assert len(m.validate_scene(scene)) == 2
    assert m.validate_scene(m.Scene.from_dict({"sensors": [{"type": "camera"}]})) == []


def test_scene_rejects_unknown_sensor_type():
    with pytest.raises(ValueError):
        m.Scene.from_dict({"sensors": [{"type": "toilet"}]})
