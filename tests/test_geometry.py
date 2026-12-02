import math

import numpy as np
import pytest

from app import geometry as geo


def dir_az(az_deg):
    return [math.cos(math.radians(az_deg)), math.sin(math.radians(az_deg)), 0.0]


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (90, 0, 0), (0, 10, 0), (0, 0, 10), (-135, 20, -30), (33.3, -44.4, 55.5)])
def test_rotation_is_orthonormal_and_right_handed(yaw, pitch, roll):
    R = geo.rotation(yaw, pitch, roll)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_pose_conventions():
    assert np.allclose(geo.rotation(90, 0, 0) @ [1, 0, 0], [0, 1, 0], atol=1e-12)  # yaw + turns left
    assert (geo.rotation(0, 10, 0) @ [1, 0, 0])[2] > 0  # pitch + looks up
    assert (geo.rotation(0, 0, 10) @ [0, 1, 0])[2] > 0  # roll + : left side up = right side down


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (120, -33, 12), (45, 89, 0), (-170, 0, -80), (10, 10, 170)])
def test_quaternion_matches_rotation(yaw, pitch, roll):
    x, y, z, w = geo.matrix_to_quaternion(geo.rotation(yaw, pitch, roll))
    assert np.isclose(x * x + y * y + z * z + w * w, 1.0)
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    assert np.allclose(R, geo.rotation(yaw, pitch, roll), atol=1e-9)


def test_local_world_roundtrip():
    origin = np.array([1.0, -2.0, 0.7])
    R = geo.rotation(31, -8, 4)
    pts = np.random.default_rng(0).normal(size=(50, 3)) * 10
    assert np.allclose(geo.to_world(geo.to_local(pts, origin, R), origin, R), pts)


def test_camera_mask():
    pts = np.array([[10, 0, 0], [10, 5.7, 0], [10, 0, -5.7], [10, 6, 0], [0.2, 0, 0], [200, 0, 0], [-10, 0, 0]], float)
    # 60 deg horizontal, 60 deg vertical: half width at x=10 is 5.77
    np.testing.assert_array_equal(geo.camera_mask(pts, 60, 60, 0.5, 150), [True, True, True, False, False, False, False])


def test_camera_vfov_follows_aspect_ratio():
    # 2 * atan(tan(30 deg) * 1080 / 1920)
    assert geo.camera_vfov(60, 1920, 1080) == pytest.approx(35.98, abs=0.01)
    assert geo.camera_vfov(90, 1000, 1000) == pytest.approx(90)


def test_wedge_mask_wraparound_and_elevation():
    pts = np.array([
        dir_az(-175) + [],  # 185 deg -> inside a lobe centred on 180 +-10
        dir_az(165),  # outside that lobe
        [0, 0, 5],  # straight up -> outside the elevation aperture
        [0.2, 0, 0],  # below minimum range
        [300, 0, 0],  # beyond maximum range
    ])
    np.testing.assert_array_equal(geo.wedge_mask(pts, 180, 20, 0, 30, 0.5, 250), [True, False, False, False, False])


def test_wedge_mask_is_full_circle_for_360():
    ang = np.linspace(-math.pi, math.pi, 36, endpoint=False)
    pts = np.column_stack([20 * np.cos(ang), 20 * np.sin(ang), np.zeros(36)])
    assert geo.wedge_mask(pts, 0, 360, 0, 30, 0.5, 50).all()


def test_segment_box_hit():
    box = geo.Box((0, 0, 0), (2, 2, 2))
    o = np.array([-5.0, 0, 0])
    ends = np.array([[5, 0, 0], [5, 3, 0], [-3, 0, 0], [5, 0.5, 0], [5, 2.6, 0], [0, 0, 0]])
    # last case: the end point itself is inside the box -> the segment enters it
    np.testing.assert_array_equal(geo.segment_box_hit(o, ends, box), [True, False, False, True, False, True])


def test_segment_box_hit_rotated_and_offset():
    rot = geo.Box((0, 0, 0), (2, 2, 4), 45)  # diamond |x| + |y| <= 1.414
    o = np.array([-5.0, 0, 0])
    assert geo.segment_box_hit(o, np.array([[5, 0, 0]]), rot)[0]
    assert not geo.segment_box_hit(o, np.array([[5, 4, 0]]), rot)[0]
    shifted = geo.Box((0, 3, 0), (2, 2, 2))
    assert not geo.segment_box_hit(o, np.array([[5, 0, 0]]), shifted)[0]


def test_segment_ignores_box_that_contains_the_sensor():
    box = geo.Box((0, 0, 0), (4, 2, 2))
    inside = np.array([0.0, 0, 0])
    assert not geo.segment_box_hit(inside, np.array([[10, 0, 0], [0, 10, 0]]), box).any()


def test_box_contains_xy_rotated():
    box = geo.Box((0, 0, 0), (4, 1, 1), 90)  # after rotation the long side runs along y
    X = np.array([[0.0, 0.0], [1.6, 0.0]])
    Y = np.array([[0.0, 1.9], [0.0, 2.1]])
    np.testing.assert_array_equal(geo.box_contains_xy(box, X, Y), [[True, True], [False, False]])


def test_line_of_sight_combines_boxes():
    a = geo.Box((0, 0, 0), (2, 2, 2))
    b = geo.Box((0, 3.5, 0), (2, 2, 2))
    o = np.array([-5.0, 0, 0])
    ends = np.array([[5, 0, 0], [0, 3.5, 0], [0, 1.8, 0]])
    np.testing.assert_array_equal(geo.line_of_sight(o, ends, [a, b]), [False, False, True])


def test_camera_frustum_mesh():
    origin, R = geo.pose_frame((1, 2, 3), 0, 0, 0)
    mesh = geo.camera_frustum_mesh(origin, R, 60, 40, 1, 20)
    assert mesh.n_points == 8 and mesh.n_cells == 6
    depth = geo.to_local(mesh.points, origin, R)[:, 0]
    assert sorted(set(np.round(depth, 6))) == [1.0, 20.0]


def test_wedge_mesh_radii():
    origin, R = geo.pose_frame((0, 0, 0), 0, 0, 0)
    partial = geo.wedge_mesh(origin, R, 0, 90, 0, 20, 1, 50)
    full = geo.wedge_mesh(origin, R, 0, 360, 0, 40, 0.5, 100)
    assert set(np.round(np.unique(np.linalg.norm(partial.points, axis=1)), 3)) == {1.0, 50.0}
    assert set(np.round(np.unique(np.linalg.norm(full.points, axis=1)), 3)) == {0.5, 100.0}
    assert full.n_cells > partial.n_cells


def test_oriented_box_mesh_bounds():
    mesh = geo.oriented_box_mesh(3, -2, 90, 6, 2, 3, 0)
    assert mesh.bounds[:2] == pytest.approx((2, 4))
    assert mesh.bounds[2:4] == pytest.approx((-5, 1))
    assert mesh.bounds[4:] == pytest.approx((0, 3))
