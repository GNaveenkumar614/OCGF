"""Evaluation ground truth on a synthetic street: ground classes, occupancy, obstacles, observability and free space."""
import numpy as np
import pytest

from ocgf.datasets.boxes3d import CLASSES, FrameBoxes
from ocgf.datasets.kitti360_labels import ROAD
from ocgf.evaluation.gt_builder import CORE_LAYERS, LAYERS, build_frame_gt, free_space, load_layers, save_layers
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.geometry.transforms import rigid, transform_points

from geometry_fixtures import camera, rotation

GRID = BEVGrid()
Z = -1.73
T_WORLD_LIDAR = rigid(rotation(0.0, 0.0, 0.7), [1000.0, 3000.0, 115.0])   # the clouds come in world coordinates
CAR = (15.0, 3.0, Z + 0.75, 4.0, 1.8, 1.5, 0.0)


def _plane(x0, x1, y0, y1, z, step=0.1):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step), indexing="ij")
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])


def street():
    road, walk = _plane(0, 50, -6, 6, Z), np.concatenate([_plane(0, 50, 6, 9, Z + 0.12), _plane(0, 50, -9, -6, Z + 0.12)])
    xw, zw = np.meshgrid(np.arange(0, 50, 0.1), np.arange(0.0, 3.0, 0.2), indexing="ij")
    wall = np.column_stack([xw.ravel(), np.full(xw.size, 9.5), Z + 0.12 + zw.ravel()])
    xyz = np.concatenate([road, walk, wall])
    sem = np.concatenate([np.full(len(road), ROAD), np.full(len(walk), 8), np.full(len(wall), 11)]).astype(np.int16)
    static = {"xyz": transform_points(T_WORLD_LIDAR, xyz), "semantic": sem}
    person = np.column_stack([np.full(30, 25.1), np.full(30, -2.1), np.linspace(Z + 0.3, Z + 1.7, 30)])
    dyn = np.concatenate([person, person + [0, 4.0, 0]])
    dynamic = {"xyz": transform_points(T_WORLD_LIDAR, dyn), "semantic": np.full(60, 24, np.int16),
               "timestamp": np.r_[np.full(30, 5), np.full(30, 7)]}
    return static, dynamic


def frame_boxes(*rows):
    """rows of (params, class name, dynamic)."""
    n = len(rows)
    return FrameBoxes(params=np.array([r[0] for r in rows], float).reshape(-1, 7), names=[r[1] for r in rows],
                      classes=np.array([CLASSES.index(r[1]) for r in rows], np.int64),
                      kitti_ids=np.full(n, 13, np.int64), instance_ids=np.arange(1, n + 1, dtype=np.int64),
                      dynamic=np.array([r[2] for r in rows], bool), interpolated=np.zeros(n, bool),
                      rider_of=np.full(n, -1, np.int64))


def car_boxes():
    return frame_boxes((CAR, "car", False))


def cell(x, y):
    ix, iy = GRID.index(x, y)
    return int(ix), int(iy)


@pytest.fixture(scope="module")
def frame5():
    static, dynamic = street()
    return build_frame_gt(GRID, T_WORLD_LIDAR, static, dynamic, 5, car_boxes(), camera())


def test_ground_height_and_class(frame5):
    assert frame5["ground_class"][cell(10, 0)] == ROAD and frame5["ground_class"][cell(10, 7.5)] == 8
    assert abs(float(frame5["ground_z"][cell(10, 0)]) - Z) < 0.01


def test_boxes_are_occupied_and_walls_and_moving_people_are_obstacles(frame5):
    assert frame5["occupied"][cell(15, 3)] == 1 and frame5["occupied"][cell(15, -3)] == 0
    assert frame5["obstacle"][cell(30, 9.5)] and not frame5["obstacle"][cell(30, 0)]
    assert frame5["obstacle"][cell(25.1, -2.1)]                       # the person where it is at frame 5
    assert not frame5["obstacle"][cell(25.1, 1.9)]                    # ... not where it is at frame 7


def test_observability_behind_the_car_and_outside_the_camera_view(frame5):
    behind = cell(25, 5)                                              # on the ray from the sensor through the car
    assert not frame5["observed_lidar"][behind] and not frame5["observed_cam"][behind]
    assert frame5["observed_lidar"][cell(25, -1)] and frame5["observed_cam"][cell(25, -1)]
    assert frame5["observed_lidar"][cell(1.0, 7.5)] and not frame5["observed_cam"][cell(1.0, 7.5)]   # beside the camera
    assert not frame5["observed_lidar"][cell(2.0, 0.0)] and not frame5["observed_cam"][cell(2.0, 0.0)]  # below the beams
    assert not frame5["labelled"][cell(40, -15)]                      # beyond the wall: no ground truth


def test_free_space_is_observed_unoccupied_road(frame5):
    free = free_space(frame5)
    assert free[cell(10, 0)] and not free[cell(15, 3)] and not free[cell(25, 5)] and not free[cell(25.1, -2.1)]
    assert not free[cell(10, 7.5)]                                    # sidewalk is not drivable
    assert free_space(frame5, drivable=(ROAD, 8))[cell(10, 7.5)]


def test_layers_round_trip(frame5, tmp_path):
    save_layers(tmp_path / "f.npz", frame5)
    back = load_layers(tmp_path / "f.npz")
    assert set(back) == set(LAYERS)
    assert all(np.array_equal(back[k], frame5[k], equal_nan=True) for k in frame5)


def test_ground_truth_built_before_the_later_layers_still_loads(frame5, tmp_path):
    np.savez_compressed(tmp_path / "old.npz", **{k: frame5[k] for k in CORE_LAYERS})
    assert set(load_layers(tmp_path / "old.npz")) == set(CORE_LAYERS)
    np.savez_compressed(tmp_path / "broken.npz", **{k: frame5[k] for k in CORE_LAYERS[:-1]})
    with pytest.raises(KeyError, match="observed_cam"):
        load_layers(tmp_path / "broken.npz")


def test_the_object_shadow_lies_behind_object_boxes_not_behind_walls(frame5):
    shadow = frame5["object_shadow"]
    assert shadow[cell(25, 5)]                                        # hidden behind the car
    assert not shadow[cell(15, 3)]                                    # the car itself is not its own shadow
    assert not shadow[cell(25, -1)] and not shadow[cell(10, 0)]       # open road
    assert not frame5["observed_lidar"][cell(30, 12)] and not shadow[cell(30, 12)]   # behind the wall only
    assert not frame5["moving"].any()                                 # the car is a static (parked) box


def test_moving_marks_dynamic_object_boxes_and_other_boxes_cast_no_object_shadow():
    static, dynamic = street()
    bin_box = (20.0, -3.0, Z + 0.6, 1.0, 1.0, 1.2, 0.0)               # an 'other' box (trash bin), annotated per frame
    layers = build_frame_gt(GRID, T_WORLD_LIDAR, static, dynamic, 5,
                            frame_boxes((CAR, "car", True), (bin_box, "other", True)), camera())
    assert layers["moving"][cell(15, 3)] and not layers["moving"][cell(20, -3)]
    assert layers["occupied"][cell(20, -3)] == 5                      # still occupied, as every annotated box
    assert not layers["object_shadow"][cell(30, -4.5)]                # beyond the bin: no object shadow
    assert not layers["observed_lidar"][cell(30, -4.5)]               # ... though the bin does hide it
    no_boxes = build_frame_gt(GRID, T_WORLD_LIDAR, static, dynamic, 5, frame_boxes(), camera())
    assert not no_boxes["object_shadow"].any() and not no_boxes["moving"].any()
