"""Evaluation metrics on synthetic ground truth with known counts: false-free rates, free-road IoU, regions, classes,
calibration and determinism."""
import numpy as np
import pytest

from ocgf.evaluation.metrics import Evaluator, MetricConfig, gt_masks
from ocgf.geometry.bev_grid import BEVGrid

GRID = BEVGrid()
XS, YS = GRID.center_grid()
CAR = (XS >= 20) & (XS < 24) & (np.abs(YS) < 1)                     # 16 x 8 = 128 cells


def street_layers():
    road = np.abs(YS) < 4
    occupied = np.where(CAR, 1, 0).astype(np.uint8)
    occupied[(XS >= 10) & (XS < 10.5) & (YS >= 3) & (YS < 3.5)] = 3   # a pedestrian on the road edge
    shadow = (XS >= 24) & (np.abs(YS) < 1.5)
    return {"ground_z": np.full(GRID.shape, -1.73, np.float16),
            "ground_class": np.where(road, 7, 8).astype(np.uint8),
            "labelled": XS < 45, "occupied": occupied, "obstacle": np.abs(np.abs(YS) - 8.1) < 0.13,
            "observed_lidar": ~shadow & (XS >= 4), "observed_cam": ~shadow & (XS >= 5.5)}


def perfect(layers):
    g = gt_masks(layers)
    return {"road": g["free"].astype(float), "occ": g["occupied"].astype(float), "unk": g["unknown"].astype(float)}


def test_a_perfect_prediction_has_no_false_free_and_full_iou():
    ev = Evaluator()
    ev.add(perfect(street_layers()), street_layers())
    r = ev.result()["regions"]["all"]
    assert r["ffr_pred"] == 0 and r["ffr_hazard"] == 0
    assert r["free_road"]["iou"] == 1 and r["occupancy"]["iou"] == 1 and r["unknown"]["iou"] == 1
    assert ev.result()["calibration"]["ece"] == 0


def test_calling_the_car_free_counts_exactly_its_cells_in_both_rates():
    layers = street_layers()
    probs = perfect(layers)
    probs["road"][CAR], probs["occ"][CAR] = 1.0, 0.0                   # the model misses the car
    ev = Evaluator()
    ev.add(probs, layers)
    res = ev.result()
    r = res["regions"]["all"]
    g = gt_masks(layers)
    n_free, n_hazard = int(g["free"].sum()), int(g["hazard"].sum())
    assert r["ffr_pred"] == pytest.approx(128 / (n_free + 128), abs=1e-5)
    assert r["ffr_hazard"] == pytest.approx(128 / n_hazard, abs=1e-5)
    assert res["classes"]["car"]["called_free"] == 1.0 and res["classes"]["pedestrian"]["called_free"] == 0.0
    near = res["regions"]["near_object_2m"]
    assert near["ffr_pred"] > r["ffr_pred"]                            # the error sits in the near-object band
    assert res["regions"]["d20-30m"]["ffr_pred"] > 0 and res["regions"]["d0-10m"]["ffr_pred"] == 0


def test_the_near_object_band_surrounds_object_boxes_not_walls():
    from ocgf.evaluation.metrics import regions
    g = gt_masks(street_layers())
    near = regions(GRID, g, MetricConfig())["near_object_2m"]
    assert near[CAR].all() and near[GRID.index(25.5, 0.0)] and not near[GRID.index(27.0, 0.0)]
    assert not near[GRID.index(40.0, 8.1)]                              # beside the wall, far from any object


def test_unobserved_road_behind_the_car_is_a_hazard_not_free():
    layers = street_layers()
    g = gt_masks(layers)
    behind = (XS >= 25) & (np.abs(YS) < 1)
    assert g["hazard"][behind].all() and not g["free"][behind].any()
    probs = perfect(layers)
    probs["road"][behind], probs["unk"][behind] = 1.0, 0.0             # claims the hidden road is free
    ev = Evaluator()
    ev.add(probs, layers)
    assert ev.result()["regions"]["all"]["ffr_pred"] > 0


def test_results_do_not_depend_on_frame_order():
    rng = np.random.default_rng(0)
    frames = []
    for _ in range(3):
        layers = street_layers()
        frames.append(({k: rng.uniform(size=GRID.shape) for k in ("road", "occ", "unk")}, layers))
    a, b = Evaluator(), Evaluator()
    for p, l in frames:
        a.add(p, l)
    for p, l in reversed(frames):
        b.add(p, l)
    assert a.result() == b.result()


def test_risk_coverage_ends_at_full_coverage_and_config_is_reported():
    ev = Evaluator(cfg=MetricConfig(near_m=1.0))
    rng = np.random.default_rng(1)
    ev.add({k: rng.uniform(size=GRID.shape) for k in ("road", "occ", "unk")}, street_layers())
    res = ev.result()
    rc = res["risk_coverage"]
    assert rc[-1]["coverage"] == 1.0 and all(a["coverage"] <= b["coverage"] for a, b in zip(rc, rc[1:]))
    assert "near_object_1m" in res["regions"] and res["config"]["near_m"] == 1.0
    assert sum(b["count"] for b in res["calibration"]["bins"]) == GRID.shape[0] * GRID.shape[1]


def test_bounded_aurc_and_matched_recall_reward_ranking_free_road_first():
    layers = street_layers()
    good, rand = Evaluator(), Evaluator()
    good.add(perfect(layers), layers)
    rng = np.random.default_rng(2)
    rand.add({k: rng.uniform(size=GRID.shape) for k in ("road", "occ", "unk")}, layers)
    g, r = good.result(), rand.result()
    assert g["aurc_free"] == 0 < r["aurc_free"]                   # a perfect ranking claims only free road first
    assert g["ffr_at_recall"]["0.6"] == 0 and r["ffr_at_recall"]["0.6"] > 0.1   # random: about the hazard share
    rc = g["risk_coverage"]
    assert all(a["free_recall"] <= b["free_recall"] for a, b in zip(rc, rc[1:])) and rc[-1]["free_recall"] == 1.0


def new_layers():
    """street_layers with the layers added on 2026-12-04: the car moves, the pedestrian stands; the car's shadow."""
    layers = street_layers()
    layers["moving"] = CAR.copy()
    layers["object_shadow"] = (XS >= 24) & (np.abs(YS) < 1.5)
    return layers


def shifted(mask, cells):
    return np.roll(mask, cells, axis=1)                              # sideways; the free road never reaches the border


def test_edges_are_where_free_road_meets_something_else_never_the_grid_border():
    from ocgf.evaluation.metrics import edge
    assert not edge(np.ones(GRID.shape, bool)).any()
    e = edge(XS < 30)
    assert e.sum() == GRID.shape[1] and e[GRID.index(29.9, 0.0)] and not e[GRID.index(10.0, 19.9)]


def test_boundary_f_is_one_within_the_tolerance_and_drops_beyond_it():
    layers = street_layers()
    g = gt_masks(layers)
    res = {}
    for cells in (0, 1, 2, 4):
        probs = perfect(layers)
        probs["road"], probs["occ"], probs["unk"] = shifted(g["free"], cells).astype(float), 0 * probs["occ"], 0 * probs["unk"]
        ev = Evaluator()
        frame = ev.add(probs, layers)
        res[cells] = ev.result()["regions"]["all"]["boundary"]
        assert frame["all"]["boundary_f"] == res[cells]["f"]
    assert res[0] == {"precision": 1.0, "recall": 1.0, "f": 1.0}
    assert res[1]["f"] == res[2]["f"] == 1.0                          # 0.25 m and 0.5 m off: within the tolerance
    assert res[4]["f"] < 0.5                                          # 1 m off
    assert MetricConfig().to_dict()["boundary_tol_m"] == 0.5


def test_claiming_the_road_behind_the_car_costs_boundary_precision_and_shows_in_the_shadow_region():
    layers = new_layers()
    probs = perfect(layers)
    behind = (XS >= 25) & (XS < 35) & (np.abs(YS) < 1)
    probs["road"][behind], probs["unk"][behind] = 1.0, 0.0
    ev = Evaluator()
    ev.add(probs, layers)
    r = ev.result()["regions"]
    assert r["object_shadow"]["ffr_pred"] == 1.0                      # everything it calls free there is hidden
    assert r["all"]["boundary"]["precision"] < 1.0                     # its edge now runs inside the shadow


def test_near_object_band_splits_into_moving_and_static_objects():
    from ocgf.evaluation.metrics import regions
    g = gt_masks(new_layers())
    reg = regions(GRID, g, MetricConfig())
    ped = GRID.index(10.2, 3.2)
    assert reg["near_moving_2m"][CAR].all() and not reg["near_moving_2m"][ped]
    assert reg["near_static_2m"][ped] and not reg["near_static_2m"][CAR].any()
    assert (reg["near_moving_2m"] | reg["near_static_2m"]).sum() == reg["near_object_2m"].sum()
    layers = new_layers()
    probs = perfect(layers)
    probs["road"][CAR], probs["occ"][CAR] = 1.0, 0.0                   # misses the moving car
    ev = Evaluator()
    ev.add(probs, layers)
    r = ev.result()["regions"]
    assert r["near_moving_2m"]["ffr_pred"] > 0 and r["near_static_2m"]["ffr_pred"] == 0


def test_single_sensor_cells_are_seen_by_exactly_one_sensor():
    from ocgf.evaluation.metrics import regions
    layers = street_layers()
    one = regions(GRID, gt_masks(layers), MetricConfig())["single_sensor"]
    assert one[GRID.index(4.5, 0.0)] and not one[GRID.index(10.0, 0.0)] and not one[GRID.index(30.0, 0.0)]
    assert np.array_equal(one, layers["observed_lidar"] ^ layers["observed_cam"])


def test_regions_of_the_later_layers_count_only_the_frames_that_have_them():
    old, new = street_layers(), new_layers()
    ev = Evaluator()
    ev.add(perfect(old), old)
    r = ev.result()["regions"]
    assert "object_shadow" not in r and "near_moving_2m" not in r and r["single_sensor"]["frames"] == 1
    ev.add(perfect(new), new)
    r = ev.result()["regions"]
    assert r["all"]["frames"] == 2 and r["object_shadow"]["frames"] == r["near_static_2m"]["frames"] == 1
    assert r["object_shadow"]["cells"] == int(new["object_shadow"].sum())


def test_matched_recall_compares_a_cautious_and_a_bold_model_fairly():
    """Same claims at the 0.5 threshold, so the same plain ffr_pred; at equal free recall the confidence ranking
    decides: wrong claims ranked below the true free road cost nothing until that recall is passed."""
    layers = street_layers()
    g = gt_masks(layers)
    base = {k: v.copy() for k, v in perfect(layers).items()}
    noisy = {k: v.copy() for k, v in base.items()}
    wrong = g["hazard"] & (np.random.default_rng(3).uniform(size=GRID.shape) < 0.02)
    for k, v in (("road", 1.0), ("occ", 0.0), ("unk", 0.0)):           # confidently wrong: as sure as the free road
        noisy[k] = np.where(wrong, v, noisy[k])
    shy = {k: v.copy() for k, v in noisy.items()}
    for k, v in (("road", 0.97), ("occ", 0.0), ("unk", 0.0)):           # the same mistakes, less sure
        shy[k] = np.where(wrong, v, shy[k])
    res = {}
    for name, probs in (("noisy", noisy), ("shy", shy)):
        e = Evaluator()
        e.add(probs, layers)
        res[name] = e.result()
    assert res["noisy"]["regions"]["all"]["ffr_pred"] == res["shy"]["regions"]["all"]["ffr_pred"] > 0
    assert res["noisy"]["ffr_at_recall"]["0.7"] > 0 == res["shy"]["ffr_at_recall"]["0.7"]   # ranking decides
