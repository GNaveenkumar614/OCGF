"""Settings of the lane teacher (OCGF code). Physical defaults, never tuned on ground truth: KITTI-360 has no lane
labels."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class LaneConfig:
    # road-surface returns of each scan (the student's ground fit, current scan only)
    surface_band: float = 0.10             # m: |z - z_g| below this is the road surface
    min_range: float = 3.0                 # m from the LiDAR: nearer returns hit the ego car or come at steep angles
    max_range: float = 25.0                # m: farther returns are sparse and graze the road; nearer frames cover there
    min_ring_returns: int = 50             # a ring with fewer surface returns in a scan is left out (no stable median)
    # accumulation over neighbouring scans (SLAM poses; the teacher may use past and future scans, the student never)
    window_back: float = 25.0              # m of travel before the frame ...
    window_ahead: float = 75.0             # ... and after it: covers x in [0, 50) at up to max_range from each scan
    neighbour_step: float = 1.0            # m: at most one scan per this much travel (drive 0000 stores every frame)
    raster_res: float = 0.05               # m: fine raster for paint detection (markings are 0.10-0.30 m wide)
    # paint: brighter than the road around it (intensity / that ring's road median, so the road is about 1)
    smooth_sigma: float = 0.05             # m: count-weighted smoothing of the cell means (2-3 returns are noisy)
    background_sigma: float = 0.5          # m: the local road level the residual is taken against
    noise_sigma: float = 1.0               # m: the residual's local spread, for z
    min_support: float = 1.0               # smoothed returns per cell below this: no evidence
    paint_contrast: float = 0.15           # residual above this (15 % above the local road) ...
    paint_z: float = 3.0                   # ... and z above this is paint
    uncertain_contrast: float = 0.05       # residual above this and z above uncertain_z, not paint: ignored by the
    uncertain_z: float = 1.5               # target (worn markings), never called plain road
    min_paint_area: float = 0.05           # m^2: smaller bright specks are uncertain, not paint
    heatmap_sigma: float = 0.15            # m: lane target = exp(-d^2 / 2 sigma^2), d = distance to the nearest paint
    coverage_radius: float = 0.3           # m: a lane cell is known when a fine cell this close has returns
    direction_sigma: float = 0.15          # m: structure-tensor smoothing for the line direction
    min_coherence: float = 0.5             # direction only where the paint is line-like (not arrows or blobs)
    # road edges, for a lane side without paint (a centre line with a kerb or parked cars on the other side)
    ground_band: float = 0.3               # m: returns this close to z_g build the height map (kerbs are 0.1-0.2 m)
    obstacle_min: float = 0.3              # m above z_g: returns between obstacle_min ...
    obstacle_max: float = 3.0              # ... and obstacle_max are obstacles (as in the evaluation GT)
    edge_res: float = 0.1                  # m: cells of the height map and of the obstacle raster
    kerb_step: float = 0.07                # m: a height change this large ...
    kerb_span: float = 0.3                 # ... within this lateral distance is a kerb
    obstacle_scans: int = 3                # a persistent obstacle: at least this many scans, and ...
    obstacle_ratio: float = 0.5            # ... this share of the scans observing the cell, see an obstacle there
    obstacle_clearance: float = 0.2        # m around an obstacle where the height map is not used (car bottoms)
    min_edge_offset: float = 1.0           # m: a kerb or obstacle nearer to the path than this blocks that side
    require_paint_side: bool = True        # an ego lane needs paint on at least one side (unmarked streets: none)
    # ego lane: the nearest boundary (paint, else kerb or obstacle) left and right of the path
    trajectory_length: float = 50.0        # m of future path (as the road teacher)
    search_margin: float = 10.0            # m of raster and path beyond the grid's back and front edges, so a dash
                                           # outside the grid still anchors the lane boundary at its edge
    slice_step: float = 0.25               # m of path between lateral slices
    max_angle: float = 20.0                # deg: a boundary is line-like paint (min_coherence) this close to the path
                                           # direction; blobs, crossings and stop lines are not
    min_offset: float = 0.5                # m: paint nearer to the path than this is not a lane boundary
    max_offset: float = 3.5                # m: a boundary farther than this to one side is not found (any kind)
    min_width: float = 2.2                 # m: a narrower or ...
    max_width: float = 5.0                 # ... wider lane is rejected (e.g. parking-bay lines across a whole street)
    max_gap: float = 10.0                  # m of path: boundaries missing over a shorter stretch (dashes) are bridged
    smooth_slices: int = 9                 # median over this many slices (about 2 m) removes single bad slices
    min_lane_length: float = 5.0           # m of path: a shorter ego-lane stretch is dropped (the ends of a crossing
                                           # marking made a 1 m "lane" on drive 0000, frame 7403)
    outside_margin: float = 1.5            # m beyond each boundary labelled "not ego lane"
    # camera lines (lane teacher v2, camera.py): used only for frames whose camera lines are given
    camera_line_width: float = 0.15        # m: a camera line is drawn this wide (the model gives centre lines; a lane
                                           # line is 0.10-0.30 m wide)
    camera_densify_px: float = 1.0         # px between the image points a camera line is lifted at
    camera_join: float = 4.0               # m: lifted points farther apart are not joined (one image row spans about
                                           # 2 m of road at 50 m, 3 m at 60 m)
    camera_ground_sigma: float = 0.5       # m: smoothing of the accumulated ground height the lines are lifted to
    camera_tolerance: float = 0.1          # m: camera paint this close to LiDAR paint agrees with it
    camera_min_score: float = 0.0          # camera lines with a lower existence score are left out
    # "no lane" targets (lane teacher v3, branch lanes/ego-lane-1, ego_lane.no_line_slices): only for frames labelled
    # with camera lines, because the LiDAR and the camera must both see no line
    no_lane_targets: bool = False          # v3: ego target 0 along a path stretch where neither sensor sees any line
    no_lane_min_length: float = 10.0       # m of path: a shorter no-line stretch stays unknown
    no_lane_min_observed: float = 0.9      # share of a slice's road span (path to the first kerb or obstacle, else
                                           # max_offset, per side) that LiDAR returns cover, and the share the camera
                                           # sees; a slice with less stays unknown
    no_lane_ignore_conflict: bool = False  # v3a (2026-12-31): a camera line drawn on asphalt the LiDAR saw clearly
                                           # without paint (camera outcome conflict, already ignored for the paint
                                           # target) does not block a no-line slice; a camera line where the LiDAR is
                                           # undecided still does. On drive 0000 (almost unmarked) 96 % of the camera
                                           # line cells were conflict, and v3 labelled 0.1 % of the path no lane

    @classmethod
    def from_dict(cls, values: dict | None) -> "LaneConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (values or {}).items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)
