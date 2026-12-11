"""KITTI raw drives (e.g. 2011_10_03/2011_10_03_drive_0042_sync), read in place: inference demos, the lane teacher,
and lane-only training of the lane path (never the free-space model; decided 2026-11-28).

Layout: <drive>/image_0c/data/<frame:010d>.png and <drive>/velodyne_points/data/<frame:010d>.bin, the calibration
(calib_cam_to_cam.txt, calib_velo_to_cam.txt) in the date folder above the drive or in the drive folder. The left
colour camera (image_02) is used: image_00 and image_01 are greyscale, and the student was trained on KITTI-360's
colour camera. Every frame with both an image and a scan is usable: no frame index, poses or labels are needed.

Poses (only for the lane teacher, which accumulates scans): from the drive's OXTS GPS/IMU (oxts/data/<frame>.txt), as
the raw devkit's convertOxtsToPose does, and calib_imu_to_velo.txt for the IMU-to-Velodyne transform. GPS/IMU poses are
less precise than KITTI-360's SLAM poses, so accumulated markings may come out slightly blurred.

track_yaw_deg (2026-12-11): a heading correction of that chain. On drive 0042, notebook 11's offset diagnosis found the
lane teacher's accumulated paint turned right of the current scan's own paint, more with distance and the same in
almost every frame: a constant heading error between the GPS/IMU track and the Velodyne (the yaw of calib_imu_to_velo
or a bias of the OXTS heading; for relative poses the two are the same). The correction turns the travelled
displacement, as the Velodyne sees it, by track_yaw_deg (positive: to the left). It is estimated per drive from the
LiDAR alone (scripts/estimate_track_yaw.py) and only changes the poses: images, scans and the camera are untouched.

Scans come back as a prepared KITTI-360 scan does: float32 [N, 5] (x, y, z, intensity, ring), the ring recovered from
the raw point order before cropping to the same box. Same sensor (HDL-64E) and axes (x forward, y left, z up).
"""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image

from ..geometry.calib import kitti_raw_camera, read_calib_file
from ..geometry.transforms import invert_rigid, rigid
from .ids import frame_id
from .velodyne import CropBox, read_bin, ring_index

DATASET = "kitti_raw"
CALIB_FILES = ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt")
IMU_CALIB = "calib_imu_to_velo.txt"
EARTH_RADIUS = 6378137.0                   # m, as in the raw devkit


def oxts_poses(oxts: np.ndarray) -> np.ndarray:
    """[N, 4, 4] IMU -> world from OXTS rows (lat, lon, alt, roll, pitch, yaw, ...), as the raw devkit's
    convertOxtsToPose: a Mercator projection scaled at the first row's latitude, rotation Rz(yaw) Ry(pitch) Rx(roll),
    and the first pose moved to the origin."""
    lat, lon, alt, roll, pitch, yaw = (np.asarray(oxts, np.float64)[:, k] for k in range(6))
    scale = np.cos(np.radians(lat[0]))
    tx = scale * EARTH_RADIUS * np.radians(lon)
    ty = scale * EARTH_RADIUS * np.log(np.tan(np.radians(90.0 + lat) / 2))
    out = np.zeros((len(lat), 4, 4))
    for i in range(len(lat)):
        cr, sr, cp, sp, cy, sy = (np.cos(roll[i]), np.sin(roll[i]), np.cos(pitch[i]), np.sin(pitch[i]),
                                  np.cos(yaw[i]), np.sin(yaw[i]))
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        out[i] = rigid(Rz @ Ry @ Rx, (tx[i], ty[i], alt[i]))
    return invert_rigid(out[0]) @ out if len(out) else out


def find_calibration(drive_dir) -> Path:
    """The folder holding the drive's calibration: the date folder above it (KITTI's layout) or the drive itself."""
    drive_dir = Path(drive_dir)
    for folder in (drive_dir, drive_dir.parent):
        if all((folder / name).is_file() for name in CALIB_FILES):
            return folder
    raise FileNotFoundError(f"no {' and '.join(CALIB_FILES)} in {drive_dir} or {drive_dir.parent}")


class KittiRawSequence:
    """A KITTI raw drive with what predict.py and ScanFrames read: camera, usable_frames, fid, image, points."""

    def __init__(self, drive_dir, cam: int = 2, crop: CropBox = CropBox(), track_yaw_deg: float = 0.0):
        self.drive = Path(drive_dir)
        self.sequence, self.cam, self.crop = self.drive.name, cam, crop
        self.track_yaw_deg = float(track_yaw_deg)          # heading correction of the poses (module docstring)
        self.paths = {"calibration": find_calibration(self.drive),
                      "images": self.drive / f"image_{cam:02d}" / "data",
                      "scans": self.drive / "velodyne_points" / "data",
                      "oxts": self.drive / "oxts" / "data"}
        self.camera = kitti_raw_camera(self.paths["calibration"], cam)

    @cached_property
    def _T_pose_lidar_calib(self) -> np.ndarray:
        path = self.paths["calibration"] / IMU_CALIB
        if not path.is_file():
            raise FileNotFoundError(f"no {IMU_CALIB} in {self.paths['calibration']}: poses need it")
        c = read_calib_file(path)
        return invert_rigid(rigid(c["R"].reshape(3, 3), c["T"]))

    @property
    def T_pose_lidar(self) -> np.ndarray:
        """Velodyne -> IMU (the OXTS pose frame), from calib_imu_to_velo.txt (IMU -> Velodyne), with the heading
        correction: T @ Rz(-track_yaw) turns every displacement seen in the Velodyne frame by +track_yaw."""
        if not self.track_yaw_deg:
            return self._T_pose_lidar_calib
        a = np.radians(-self.track_yaw_deg)
        Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        return self._T_pose_lidar_calib @ rigid(Rz, np.zeros(3))

    @cached_property
    def _T_world_imu(self) -> dict[int, np.ndarray]:
        files = sorted(self.paths["oxts"].glob("*.txt"))
        if not files:
            return {}
        rows = np.array([np.loadtxt(p, dtype=np.float64).reshape(-1)[:6] for p in files])
        return dict(zip((int(p.stem) for p in files), oxts_poses(rows)))

    def posed_frames(self) -> np.ndarray:
        """Frames with an OXTS pose, sorted."""
        return np.array(sorted(self._T_world_imu), dtype=np.int64)

    def T_world_lidar(self, frame: int) -> np.ndarray:
        if frame not in self._T_world_imu:
            raise KeyError(f"{self.fid(frame)} has no OXTS pose")
        return self._T_world_imu[frame] @ self.T_pose_lidar

    @cached_property
    def index(self) -> dict[str, np.ndarray]:
        """A frame index like a prepared KITTI-360 drive's, over the frames with an OXTS pose: frame, usable (image
        and scan stored too), odometer_m (distance driven, from the poses), x_world, y_world. Distance-based splits
        (ocgf.datasets.splits) and frame pairing read it."""
        posed = self.posed_frames()
        usable = set(self.usable_frames().tolist())
        xyz = np.array([self.T_world_lidar(int(f))[:3, 3] for f in posed]).reshape(-1, 3)
        odo = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))] if len(posed) else np.zeros(0)
        return {"frame": posed, "usable": np.array([int(f) in usable for f in posed], bool), "odometer_m": odo,
                "x_world": xyz[:, 0], "y_world": xyz[:, 1]}

    def scan_frames(self) -> list[int]:
        return sorted(int(p.stem) for p in self.paths["scans"].glob("*.bin"))

    def usable_frames(self) -> np.ndarray:
        """Frames with both an image and a scan, sorted."""
        images = {int(p.stem) for p in self.paths["images"].glob("*.png")}
        scans = {int(p.stem) for p in self.paths["scans"].glob("*.bin")}
        return np.array(sorted(images & scans), dtype=np.int64)

    def fid(self, frame: int) -> str:
        return frame_id(DATASET, self.sequence, frame)

    def image(self, frame: int) -> np.ndarray:
        return np.asarray(Image.open(self.paths["images"] / f"{frame:010d}.png").convert("RGB"))

    def points(self, frame: int) -> np.ndarray:
        raw = read_bin(self.paths["scans"] / f"{frame:010d}.bin")
        ring = ring_index(raw)                             # before any crop: the order carries the rings
        keep = self.crop.mask(raw)
        return np.column_stack([raw[keep], ring[keep]]).astype(np.float32)

    def staged(self, frames, stage_dir, threads: int = 32, log=print, images: bool = True) -> "KittiRawSequence":
        """The same drive with these frames' images (unless images=False) and scans, the calibration and every OXTS
        file (poses need the whole path) copied to stage_dir/<drive> with parallel readers: /kaggle/input is slow per
        file. The heading correction carries over."""
        from ..utils.staging import parallel_copy

        dst = Path(stage_dir) / self.sequence
        names = CALIB_FILES + ((IMU_CALIB,) if (self.paths["calibration"] / IMU_CALIB).is_file() else ())
        jobs = [(self.paths["calibration"] / name, dst / name) for name in names]
        jobs += [(p, dst / "oxts" / "data" / p.name) for p in sorted(self.paths["oxts"].glob("*.txt"))]
        per_frame = ((("images", f"image_{self.cam:02d}", ".png"),) if images else ()) \
            + (("scans", "velodyne_points", ".bin"),)
        for f in sorted({int(f) for f in frames}):
            for key, folder, suffix in per_frame:
                jobs.append((self.paths[key] / f"{f:010d}{suffix}", dst / folder / "data" / f"{f:010d}{suffix}"))
        parallel_copy(jobs, threads, log)
        return KittiRawSequence(dst, self.cam, self.crop, self.track_yaw_deg)
