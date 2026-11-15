"""KITTI raw drives (e.g. 2011_10_03/2011_10_03_drive_0042_sync), read in place for inference demos.

Layout: <drive>/image_0c/data/<frame:010d>.png and <drive>/velodyne_points/data/<frame:010d>.bin, the calibration
(calib_cam_to_cam.txt, calib_velo_to_cam.txt) in the date folder above the drive or in the drive folder. The left
colour camera (image_02) is used: image_00 and image_01 are greyscale, and the student was trained on KITTI-360's
colour camera. Every frame with both an image and a scan is usable: no frame index, poses or labels are needed.

Scans come back as a prepared KITTI-360 scan does: float32 [N, 5] (x, y, z, intensity, ring), the ring recovered from
the raw point order before cropping to the same box. Same sensor (HDL-64E) and axes (x forward, y left, z up).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..geometry.calib import kitti_raw_camera
from .ids import frame_id
from .velodyne import CropBox, read_bin, ring_index

DATASET = "kitti_raw"
CALIB_FILES = ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt")


def find_calibration(drive_dir) -> Path:
    """The folder holding the drive's calibration: the date folder above it (KITTI's layout) or the drive itself."""
    drive_dir = Path(drive_dir)
    for folder in (drive_dir, drive_dir.parent):
        if all((folder / name).is_file() for name in CALIB_FILES):
            return folder
    raise FileNotFoundError(f"no {' and '.join(CALIB_FILES)} in {drive_dir} or {drive_dir.parent}")


class KittiRawSequence:
    """A KITTI raw drive with what predict.py and ScanFrames read: camera, usable_frames, fid, image, points."""

    def __init__(self, drive_dir, cam: int = 2, crop: CropBox = CropBox()):
        self.drive = Path(drive_dir)
        self.sequence, self.cam, self.crop = self.drive.name, cam, crop
        self.paths = {"calibration": find_calibration(self.drive),
                      "images": self.drive / f"image_{cam:02d}" / "data",
                      "scans": self.drive / "velodyne_points" / "data"}
        self.camera = kitti_raw_camera(self.paths["calibration"], cam)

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

    def staged(self, frames, stage_dir, threads: int = 32, log=print) -> "KittiRawSequence":
        """The same drive with these frames' images and scans (and the calibration) copied to stage_dir/<drive> with
        parallel readers: /kaggle/input is slow per file."""
        from ..utils.staging import parallel_copy

        dst = Path(stage_dir) / self.sequence
        jobs = [(self.paths["calibration"] / name, dst / name) for name in CALIB_FILES]
        per_frame = (("images", f"image_{self.cam:02d}", ".png"), ("scans", "velodyne_points", ".bin"))
        for f in sorted({int(f) for f in frames}):
            for key, folder, suffix in per_frame:
                jobs.append((self.paths[key] / f"{f:010d}{suffix}", dst / folder / "data" / f"{f:010d}{suffix}"))
        parallel_copy(jobs, threads, log)
        return KittiRawSequence(dst, self.cam, self.crop)
