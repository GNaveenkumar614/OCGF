"""Lane teacher (branch lanes/v1, KITTI-360): road markings and the ego lane from accumulated LiDAR intensity.

Training-time supervision only (it uses future scans and the future path), never a model input; the student never
imports it. No human labels: the paint threshold and lane geometry are physical defaults (config.py).
"""
