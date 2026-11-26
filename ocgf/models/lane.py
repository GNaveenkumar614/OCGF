"""The student's lane path (branch lanes/v1): road markings, their direction and the ego lane, off by default.

It runs beside the road path at twice the resolution (lane grid 0.125 m, 400 x 320) and never feeds back into it, so
the road, occupancy and unknown outputs stay comparable with and without lanes:

  image head  lane_image [B, H/4, W/4]: the paint target in the image (stride 4), from the stride-8 fused camera
              features upsampled onto the stem's stride-4 level (the multi-task segmentation decoders of Selvarajan et
              al., Sci Rep 2026, as an idea; their code is AGPL and not used). Trained on the lane teacher's paint
              projected into the image, so it needs no human labels.
  F_C+        the stride-4 camera features lifted at each lane cell's ground point, zero where the camera cannot see it
  P~_L        a 3x3 conv over the paint raster P_L (the current scan's road-surface intensity;
              ocgf.datasets.lane_inputs)
  fusion      a learned gate of its own (ocgf mode; same form as the road gate, with Q upsampled) or concat + conv
  decoder     [fused, the road U-Net's features upsampled] -> two conv blocks -> lane (paint heatmap) and lane_dir
              (cos 2θ, sin 2θ) at 0.125 m
  ego head    [U-Net features, the lane decoder's features pooled to 0.25 m] -> ego [B, 200, 160]
Every parameter sits under this module (`lane.` in the state dict), so lane-only training can freeze the rest.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import conv_block, conv_bn_relu
from .camera import lift
from .ocgf import Gate

STEM4_CHANNELS = 64              # channels of the camera stem's stride-4 level (camera.CameraEncoder)


class LaneBranch(nn.Module):
    def __init__(self, channels: int, uses_camera: bool, uses_lidar: bool, gated: bool, q_channels: int = 0,
                 lane_channels: int = 32):
        super().__init__()
        lc = lane_channels
        self.uses_camera, self.uses_lidar = uses_camera, uses_lidar
        self.gated = gated and uses_camera and uses_lidar
        if uses_camera:
            self.image_head = nn.Sequential(conv_block(channels + STEM4_CHANNELS, lc), nn.Conv2d(lc, 1, 1))
            self.camera = conv_bn_relu(STEM4_CHANNELS, lc, 1)
        if uses_lidar:
            self.paint = conv_bn_relu(2, lc)
        if uses_camera and uses_lidar:
            self.gate = Gate(lc, "learned", q_channels) if self.gated else None
            self.fuse = nn.Identity() if self.gated else conv_bn_relu(2 * lc, lc)
        self.context = conv_bn_relu(channels, lc, 1)
        self.decoder = nn.Sequential(conv_block(2 * lc, lc), conv_block(lc, lc))
        self.heads = nn.Conv2d(lc, 3, 1)                        # lane, cos 2θ, sin 2θ
        self.ego = nn.Sequential(conv_block(channels + lc, lc), nn.Conv2d(lc, 1, 1))

    def forward(self, batch: dict, s8, s4, road_features, q=None) -> dict:
        """s8 [B, C, H/8, W/8], s4 [B, 64, H/4, W/4]: camera features (None without camera); road_features
        [B, C, nx, ny]: the road U-Net's output; q [B, Q, nx, ny]: reliability channels for the lane gate, or None."""
        out, feats = {}, []
        if self.uses_camera:
            up = F.interpolate(s8, size=s4.shape[-2:], mode="bilinear", align_corners=False)
            out["lane_image"] = self.image_head(torch.cat([up, s4.to(up.dtype)], dim=1))[:, 0]
            valid_c = batch["M_C_lane"]
            feats.append(lift(self.camera(s4), batch["grid_uv_lane"], valid_c))
        if self.uses_lidar:
            p_l = batch["P_L"].float()
            valid_l = p_l[:, 1] > 0
            feats.append(self.paint(p_l.to(feats[0].dtype if feats else p_l.dtype)))
        if len(feats) == 2 and self.gated:
            extra = F.interpolate(q, size=feats[0].shape[-2:], mode="nearest") if q is not None else None
            x, w = self.gate(feats[0], feats[1], valid_c, valid_l, extra)
            out["lane_gate_w"] = w
        elif len(feats) == 2:
            x = self.fuse(torch.cat(feats, dim=1))
        else:
            x = feats[0]
        ctx = F.interpolate(self.context(road_features), size=x.shape[-2:], mode="bilinear", align_corners=False)
        dec = self.decoder(torch.cat([x, ctx.to(x.dtype)], dim=1))
        h = self.heads(dec)
        out["lane"], out["lane_dir"] = h[:, 0], h[:, 1:3]
        pooled = F.avg_pool2d(dec, 2)
        out["ego"] = self.ego(torch.cat([road_features, pooled.to(road_features.dtype)], dim=1))[:, 0]
        return out
