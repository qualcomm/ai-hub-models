# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Shared constants for BEVFormer-tiny.

Single source of truth for all values used across model.py, dataset.py,
app.py and evaluator.py.  No heavy imports here -- this module must be
importable without mmcv, nuscenes-devkit, or torch being present.
"""

from __future__ import annotations

import numpy as np

# BEV grid dimensions and embedding size
BEV_H: int = 50
BEV_W: int = 50
EMBED_DIMS: int = 256
BEV_SEQ_LEN: int = BEV_H * BEV_W  # 2500

# Fixed multi-camera input image dimensions (BEVFormer-tiny is single-shape)
NUM_CAMS: int = 6
IMG_CHANNELS: int = 3
IMG_H: int = 480
IMG_W: int = 800

# Detection head output: NUM_QUERIES object queries; NUM_CLASSES defined below
# (= len(CLASS_NAMES)).
NUM_QUERIES: int = 900


def zero_prev_bev() -> np.ndarray:
    """Zero ``prev_bev`` state ``(1, BEV_H, BEV_W, EMBED_DIMS)`` float32.

    The scene-start / no-history BEV feedback tensor, built in one place. numpy
    (this module stays torch-free); torch callers wrap with ``torch.from_numpy``.
    """
    return np.zeros((1, BEV_H, BEV_W, EMBED_DIMS), dtype=np.float32)


# Camera stacking order (must match the trained checkpoint)
CAM_NAMES: list[str] = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

# nuScenes 3-D detection classes in the order the model head outputs them
CLASS_NAMES: list[str] = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]

# Number of detection classes the head outputs (last dim of cls_scores).
NUM_CLASSES: int = len(CLASS_NAMES)

# BEV point-cloud range [xmin, ymin, zmin, xmax, ymax, zmax] in metres
PC_RANGE: list[float] = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

# Post-decode box-centre filter range (wider than PC_RANGE)
POST_CENTER_RANGE: list[float] = [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0]

# ImageNet mean / std the backbone was trained / calibrated against (BGR→RGB)
IMG_MEAN: np.ndarray = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMG_STD: np.ndarray = np.array([58.395, 57.12, 57.375], dtype=np.float32)

# Image resize and pad parameters (applied in NuscenesBEVFormerDataset)
IMAGE_SCALE: float = 0.5  # 1600x900 → 800x450
SIZE_DIVISOR: int = 32  # pad to 480x800

# nuScenes attribute assigned to static / slow objects.
# Mirrors mmdet3d NuScenesDataset.DefaultAttribute.
# Note: for a *moving* pedestrian this returns "pedestrian.standing" (matching
# the mmdet3d reference).  BEVDet returns "pedestrian.moving" instead -- the
# difference affects NDS but a deliberate cross-model alignment is pending.
DEFAULT_ATTRIBUTE: dict[str, str] = {
    "car": "vehicle.parked",
    "truck": "vehicle.parked",
    "trailer": "vehicle.parked",
    "bus": "vehicle.parked",
    "construction_vehicle": "vehicle.parked",
    "bicycle": "cycle.without_rider",
    "motorcycle": "cycle.without_rider",
    "pedestrian": "pedestrian.standing",
    "traffic_cone": "",
    "barrier": "",
}

# Velocity magnitude threshold (m/s) above which an object is considered moving
MOVING_THRESHOLD: float = 0.2

# Top-k predictions retained per frame before the post-centre-range filter
MAX_DETECTIONS_PER_FRAME: int = 300
