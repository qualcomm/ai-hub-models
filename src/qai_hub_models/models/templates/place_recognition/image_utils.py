# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn.functional as F


def resize_to_input_spec(
    image_nchw: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """
    Resize an [N, C, H, W] image batch to (height, width).

    Shared by the dataset, the app, and sample inputs so calibration, eval and
    inference all preprocess identically. antialias=True matches torchvision's
    transforms.Resize, which the upstream models use.
    """
    return F.interpolate(
        image_nchw,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
