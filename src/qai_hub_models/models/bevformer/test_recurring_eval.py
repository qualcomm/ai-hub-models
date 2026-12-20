# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Unit tests for BEVFormer's recurring (prev_bev feedback) eval seam.

These exercise ``BEVFormerApp.run_model_for_eval`` with a tiny fake component
(no checkpoint / nuScenes data / device), verifying the two behaviours the
generic collection eval pipeline relies on:

1. The leading batch dim added by the dataloader (batch size 1) is dropped so
   the component sees per-frame unbatched tensors.
2. Each frame's ``bev_embed`` output is carried forward as the next frame's
   ``prev_bev`` input (frame 0 uses the zeros placeholder).
"""

from __future__ import annotations

import numpy as np
import torch

from qai_hub_models.models.bevformer.app import BEVFormerApp
from qai_hub_models.models.bevformer.constants import BEV_H, BEV_W, EMBED_DIMS
from qai_hub_models.models.bevformer.model import TemporalRollout


class _FakeComponent:
    """Returns a constant bev_embed (frame index + 1) so feedback is checkable."""

    def __init__(self) -> None:
        self.n = 0
        self.seen_prev_bev: list[torch.Tensor] = []
        self.seen_image_shape: tuple[int, ...] | None = None

    def __call__(
        self,
        image: torch.Tensor,
        use_prev_bev: torch.Tensor,
        prev_bev: torch.Tensor,
        can_bus: torch.Tensor,
        lidar2img: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.seen_prev_bev.append(prev_bev.clone())
        self.seen_image_shape = tuple(image.shape)
        self.n += 1
        bev = torch.full((BEV_H * BEV_W, 1, EMBED_DIMS), float(self.n))
        return bev, torch.zeros(1, 1, 900, 10), torch.zeros(1, 1, 900, 10)


def _batched_frame(frame_idx: int = 0) -> tuple[torch.Tensor, ...]:
    """A single frame with the leading batch dim the dataloader adds (size 1).

    Dataset now yields (image, can_bus_absolute, lidar2img, frame_idx) — 4 inputs.
    """
    return (
        torch.zeros(1, 6, 3, 480, 800),  # image
        torch.zeros(1, 18),  # can_bus absolute
        torch.zeros(1, 1, 6, 4, 4),  # lidar2img
        torch.tensor([[float(frame_idx)]]),  # frame_idx (batch-1)
    )


def test_app_is_recurring() -> None:
    assert BEVFormerApp.is_recurring is True


def test_run_model_for_eval_unbatches_and_feeds_bev_embed_forward() -> None:
    comp = _FakeComponent()
    app = BEVFormerApp.from_components([comp])

    # Drive two frames: frame_idx=0 (scene start) then frame_idx=1 (within scene).
    list(app.run_model_for_eval(_batched_frame(frame_idx=0), model_batch_size=1))
    list(app.run_model_for_eval(_batched_frame(frame_idx=1), model_batch_size=1))

    # The batch dim was dropped: the component saw an unbatched (6,3,480,800).
    assert comp.seen_image_shape == (6, 3, 480, 800)

    # Frame 0 used the zeros placeholder; frame 1 used frame 0's bev_embed
    # (constant 1.0), reshaped to (1, BEV_H, BEV_W, EMBED_DIMS).
    assert comp.seen_prev_bev[0].shape == (1, BEV_H, BEV_W, EMBED_DIMS)
    assert torch.all(comp.seen_prev_bev[0] == 0.0)
    assert torch.all(comp.seen_prev_bev[1] == 1.0)


def test_temporal_rollout_scene_derivation_over_two_scenes() -> None:
    """begin_frame_by_idx must start a scene only at frame_idx==0.

    Guards the calibration-callback bug: passing the raw frame_idx as the scene
    token would reset prev_bev every frame (scene start True for all), calibrating
    with no temporal feedback. The shared derivation must give [T,F,F,F,T,F,F]
    over two scenes' indices, with use_prev_bev 0 only at scene starts.
    """
    frame_indices = [0, 1, 2, 3, 0, 1, 2]
    expected_scene_start = [True, False, False, False, True, False, False]
    expected_use_prev_bev = [0, 1, 1, 1, 0, 1, 1]

    state = TemporalRollout()
    scene_starts = []
    use_prev_bev_seen = []
    for idx in frame_indices:
        can_bus = np.ones(18, dtype=np.float32)
        scene_starts.append(state.begin_frame_by_idx(can_bus, idx))
        use_prev_bev_seen.append(int(state.use_prev_bev[0]))
        # Simulate the model output fed back as next frame's prev_bev.
        state.update(np.ones((BEV_H * BEV_W, 1, EMBED_DIMS), dtype=np.float32))

    assert scene_starts == expected_scene_start
    assert use_prev_bev_seen == expected_use_prev_bev
