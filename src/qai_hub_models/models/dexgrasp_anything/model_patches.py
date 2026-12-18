# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import contextvars
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import cast

import torch
from torch import nn

from qai_hub_models.models.dexgrasp_anything.external_repos.dexgrasp_anything.models.model import (
    pointops,
)
from qai_hub_models.models.dexgrasp_anything.external_repos.dexgrasp_anything.models.model.pointtransformer import (
    TransitionDown,
)
from qai_hub_models.models.templates.common import apply_module_function_recursively

# All 4 downsampling TransitionDown layers (enc2-enc5) use stride=4; enc1 is
# stride=1 and does no FPS.
_FPS_STRIDE = 4
_NUM_FPS_STAGES = 4


def fps_stage_sizes(num_points: int) -> tuple[int, ...]:
    """Point count after each FPS downsample stage, given the full-resolution point count."""
    return tuple(num_points // _FPS_STRIDE**k for k in range(1, _NUM_FPS_STAGES + 1))


def compute_fps_topology(
    pos: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    FPS topology is pure geometry (depends only on point coordinates, not
    learned weights): chains the same `pointops.furthestsampling` calls
    `_TopologyAwareTransitionDown` makes internally, without running the
    encoder. Assumes a single object (`offset.shape == (1,)`), matching every
    caller in this model.
    """
    p, o = pos.contiguous(), offset.int()
    fps_idx = []
    for _ in range(_NUM_FPS_STAGES):
        n_o = o // _FPS_STRIDE
        idx = pointops.furthestsampling(p, o, n_o)
        fps_idx.append(idx)
        p, o = p[idx.long(), :], n_o
    return cast(
        "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]", tuple(fps_idx)
    )


# Export-time hook: hoists TransitionDown's FurthestSampling index (data-dependent,
# non-traceable by torch.onnx.export) out of the graph. replay_topology() feeds
# precomputed index tensors (from compute_fps_topology()) back in call order
# instead of recomputing them. A ContextVar, not a module global, so nested/
# concurrent replay calls each get their own state instead of clobbering a shared
# one.
_topology_ctx: contextvars.ContextVar[list[torch.Tensor] | None] = (
    contextvars.ContextVar("topology_ctx", default=None)
)


@contextmanager
def replay_topology(fps_idx: Sequence[torch.Tensor]) -> Iterator[None]:
    state = list(fps_idx)
    token = _topology_ctx.set(state)
    try:
        yield
    finally:
        _topology_ctx.reset(token)
    if state:
        raise ValueError(
            f"replay_topology left {len(state)} FPS index tensor(s) unused -- "
            "the wrapped call(s) consumed fewer stages than provided."
        )


class _TopologyAwareTransitionDown(nn.Module):
    """
    Numerically equivalent `TransitionDown` (`stride != 1`) whose FurthestSampling
    index is replayed via `replay_topology` instead of always being recomputed,
    so export can trace it as an explicit tensor input.

    `forward()`'s n_o/idx/n_p computation mirrors TransitionDown.forward at
    https://github.com/4DVLab/DexGrasp-Anything/blob/86353d710ca71d0f547f0d8b15cc8ca959c78163/models/model/pointtransformer.py#L59-L65
    (see dexgrasp_anything_patches.diff for the same lines' cuda->cpu patch).
    """

    def __init__(self, transition_down: TransitionDown) -> None:
        super().__init__()
        self.stride = transition_down.stride
        self.nsample = transition_down.nsample
        self.linear = transition_down.linear
        self.bn = transition_down.bn
        self.relu = transition_down.relu
        self.pool = transition_down.pool

    def _fps_index(
        self, p: torch.Tensor, o: torch.Tensor, n_o: torch.Tensor
    ) -> torch.Tensor:
        state = _topology_ctx.get()
        if state is None:
            return pointops.furthestsampling(p, o, n_o)
        if not state:
            raise ValueError(
                "replay_topology's FPS index list is exhausted -- the wrapped "
                "call(s) consumed more stages than provided."
            )
        idx = state.pop(0)
        expected_len = int(n_o[-1].item())
        if idx.shape[0] != expected_len:
            raise ValueError(
                f"Replayed FPS index has length {idx.shape[0]}, expected "
                f"{expected_len} -- topology doesn't match this call's point count."
            )
        return idx

    def forward(self, pxo: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        p, x, o = pxo  # (n, 3), (n, c), (b)
        p = p.float()
        x = x.float()
        o = o.int()
        n_o_list, count = [o[0].item() // self.stride], o[0].item() // self.stride
        for i in range(1, o.shape[0]):
            count += (o[i].item() - o[i - 1].item()) // self.stride
            n_o_list.append(count)
        n_o = torch.tensor(n_o_list, dtype=torch.int32, device=o.device)
        idx = self._fps_index(p, o, n_o)
        n_p = p[idx.long(), :]  # (m, 3)
        grouped = pointops.queryandgroup(
            self.nsample, p, n_p, x, None, o, n_o, use_xyz=True
        )
        pooled = self.relu(self.bn(self.linear(grouped).transpose(1, 2).contiguous()))
        return [n_p, self.pool(pooled).squeeze(-1), n_o]


def make_topology_aware(module: nn.Module) -> None:
    def apply_fn(child: TransitionDown, pmodule: nn.Module, name: str) -> None:
        if child.stride != 1:
            setattr(pmodule, name, _TopologyAwareTransitionDown(child))

    apply_module_function_recursively(module, TransitionDown, apply_fn)
