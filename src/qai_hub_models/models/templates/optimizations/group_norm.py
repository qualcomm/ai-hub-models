# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import torch
from torch import nn

from qai_hub_models.models.templates.common import replace_module_recursively


class DecomposedGroupNorm(nn.Module):
    """
    Numerically equivalent `nn.GroupNorm` whose affine is a plain Mul/Add.

    An exported GroupNorm's shift gets an int32 "bias" encoding that HTP can't
    dequantize (w8a16), and some runtimes lack a native GroupNormalization op.
    """

    def __init__(self, group_norm: nn.GroupNorm) -> None:
        super().__init__()
        self.num_groups = group_norm.num_groups
        self.eps = group_norm.eps
        self.weight = group_norm.weight
        self.bias = group_norm.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x
            Input activations, shape (n, c, ...).

        Returns
        -------
        normed : torch.Tensor
            Group-normalized `x`, same shape as input.
        """
        n, c = x.shape[0], x.shape[1]
        groups = x.reshape(n, self.num_groups, -1)
        mean = groups.mean(dim=-1, keepdim=True)
        var = ((groups - mean) ** 2).mean(dim=-1, keepdim=True)
        normed = ((groups - mean) * torch.rsqrt(var + self.eps)).reshape(x.shape)
        if self.weight is None:
            return normed
        affine_shape = (1, c) + (1,) * (x.dim() - 2)
        return normed * self.weight.reshape(affine_shape) + self.bias.reshape(
            affine_shape
        )


def decompose_group_norms(module: nn.Module) -> None:
    """Replaces every `nn.GroupNorm` under `module` with a `DecomposedGroupNorm`."""
    replace_module_recursively(module, nn.GroupNorm, DecomposedGroupNorm)
