# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import pytest
import torch
from torch import nn

from qai_hub_models.models.templates.optimizations.group_norm import (
    DecomposedGroupNorm,
    decompose_group_norms,
)


def _randomized_group_norm(
    num_groups: int, channels: int, affine: bool
) -> nn.GroupNorm:
    group_norm = nn.GroupNorm(num_groups, channels, eps=1e-4, affine=affine)
    if affine:
        nn.init.normal_(group_norm.weight)
        nn.init.normal_(group_norm.bias)
    return group_norm


@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("shape", [(2, 8), (2, 8, 5), (2, 8, 4, 6)])
def test_matches_nn_group_norm(shape: tuple[int, ...], affine: bool) -> None:
    group_norm = _randomized_group_norm(4, shape[1], affine)
    x = torch.randn(*shape)
    torch.testing.assert_close(
        DecomposedGroupNorm(group_norm)(x), group_norm(x), atol=1e-5, rtol=1e-5
    )


def test_decompose_group_norms_replaces_nested_modules() -> None:
    model = nn.Sequential(
        nn.Conv1d(3, 8, 1),
        _randomized_group_norm(4, 8, affine=True),
        nn.Sequential(nn.ReLU(), _randomized_group_norm(2, 8, affine=True)),
    )
    x = torch.randn(2, 3, 7)
    expected = model(x)

    decompose_group_norms(model)

    assert not any(isinstance(m, nn.GroupNorm) for m in model.modules())
    assert sum(isinstance(m, DecomposedGroupNorm) for m in model.modules()) == 2
    torch.testing.assert_close(model(x), expected, atol=1e-5, rtol=1e-5)


def test_decompose_group_norms_requires_a_group_norm() -> None:
    with pytest.raises(AssertionError, match="no instances of GroupNorm"):
        decompose_group_norms(nn.Sequential(nn.ReLU()))
