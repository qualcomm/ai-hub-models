# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""
Export-compatibility patches for the piper_train pip package.

piper_train.vits.transforms.rational_quadratic_spline asserts on a tensor
value, which torch.export cannot guard on. piper_train ships no state we can
override more narrowly, so the function below is a verbatim copy of upstream
with that single assert removed. Keep it in sync when the piper pin moves.

The copied function keeps upstream's unannotated signature so it stays a
diffable copy, hence the file-level annotation exemption.
"""

# ruff: noqa: ANN001

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from piper_train.vits import modules, transforms
from piper_train.vits.transforms import (
    DEFAULT_MIN_BIN_HEIGHT,
    DEFAULT_MIN_BIN_WIDTH,
    DEFAULT_MIN_DERIVATIVE,
    searchsorted,
)


def rational_quadratic_spline_no_assert(
    inputs,
    unnormalized_widths,
    unnormalized_heights,
    unnormalized_derivatives,
    inverse=False,
    left=0.0,
    right=1.0,
    bottom=0.0,
    top=1.0,
    min_bin_width=DEFAULT_MIN_BIN_WIDTH,
    min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
    min_derivative=DEFAULT_MIN_DERIVATIVE,
) -> tuple[torch.Tensor, torch.Tensor]:
    # if torch.min(inputs) < left or torch.max(inputs) > right:
    #     raise ValueError("Input to a transform is not within its domain")

    num_bins = unnormalized_widths.shape[-1]

    # if min_bin_width * num_bins > 1.0:
    #     raise ValueError("Minimal bin width too large for the number of bins")
    # if min_bin_height * num_bins > 1.0:
    #     raise ValueError("Minimal bin height too large for the number of bins")

    widths = F.softmax(unnormalized_widths, dim=-1)
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    cumwidths = torch.cumsum(widths, dim=-1)
    cumwidths = F.pad(cumwidths, pad=(1, 0), mode="constant", value=0.0)
    cumwidths = (right - left) * cumwidths + left
    cumwidths[..., 0] = left
    # cumwidths[..., -1] = right
    cumwidths[..., cumwidths.size(-1) - 1] = right
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    derivatives = min_derivative + F.softplus(unnormalized_derivatives)

    heights = F.softmax(unnormalized_heights, dim=-1)
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    cumheights = torch.cumsum(heights, dim=-1)
    cumheights = F.pad(cumheights, pad=(1, 0), mode="constant", value=0.0)
    cumheights = (top - bottom) * cumheights + bottom
    cumheights[..., 0] = bottom
    # cumheights[..., -1] = top
    cumheights[..., cumheights.size(-1) - 1] = top
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    if inverse:
        bin_idx = searchsorted(cumheights, inputs)[..., None]
    else:
        bin_idx = searchsorted(cumwidths, inputs)[..., None]

    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]

    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    delta = heights / widths
    input_delta = delta.gather(-1, bin_idx)[..., 0]

    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]

    input_heights = heights.gather(-1, bin_idx)[..., 0]

    if inverse:
        a = (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        ) + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        )
        c = -input_delta * (inputs - input_cumheights)

        discriminant = b.pow(2) - 4 * a * c
        # Upstream asserts (discriminant >= 0).all() here. Reducing a
        # traced tensor to a bool is a data-dependent guard that
        # torch.export cannot resolve, so the check is dropped.

        root = (2 * c) / (-b - torch.sqrt(discriminant))
        outputs = root * input_bin_widths + input_cumwidths

        theta_one_minus_theta = root * (1 - root)
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
            * theta_one_minus_theta
        )
        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * root.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - root).pow(2)
        )
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

        return outputs, -logabsdet

    theta = (inputs - input_cumwidths) / input_bin_widths
    theta_one_minus_theta = theta * (1 - theta)

    numerator = input_heights * (
        input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta
    )
    denominator = input_delta + (
        (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
        * theta_one_minus_theta
    )
    outputs = input_cumheights + numerator / denominator

    derivative_numerator = input_delta.pow(2) * (
        input_derivatives_plus_one * theta.pow(2)
        + 2 * input_delta * theta_one_minus_theta
        + input_derivatives * (1 - theta).pow(2)
    )
    logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

    return outputs, logabsdet


def patch_rational_quadratic_spline() -> None:
    """Route piper_train's spline through the assert-free copy above."""
    transforms.rational_quadratic_spline = rational_quadratic_spline_no_assert


def conv_flow_reverse(
    flow: modules.ConvFlow,
    x: torch.Tensor,
    x_mask: torch.Tensor,
    g: torch.Tensor,
) -> torch.Tensor:
    """Reverse spline on [-tail_bound, tail_bound], with identity linear tails."""
    # ConvFlow.forward in the installed Piper revision:
    # https://github.com/rhasspy/piper/blob/73c04d81d5590ecc46e522de3601ce7fb29fc2be/src/python/piper_train/vits/modules.py#L496-L527
    x0, x1 = torch.split(x, [flow.half_channels] * 2, dim=1)
    h = flow.pre(x0)
    h = flow.convs(h, x_mask, g=g)
    h = flow.proj(h) * x_mask

    batch_size, channels, sequence_length = x0.shape
    h = h.reshape(batch_size, channels, -1, sequence_length).permute(0, 1, 3, 2)
    unnormalized_widths = h[..., : flow.num_bins] / math.sqrt(flow.filter_channels)
    unnormalized_heights = h[..., flow.num_bins : 2 * flow.num_bins] / math.sqrt(
        flow.filter_channels
    )
    unnormalized_derivatives = h[..., 2 * flow.num_bins :]

    # Match upstream linear-tail padding. torch.cat avoids the in-place end
    # assignments that export as ScatterND.
    tail_derivative = math.log(math.exp(1 - DEFAULT_MIN_DERIVATIVE) - 1)
    edge = torch.full_like(unnormalized_derivatives[..., :1], tail_derivative)
    unnormalized_derivatives = torch.cat([edge, unnormalized_derivatives, edge], dim=-1)

    tail_bound = flow.tail_bound
    # Both branches of torch.where are evaluated; keep the spline gather in bounds.
    spline_x1, _ = rational_quadratic_spline_no_assert(
        x1.clamp(min=-tail_bound, max=tail_bound),
        unnormalized_widths,
        unnormalized_heights,
        unnormalized_derivatives,
        inverse=True,
        left=-tail_bound,
        right=tail_bound,
        bottom=-tail_bound,
        top=tail_bound,
    )
    x1 = torch.where((x1 >= -tail_bound) & (x1 <= tail_bound), spline_x1, x1)
    return torch.cat([x0, x1], dim=1) * x_mask
