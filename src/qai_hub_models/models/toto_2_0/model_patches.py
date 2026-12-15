# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import types
from typing import Any

import torch
from torch import nn

from qai_hub_models.models.toto_2_0.external_repos.toto.toto2.toto2.model import (
    QueryKeyProjection,
    RotaryProjection,
    VariateTimeTransformerDecoder,
)

# -inf attention masks give QDQ an infinite range; -100 keeps masked scores out of softmax.
EXPORT_MASK_FILL = -100.0


class _Scale(nn.Module):
    def __init__(self, k: float) -> None:
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.k


def _scale_rows(lin: nn.Linear, rows: slice, s: float) -> None:
    lin.weight[rows].div_(s)
    if lin.bias is not None:
        lin.bias[rows].div_(s)


def rescale_residual_for_fp16(source: Any, s: float) -> None:
    # Pre-norm RMSNorm makes the residual stream scale-invariant, so a power-of-two
    # rescale is exact; it keeps HTP fp16 fc2 partial sums in range.
    source.patch_proj = nn.Sequential(source.patch_proj, _Scale(1.0 / s))
    residual_norms = [source.transformer.out_norm]
    with torch.no_grad():
        for layer in source.transformer.layers:
            hidden = layer.ffn.fc2.in_features
            _scale_rows(layer.attn.out_proj, slice(None), s)
            _scale_rows(layer.ffn.fc1, slice(None, hidden), s)
            if layer.ffn.fc2.bias is not None:
                layer.ffn.fc2.bias.div_(s)
            residual_norms += [layer.norm1, layer.norm2]
    # Norms reading the residual see inputs shrunk by s, so their eps shrinks by s^2.
    # QK norms act on unscaled projections and keep their eps.
    for norm in residual_norms:
        norm.eps = norm.eps / (s * s)


def asinh_decomposed(x: torch.Tensor) -> torch.Tensor:
    # torch.asinh has no ONNX symbolic at opset 19 with the TorchScript exporter.
    return torch.sign(x) * torch.log(x.abs() + torch.sqrt(x * x + 1.0))


def _repeat_patch_last(values: torch.Tensor, patch_size: int) -> torch.Tensor:
    patches = values.reshape(*values.shape[:-1], -1, patch_size)
    return patches[..., -1:].expand_as(patches).reshape(values.shape)


def causal_standardize(
    target: torch.Tensor, patch_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Float32 mirror of PatchedCausalStdScaler; the shift and power-of-two window factor keep fp16 in range.
    # No float64 and no zero-constant Concat, which decodes wrong on IQ-9075 HTP.
    origin = target[..., :1]
    shifted = target - origin
    exponent = torch.ceil(
        torch.log2(shifted.abs().amax(dim=-1, keepdim=True).clamp(min=2**-24))
    )
    factor = 2.0**exponent
    unit = shifted / factor
    count = torch.arange(1, unit.shape[-1] + 1, dtype=unit.dtype, device=unit.device)
    causal_loc = unit.cumsum(dim=-1) / count
    prev_loc = nn.functional.pad(causal_loc[..., :-1], (1, 0))
    m_2 = ((unit - prev_loc) * (unit - causal_loc)).cumsum(dim=-1)
    causal_scale = (m_2 / (count - 1).clamp(min=1)).sqrt().clamp(min=1e-6)
    unit_loc = _repeat_patch_last(causal_loc, patch_size)
    unit_scale = _repeat_patch_last(causal_scale, patch_size)
    standardized = (unit - unit_loc) / unit_scale
    loc = unit_loc * factor + origin
    scale = unit_scale * factor
    return standardized, loc, scale


def denormalize_last_patch(
    last_patch: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    # Last-patch quantiles ``(B, Q, 1, H)`` in asinh space to data space; sinh is written as
    # exp, matching asinh_decomposed.
    sinh = 0.5 * (torch.exp(last_patch) - torch.exp(-last_patch))
    return sinh * scale[..., -1:].unsqueeze(1) + loc[..., -1:].unsqueeze(1)


def clamp_mask_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.masked_fill(value == -torch.inf, EXPORT_MASK_FILL)
        for key, value in kwargs.items()
    }


def rotate_without_5d(x: torch.Tensor) -> torch.Tensor:
    # The upstream interleaved-pair rearrange exports 5D tensors, which fail HTP prepare
    # (q::linearclip) once quantized. A constant +-1 permutation matmul is exact and 4D.
    dim = x.shape[-1]
    even = torch.arange(0, dim, 2, device=x.device)
    rotation = torch.zeros(dim, dim, dtype=x.dtype, device=x.device)
    rotation[even + 1, even] = -1.0
    rotation[even, even + 1] = 1.0
    return x @ rotation


_UPSTREAM_QK_FORWARD = QueryKeyProjection.forward
_UPSTREAM_SDPA_KWARGS = VariateTimeTransformerDecoder._sdpa_kwargs
_UPSTREAM_DECODER_FORWARD = VariateTimeTransformerDecoder.forward
_UPSTREAM_ROTARY_FORWARD = RotaryProjection.forward


def _export_sdpa_kwargs(
    module: Any, *args: Any, **kwargs: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    time_kwargs, var_kwargs = _UPSTREAM_SDPA_KWARGS(module, *args, **kwargs)
    return clamp_mask_kwargs(time_kwargs), clamp_mask_kwargs(var_kwargs)


def _export_qk_forward(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    query_ids: torch.Tensor | None = None,
    kv_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if module.partial_factor is None:
        return _UPSTREAM_QK_FORWARD(
            module, query, key, query_ids=query_ids, kv_ids=kv_ids
        )
    leading, projected_width, trailing = module.split_sizes

    def project(
        value: torch.Tensor, projection: Any, ids: torch.Tensor | None
    ) -> torch.Tensor:
        parts = []
        if leading:
            parts.append(value[..., :leading])
        start = leading
        parts.append(
            projection(value[..., start : start + projected_width], seq_ids=ids)
        )
        if trailing:
            parts.append(value[..., start + projected_width :])
        return torch.cat(parts, dim=-1)

    return project(query, module.query_proj, query_ids), project(
        key, module.key_proj, kv_ids
    )


def _export_rotary_forward(
    module: Any, x: torch.Tensor, seq_ids: torch.Tensor | None = None
) -> torch.Tensor:
    # Upstream default arange is int32; ONNX GatherND rejects int32 indices.
    if seq_ids is None:
        seq_ids = torch.arange(x.shape[-2], device=x.device)
    return _UPSTREAM_ROTARY_FORWARD(module, x, seq_ids)


def _export_decoder_forward(
    module: Any,
    state: torch.Tensor,
    time_ids: torch.Tensor | None = None,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    if time_ids is None:
        time_ids = torch.arange(state.shape[-2], device=state.device)
    return _UPSTREAM_DECODER_FORWARD(module, state, time_ids, *args, **kwargs)


def apply_export_compat(source: nn.Module) -> None:
    """Rewrites export-only ops on these instances; upstream classes stay untouched."""
    for mod in source.modules():
        if isinstance(mod, QueryKeyProjection):
            mod.forward = types.MethodType(_export_qk_forward, mod)
        elif isinstance(mod, VariateTimeTransformerDecoder):
            mod._sdpa_kwargs = types.MethodType(_export_sdpa_kwargs, mod)
            mod.forward = types.MethodType(_export_decoder_forward, mod)
        elif isinstance(mod, RotaryProjection):
            mod._rotate = rotate_without_5d
            mod.forward = types.MethodType(_export_rotary_forward, mod)
