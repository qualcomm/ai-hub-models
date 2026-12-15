# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from typing_extensions import Self

from qai_hub_models import Precision, SampleInputsType
from qai_hub_models.models.toto_2_0.dataset import (
    CONTEXT_LENGTH,
    PATCH_SIZE,
    BoomDataset,
)
from qai_hub_models.models.toto_2_0.evaluator import BoomForecastEvaluator
from qai_hub_models.models.toto_2_0.external_repos.toto.toto2.toto2.model import (
    Toto2Model,
)
from qai_hub_models.models.toto_2_0.model_patches import (
    apply_export_compat,
    asinh_decomposed,
    causal_standardize,
    rescale_residual_for_fp16,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset
from qai_hub_models.utils.base_dataset import BaseDataset
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.input_spec import InputSpec, OutputSpec, TensorSpec

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1
SAMPLE_INPUT_COUNT = 4
SAMPLE_INPUTS_FILENAME = "toto2_sample_inputs.npz"

MODEL_IDS = {
    "22m": "Datadog/Toto-2.0-22m",
}
MODEL_REVISIONS = {
    "22m": "685e4ae3e2be8d8998025e53dd98e7fdcb296a89",
}

# Device A/B on IQ-9075 HTP: rescale on jp1k0kvlg, jgzq9xokg; off jg97v7xv5, j5w0vd36p.
FP16_RESIDUAL_SCALE = 4096.0


class Toto2(BaseModel):
    """Toto 2.0 time-series foundation model wrapper."""

    def __init__(self, model: nn.Module, variant: str) -> None:
        if variant not in MODEL_IDS:
            raise ValueError(f"Unsupported Toto 2.0 variant: {variant}")
        super().__init__(model=model)
        self.variant = variant
        apply_export_compat(model)

    @classmethod
    def from_pretrained(
        cls, variant: str = "22m", precision: Precision = Precision.float
    ) -> Self:
        if variant not in MODEL_IDS:
            raise ValueError(f"Unsupported Toto 2.0 variant: {variant}")
        model = Toto2Model.from_pretrained(
            MODEL_IDS[variant], revision=MODEL_REVISIONS[variant], map_location="cpu"
        )
        if precision == Precision.float:
            rescale_residual_for_fp16(model, FP16_RESIDUAL_SCALE)
        return cls(model, variant)

    @property
    def context_graph_name(self) -> str:
        return f"toto2_{self.variant}"

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        source: Any = self.model
        return tuple(source.output_head.knots)

    def forward(self, target: torch.Tensor) -> torch.Tensor:
        """
        Predict asinh-space quantiles for the last patch of each context.

        Parameters
        ----------
        target
            Causally standardized contexts, shape (B, 1, 512), float32, all finite.

        Returns
        -------
        quantiles : torch.Tensor
            Quantiles at levels 0.1 to 0.9 for the next 32 steps, shape (B, 9, 1, 32), float32, asinh space.
        """
        # No mask input, so the graph assumes fully observed contexts.
        quantiles = prescaled_quantiles(self.model, asinh_decomposed(target))
        return quantiles[..., -1, :]

    def get_input_spec(self, batch_size: int = 1) -> InputSpec:
        return {
            "target": TensorSpec(
                shape=(batch_size, 1, CONTEXT_LENGTH), dtype="float32"
            ),
        }

    def _sample_inputs_impl(
        self, input_spec: InputSpec | None = None, *args: Any, **kwargs: Any
    ) -> SampleInputsType:
        del args, kwargs
        batch_size = input_spec["target"].shape[0] if input_spec else 1
        asset = CachedWebModelAsset.from_asset_store(
            MODEL_ID, MODEL_ASSET_VERSION, SAMPLE_INPUTS_FILENAME
        )
        asset.fetch()
        with np.load(asset.path) as sample:
            raw = torch.from_numpy(
                sample["target"][:SAMPLE_INPUT_COUNT].astype(np.float32)
            )
        standardized = causal_standardize(raw, PATCH_SIZE)[0].numpy()
        return {
            "target": [
                standardized[index : index + batch_size]
                for index in range(0, len(standardized) - batch_size + 1, batch_size)
            ]
        }

    def get_output_spec(self) -> OutputSpec:
        return {"quantiles": TensorSpec()}

    @classmethod
    def get_eval_dataset_classes(cls) -> list[type[BaseDataset]]:
        return [BoomDataset]

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        return BoomDataset

    def get_evaluator(self) -> BoomForecastEvaluator:
        return BoomForecastEvaluator(self.quantile_levels)


def prescaled_quantiles(source: Any, scaled_target: torch.Tensor) -> torch.Tensor:
    """Maps asinh-scaled contexts ``(B, 1, 512)`` to quantile patches ``(B, 9, 1, 16, 32)``."""
    patch = source.config.patch_size
    scaled_patches = scaled_target.reshape(*scaled_target.shape[:-1], -1, patch)
    # Pad, not cat with zeros: a zero-constant Concat decodes wrong on IQ-9075 HTP.
    embeddings = source.patch_proj(nn.functional.pad(scaled_patches, (0, patch)))
    series_ids = torch.zeros(
        scaled_target.shape[:2], dtype=torch.int64, device=scaled_target.device
    )
    group_ids = (
        series_ids.unsqueeze(-1).expand(*series_ids.shape, embeddings.shape[-2]).clone()
    )
    hidden = source.transformer(embeddings, group_ids=group_ids)
    # Batch-first so device outputs concatenate per sample, not per quantile.
    return source.output_head(hidden, q=None).transpose(0, 1)
