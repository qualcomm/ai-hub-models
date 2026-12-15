# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from collections.abc import Sequence

import torch

from qai_hub_models.models.toto_2_0.app import finalize_quantiles
from qai_hub_models.models.toto_2_0.model_patches import denormalize_last_patch
from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.metrics import (
    CONTINUOUS_RANKED_PROBABILITY_SCORE,
    MetricMetadata,
)


class BoomForecastEvaluator(BaseEvaluator[torch.Tensor, tuple[torch.Tensor, ...]]):
    """CRPS and MASE[0.5] on the 32-step BOOM horizon.

    Output is the batch-first asinh-space last-patch quantile tensor ``(B, Q, 1, H)``.
    Ground truth is ``(future, mase_scale, loc, scale)``.
    """

    def __init__(self, quantile_levels: Sequence[float]) -> None:
        self.quantile_levels = tuple(quantile_levels)
        self.median_index = self.quantile_levels.index(0.5)
        self.reset()

    def reset(self) -> None:
        self._pinball_sum = torch.zeros(len(self.quantile_levels), dtype=torch.float64)
        self._abs_target_sum = 0.0
        self._mase_values: list[float] = []

    def add_batch(
        self,
        output: torch.Tensor,
        gt: tuple[torch.Tensor, ...],
    ) -> None:
        """
        Accumulate pinball loss and MASE for a batch.

        Parameters
        ----------
        output
            Asinh-space quantiles, shape (B, Q, 1, H), float32.
        gt
            ``(future, mase_scale, loc, scale)`` in the order ``BoomDataset.__getitem__`` returns them.
        """
        future, mase_scale, loc, scale = gt
        if output.shape[1] != len(self.quantile_levels):
            raise ValueError(
                f"Expected {len(self.quantile_levels)} quantile levels, got {output.shape[1]}"
            )
        data_space = denormalize_last_patch(output, loc, scale)
        forecast = finalize_quantiles(data_space).transpose(0, 1).double()
        future = future.double()
        levels = torch.tensor(self.quantile_levels, dtype=torch.float64).view(
            -1, 1, 1, 1
        )
        error = future - forecast
        pinball = torch.maximum(levels * error, (levels - 1) * error)
        self._pinball_sum += pinball.sum(dim=(1, 2, 3))
        self._abs_target_sum += future.abs().sum().item()
        median_error = (forecast[self.median_index] - future).abs().mean(dim=-1)
        self._mase_values.extend(
            (median_error / mase_scale.double()).flatten().tolist()
        )

    def get_mase(self) -> float:
        if not self._mase_values:
            raise RuntimeError("No BOOM batches have been added")
        return sum(self._mase_values) / len(self._mase_values)

    def get_accuracy_score(self) -> float:
        """Weighted quantile loss (CRPS). Lower is better."""
        if not self._mase_values:
            raise RuntimeError("No BOOM batches have been added")
        if self._abs_target_sum == 0:
            raise ValueError(
                "BOOM futures sum to zero; weighted quantile loss undefined"
            )
        weighted_quantile_loss = 2 * self._pinball_sum / self._abs_target_sum
        return float(weighted_quantile_loss.mean())

    def formatted_accuracy(self) -> str:
        return f"CRPS {self.get_accuracy_score():.6f}, MASE {self.get_mase():.6f}"

    def get_metric_metadata(self) -> MetricMetadata:
        return CONTINUOUS_RANKED_PROBABILITY_SCORE
