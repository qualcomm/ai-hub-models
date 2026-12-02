# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import math

import torch

from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.metrics import ACTION_CHUNK_RMSE, MetricMetadata


def squared_error(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float, int]:
    """Sum of squared error and element count of ``pred`` vs ``gt``, both ``[B, T, dof]``.

    Raises ``ValueError`` if the shapes differ, so a model with the wrong chunk length
    or dof cannot score on a cropped part.
    """
    if pred.shape != gt.shape:
        raise ValueError(
            f"Predicted chunk {tuple(pred.shape)} and ground truth {tuple(gt.shape)} differ."
        )
    err = pred.detach().float().cpu() - gt.detach().float().cpu()
    return float((err**2).sum()), err.numel()


class Pi05ActionChunkEvaluator(BaseEvaluator):
    """RMSE of predicted action chunks against ground-truth actions.

    The squared error is pooled over every element of every batch before the
    square root, so the score does not depend on how samples are batched.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._sum_sq = 0.0
        self._count = 0

    def add_batch(self, output: torch.Tensor, gt: torch.Tensor) -> None:
        if output.dim() != 3 or gt.dim() != 3:
            raise ValueError("output and gt must be [B, T, dof]")
        sum_sq, count = squared_error(output, gt)
        self._sum_sq += sum_sq
        self._count += count

    def get_accuracy_score(self) -> float:
        if self._count == 0:
            raise ValueError("No batches were added to the evaluator.")
        return math.sqrt(self._sum_sq / self._count)

    def formatted_accuracy(self) -> str:
        return f"{self.get_accuracy_score():.4f} RMSE"

    def get_metric_metadata(self) -> MetricMetadata:
        return ACTION_CHUNK_RMSE
