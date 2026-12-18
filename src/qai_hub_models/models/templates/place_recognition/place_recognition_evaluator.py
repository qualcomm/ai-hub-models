# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.metrics import RECALL_AT_1, MetricMetadata

# GPS distance (metres) below which a retrieved image counts as correct.
POSITIVE_DIST_THRESHOLD_METERS = 25.0
DEFAULT_RECALL_VALUES = (1, 5, 10, 20)


class PlaceRecognitionEvaluator(BaseEvaluator):
    """
    Recall@K evaluator for GPS-supervised visual place recognition.

    Accumulates descriptors with their UTM coordinates and is_query flags.
    For each query, database images are ranked by descriptor distance, and
    the query counts as recalled if any of the top-K database images is
    within `pos_dist_thr_m` metres of the query's true location.
    """

    def __init__(
        self,
        pos_dist_thr_m: float = POSITIVE_DIST_THRESHOLD_METERS,
        recall_values: Sequence[int] = DEFAULT_RECALL_VALUES,
    ) -> None:
        if 1 not in recall_values:
            raise ValueError("recall_values must include 1 (the headline metric).")
        self.pos_dist_thr_m = pos_dist_thr_m
        self.recall_values = tuple(sorted(set(recall_values)))
        self._descriptors: list[torch.Tensor] = []
        self._utms: list[torch.Tensor] = []
        self._query_mask: list[torch.Tensor] = []
        self._recalls: dict[int, float] | None = None

    def add_batch(
        self,
        output: torch.Tensor | np.ndarray,
        gt: tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray | bool]
        | list[torch.Tensor | np.ndarray | bool],
    ) -> None:
        """
        Accumulate a batch of descriptors and ground-truth labels.

        Parameters
        ----------
        output
            Model descriptors of shape [N, descriptor_dim] (or [descriptor_dim]
            for a single sample).
        gt
            Tuple of (utm_coords, is_query): utm_coords has shape [N, 2]
            (easting, northing) and is_query has shape [N]. Single-sample
            shapes [2] and a scalar bool are also accepted.
        """
        utm_coords, is_query = gt[0], gt[1]
        descriptors = torch.as_tensor(output).detach().cpu()
        descriptors = descriptors.reshape(-1, descriptors.shape[-1])
        # float64 keeps UTM coordinates (~1e5-1e6 m) exact for distances.
        utms = torch.as_tensor(utm_coords).reshape(-1, 2).double().cpu()
        query_mask = torch.as_tensor(is_query).reshape(-1).bool().cpu()
        if not (descriptors.shape[0] == utms.shape[0] == query_mask.shape[0]):
            raise ValueError(
                "Descriptor, UTM and is_query counts differ: "
                f"{descriptors.shape[0]}, {utms.shape[0]}, {query_mask.shape[0]}."
            )
        self._descriptors.append(descriptors)
        self._utms.append(utms)
        self._query_mask.append(query_mask)
        self._recalls = None

    def reset(self) -> None:
        self._descriptors = []
        self._utms = []
        self._query_mask = []
        self._recalls = None

    def _compute_recalls(self) -> dict[int, float]:
        if self._recalls is not None:
            return self._recalls
        if not self._descriptors:
            raise ValueError("No descriptors were added to the evaluator.")

        descriptors = torch.cat(self._descriptors, dim=0)
        utms = torch.cat(self._utms, dim=0)
        query_mask = torch.cat(self._query_mask, dim=0)
        database_mask = ~query_mask
        if not query_mask.any() or not database_mask.any():
            raise ValueError(
                "Recall@K needs both query and database images; got "
                f"{int(query_mask.sum())} queries and {int(database_mask.sum())} "
                "database images."
            )

        query_desc, database_desc = descriptors[query_mask], descriptors[database_mask]
        query_utms, database_utms = utms[query_mask], utms[database_mask]

        max_k = min(max(self.recall_values), database_desc.shape[0])
        _, order = torch.topk(
            torch.cdist(query_desc, database_desc), k=max_k, dim=1, largest=False
        )
        geo_distance = torch.cdist(
            query_utms, database_utms, compute_mode="donot_use_mm_for_euclid_dist"
        )

        hits = torch.zeros(query_desc.shape[0], dtype=torch.bool)
        recalls: dict[int, float] = {}
        for k in self.recall_values:
            top_k = order[:, : min(k, max_k)]
            hits = hits | (geo_distance.gather(1, top_k) <= self.pos_dist_thr_m).any(
                dim=1
            )
            recalls[k] = 100.0 * hits.float().mean().item()

        self._recalls = recalls
        return recalls

    def get_accuracy_score(self) -> float:
        return self._compute_recalls()[1]

    def formatted_accuracy(self) -> str:
        recalls = self._compute_recalls()
        return ", ".join(f"R@{k}: {v:.1f}%" for k, v in recalls.items())

    def get_metric_metadata(self) -> MetricMetadata:
        return RECALL_AT_1.with_description(
            "Fraction of queries whose top-1 retrieved database image is within "
            f"{self.pos_dist_thr_m} m GPS distance."
        )
