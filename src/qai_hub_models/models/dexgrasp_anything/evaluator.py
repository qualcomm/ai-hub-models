# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

import torch

from qai_hub_models.models.dexgrasp_anything.constants import NUM_TRANSLATION_DIMS
from qai_hub_models.models.dexgrasp_anything.dataset import (
    canonicalize_translation,
    denormalize_qpos,
    load_qpos_catalog_and_names,
)
from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.metrics import MEAN_ABSOLUTE_ERROR, MetricMetadata

_GRASP_QPOS_MAE = MEAN_ABSOLUTE_ERROR.with_description(
    "Proxy metric, NOT upstream DexGrasp-Anything's own evaluation (simulator "
    "grasp success rate, diversity, and penetration depth from "
    "scripts/grasp_gen_ur/test.py in the original repo) -- not comparable to "
    "the paper's. Mean absolute error over qpos (3 translation + 24 "
    "ShadowHand joint angles): joint angles normalized to [-1, 1]; "
    "translation scaled by RealDex's global translation range, not bounded "
    "to [-1, 1] once canonicalized into the object's own frame. Measured "
    "against the nearest recorded RealDex grasp; see "
    "GraspPoseMeanAbsoluteErrorEvaluator for why. Also diverges from "
    "upstream's eval by sampling each object's point cloud with a "
    "per-object seed rather than upstream's fixed seed-0-per-item, so eval "
    "inputs aren't the exact ones upstream's test split produces -- see "
    "RealDexDataset.__getitem__."
)


class GraspPoseMeanAbsoluteErrorEvaluator(BaseEvaluator):
    """
    MAE evaluator for generated grasp pose parameters. This is a proxy
    metric for this repo's own quantization/accuracy comparisons -- it is
    NOT upstream DexGrasp-Anything's evaluation (simulator grasp success
    rate, diversity, penetration depth), so scores here are not comparable
    to the paper's.

    DexGrasp-Anything's sampler is stochastic (it draws a different grasp
    every call) and RealDex records many grasps per object, so this
    evaluator scores a generated sample against the nearest of all recorded
    grasps for that object (`RealDexDataset.object_qpos_catalog`), not just
    whichever one happens to be paired with a given dataset index. Each
    recorded grasp's translation is canonicalized into the object's own
    frame (undoing that trial's own rotation/scale), so a generated
    translation is canonicalized the same way before comparison -- otherwise
    a grasp only valid for some other placement of the object could look
    like the nearest match.

    Hand/wrist orientation is not part of this comparison: qpos is only
    translation + ShadowHand joint angles (DexGrasp-Anything's own output
    space -- see `D_X` in `constants.py`), so a generated sample has no rotation
    to filter catalog candidates by or to add into the distance. Each
    trial's placement rotation is effectively random, so restricting
    candidates to trials with a similar rotation would collapse the catalog
    back down to ~1 recording per sample -- reintroducing the
    single-recording sampling-noise problem the multi-candidate match above
    is meant to avoid. A catalog grasp approaching from a different
    direction can therefore still be the nearest match; this is a known
    limitation of the proxy metric, not an oversight.
    """

    def __init__(self) -> None:
        # Eval always runs on RealDexDataset's default VAL split (see
        # utils/evaluate/helpers.py), so every object_id this evaluator sees
        # is guaranteed to be in this catalog. object_names is built from the
        # train+test union (see RealDexDataset._load_frames), so it's safe to
        # index with ids produced by a RealDexDataset of any split. Loaded
        # via the cached catalog-only path -- get_evaluator() is called once
        # per model variant being compared, and a full RealDexDataset()
        # would load every point cloud each time just to read this catalog.
        self.object_qpos_catalog, self.object_names = load_qpos_catalog_and_names()
        self.reset()

    def add_batch(
        self,
        output: tuple[torch.Tensor],
        gt: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """
        Parameters
        ----------
        output
            Single-element tuple containing the generated grasp pose qpos,
            shape (B, 27), float32, normalized to [-1, 1].
        gt
            Batched version of `RealDexDataset.__getitem__`'s label; see the
            class docstring above for how these fields are used.
            qpos
                Unused -- matched against `object_qpos_catalog` instead.
            object_id
                Index into `object_names`, shape (B,).
            object_rot_mat
                Placement rotation for canonicalization, shape (B, 3, 3), float32.
            scale
                Placement scale for canonicalization, shape (B,).
        """
        pred = output[0].detach().cpu().float()
        _, object_ids, rot_mats, scales = gt
        pred_trans_raw = denormalize_qpos(pred)[:, :NUM_TRANSLATION_DIMS]
        for i, object_id in enumerate(object_ids):
            canonical_trans = canonicalize_translation(
                pred_trans_raw[i], rot_mats[i].float(), float(scales[i])
            )
            pred_canonical = torch.cat(
                [canonical_trans, pred[i, NUM_TRANSLATION_DIMS:]]
            )
            object_name = self.object_names[int(object_id)]
            if object_name not in self.object_qpos_catalog:
                raise ValueError(
                    f"{object_name!r} not in this evaluator's catalog (VAL split only)."
                )
            candidates = self.object_qpos_catalog[object_name]
            dists = torch.mean(torch.abs(pred_canonical - candidates), dim=-1)
            self.mae_sum += dists.min().item()
            self.count += 1

    def reset(self) -> None:
        self.mae_sum: float = 0.0
        self.count: int = 0

    def formatted_accuracy(self) -> str:
        return f"MAE: {self.get_accuracy_score():.4f}"

    def get_accuracy_score(self) -> float:
        return self.mae_sum / max(self.count, 1)

    def get_metric_metadata(self) -> MetricMetadata:
        return _GRASP_QPOS_MAE
