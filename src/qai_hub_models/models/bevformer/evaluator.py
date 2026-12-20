# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""nuScenes mAP/NDS evaluator for BEVFormer-tiny with temporal prev_bev feedback."""

from __future__ import annotations

import math
from typing import Any

import pyquaternion
import torch
from nuscenes.utils.data_classes import Box as NuScenesBox

from qai_hub_models.datasets.nuscenes.detection_scoring import (
    score_nuscenes_detection,
)
from qai_hub_models.extern.mmcv import patch_mmcv_no_extensions
from qai_hub_models.models.bevformer.constants import (
    CLASS_NAMES,
    DEFAULT_ATTRIBUTE,
    MAX_DETECTIONS_PER_FRAME,
    MOVING_THRESHOLD,
    PC_RANGE,
    POST_CENTER_RANGE,
)
from qai_hub_models.models.bevformer.dataset import NuscenesBEVFormerDataset
from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.metrics import MEAN_AVERAGE_PRECISION, MetricMetadata


def _decode_single(
    cls_scores: torch.Tensor,
    bbox_preds: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Decode raw model outputs using NMSFreeCoder from the BEVFormer clone.

    Delegates directly to
    ``NMSFreeCoder(pc_range=PC_RANGE, post_center_range=POST_CENTER_RANGE,
    max_num=300, score_threshold=None).decode_single(cls_scores, bbox_preds)``
    from ``projects/mmdet3d_plugin/core/bbox/coders/nms_free_coder.py``.
    The coder is imported lazily under ``patch_mmcv_no_extensions`` because
    the clone module triggers mmcv extension loading at import time.

    Parameters
    ----------
    cls_scores
        (900, 10) raw class logits (sigmoid applied internally by the coder).
    bbox_preds
        (900, 10) normalised box parameters
        [cx, cy, log_w, log_l, cz, log_h, sin, cos, vx, vy].

    Returns
    -------
    dict[str, torch.Tensor]
        Keys ``bboxes`` (N,9), ``scores`` (N,), ``labels`` (N,).
        N ≤ 300 after top-k + post-centre filtering.
    """
    # patch_mmcv_no_extensions is imported at module top; the clone coder import
    # stays inside the function because importing it triggers the vendored clone.
    with patch_mmcv_no_extensions():
        from qai_hub_models.models.bevformer.external_repos.bevformer.projects.mmdet3d_plugin.core.bbox.coders.nms_free_coder import (
            NMSFreeCoder,
        )

    return NMSFreeCoder(
        pc_range=PC_RANGE,
        post_center_range=POST_CENTER_RANGE,
        max_num=MAX_DETECTIONS_PER_FRAME,
        score_threshold=None,
    ).decode_single(cls_scores, bbox_preds)


def _infer_attribute(name: str, velocity: torch.Tensor) -> str:
    """Determine the nuScenes attribute for a detection.

    Mirrors ``mmdet3d NuScenesDataset._format_bbox`` attribute logic
    (the same code used in the reference ``nuscenes_dataset.py``).

    Parameters
    ----------
    name
        nuScenes class name string.
    velocity
        (2,) tensor [vx, vy] in m/s.

    Returns
    -------
    str
        nuScenes attribute string (empty string for cones and barriers).
    """
    speed = math.sqrt(float(velocity[0]) ** 2 + float(velocity[1]) ** 2)
    if speed > MOVING_THRESHOLD:
        if name in ("car", "construction_vehicle", "bus", "truck", "trailer"):
            return "vehicle.moving"
        if name in ("bicycle", "motorcycle"):
            return "cycle.with_rider"
        return DEFAULT_ATTRIBUTE[name]
    if name == "pedestrian":
        return "pedestrian.standing"
    if name == "bus":
        return "vehicle.stopped"
    return DEFAULT_ATTRIBUTE[name]


class NuScenesBEVFormerEvaluator(BaseEvaluator):
    """nuScenes 3D detection evaluator for BEVFormer-tiny.

    Accumulates per-frame predictions via ``add_batch()`` then computes NDS
    and mAP via the official nuScenes devkit
    ``config_factory("detection_cvpr_2019")``.

    The generic collection eval pipeline drives it: ``add_batch()`` is called
    per frame as the app's ``run_model_for_eval`` rolls out the scene-ordered
    temporal feedback, then ``evaluate()`` scores the accumulation.

    Parameters
    ----------
    nusc
        NuScenes devkit object. If unset when ``evaluate()`` is called it is
        lazily loaded from the dataset; ``set_nusc`` can inject it up front.
    eval_split
        The nuScenes split string to load ground truth from.
        Matches the dataset split used during inference.
        ``"mini_val"`` for the default mini dataset; ``"val"`` for full val.
    verbose
        When ``True``, ``evaluate()`` also prints the per-class AP and TP-error
        diagnostic tables. Off by default so the scorecard log stays quiet.
    """

    def __init__(
        self,
        nusc: Any = None,
        eval_split: str = "mini_val",
        verbose: bool = False,
    ) -> None:
        self.nusc = nusc
        self.eval_split = eval_split
        self.nusc_annos: dict[str, list[dict]] = {}
        self.verbose = verbose
        # Cache of the last evaluate() result so get_accuracy_score() and
        # formatted_accuracy() -- both called by the generic accuracy pipeline --
        # don't each re-run the full (expensive) devkit evaluation. Invalidated
        # by reset() and add_batch() (any new prediction changes the score).
        self._result_cache: tuple[float, float] | None = None

    def set_nusc(self, nusc: Any) -> None:
        """Inject the NuScenes devkit object (needed before evaluate())."""
        self.nusc = nusc

    def reset(self) -> None:
        """Clear accumulated predictions."""
        self.nusc_annos = {}
        self._result_cache = None

    def add_batch(
        self,
        output: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        gt: tuple,
    ) -> None:
        """Decode one frame's model output and store in nusc_annos.

        Parameters
        ----------
        output
            ``(bev_embed, output_classes, output_coords)`` as returned by the
            AIMET sim or BEVFormerQuantizable (all float32 tensors):
              * bev_embed: (2500, 1, 256) -- accepted but NOT used here (the BEV
                latent is fed back as prev_bev by the inference loop).
              * output_classes: (1, 1, 900, 10) or (900, 10) -- raw per-query
                class logits (sigmoid applied in _decode_single).
              * output_coords: (1, 1, 900, 10) or (900, 10) -- box params
                [cx, cy, log_w, log_l, cz, log_h, sin, cos, vx, vy]: cx/cy/cz are
                already in metres, w/l/h are log-encoded sizes, rotation is sin/cos.
        gt
            The 7-element meta returned by ``NuscenesBEVFormerDataset.__getitem__``:
            ``(token, scene_token, frame_idx, lidar2ego_translation,
            lidar2ego_rotation, ego2global_translation, ego2global_rotation)``.
            token/scene_token are ``str``; frame_idx ``int``; the translations
            are (3,) tensors in metres and the rotations are (4,) ``(w, x, y, z)``
            quaternions (lidar->ego then ego->global).
        """
        _bev_embed, cls_scores_raw, bbox_preds_raw = output
        (
            token,
            _scene_token,
            _frame_idx,
            l2e_translation,
            l2e_rotation,
            e2g_translation,
            e2g_rotation,
        ) = gt

        # The generic eval pipeline passes batch-1 collated gt (str -> [str],
        # (k,) -> (1, k)); normalize to the single-frame element so the
        # transforms/token work whether or not the gt arrived batched.
        def _unwrap(v: Any) -> Any:
            if isinstance(v, (list, tuple)):
                return v[0]
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == 1:
                return v[0]
            return v

        token = _unwrap(token)
        l2e_translation = _unwrap(l2e_translation)
        l2e_rotation = _unwrap(l2e_rotation)
        e2g_translation = _unwrap(e2g_translation)
        e2g_rotation = _unwrap(e2g_rotation)

        # Collapse any leading batch dims to (num_queries, num_params) while
        # preserving the trailing axis. A bare .squeeze() would also eat a
        # size-1 query/class dim; .squeeze(0) alone leaves the on-device path's
        # (1, 1, 900, 10) at 3-D. Flattening everything but the last axis maps
        # (1, 1, 900, 10), (1, 900, 10) and (900, 10) to (900, 10) identically.
        cls_scores = torch.as_tensor(cls_scores_raw)
        cls_scores = cls_scores.reshape(-1, cls_scores.shape[-1])
        bbox_preds = torch.as_tensor(bbox_preds_raw)
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.shape[-1])

        preds = _decode_single(cls_scores, bbox_preds)
        bboxes = preds["bboxes"]  # (N, 9): cx,cy,cz,w,l,h,yaw,vx,vy
        scores = preds["scores"]  # (N,)
        labels = preds["labels"]  # (N,)

        # Two transform stages (lidar -> ego -> global), matching the reference
        # lidar_nusc_box_to_global().
        l2e_t = l2e_translation.numpy()
        l2e_q = pyquaternion.Quaternion(*l2e_rotation.numpy().tolist())
        e2g_t = e2g_translation.numpy()
        e2g_q = pyquaternion.Quaternion(*e2g_rotation.numpy().tolist())

        # Convert the whole batch to Python lists once, rather than calling
        # .item() per field per box inside the loop.
        boxes_l = bboxes.tolist()
        labels_l = labels.tolist()
        scores_l = scores.tolist()

        annos = []
        for box, label_i, score_i in zip(boxes_l, labels_l, scores_l, strict=True):
            cx, cy, cz = box[0], box[1], box[2]
            h = box[5]
            # The reference applies cz -= h/2, then wraps the box with a bottom-centre
            # origin (LiDARInstance3DBoxes origin=(0.5,0.5,0)); output_to_nusc_box
            # then reads box.gravity_center which adds h/2 back. The two cancel,
            # so the NuScenesBox centre is the original decoded cz. (Keeping the
            # round-trip out avoids a spurious z-shift that hurt matching.)
            w, l = box[3], box[4]
            yaw = box[6]
            vx, vy = box[7], box[8]

            # LiDAR yaw -> nuScenes box yaw convention (output_to_nusc_box).
            nus_yaw = -yaw - math.pi / 2
            quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=nus_yaw)

            nus_box = NuScenesBox(
                center=[cx, cy, cz],
                size=[w, l, h],  # wlh
                orientation=quat,
                label=int(label_i),
                score=score_i,
                velocity=(vx, vy, 0.0),
            )

            # LiDAR frame -> ego frame.
            nus_box.rotate(l2e_q)
            nus_box.translate(l2e_t)
            # ego frame -> global frame.
            nus_box.rotate(e2g_q)
            nus_box.translate(e2g_t)

            name = CLASS_NAMES[int(label_i)]
            attr = _infer_attribute(name, box[7:9])

            annos.append(
                {
                    "sample_token": token,
                    "translation": nus_box.center.tolist(),
                    "size": nus_box.wlh.tolist(),
                    "rotation": nus_box.orientation.elements.tolist(),
                    "velocity": nus_box.velocity[:2].tolist(),
                    "detection_name": name,
                    "detection_score": score_i,
                    "attribute_name": attr,
                }
            )

        self.nusc_annos[token] = annos
        self._result_cache = None

    def evaluate(self) -> tuple[float, float]:
        """Score accumulated predictions via the shared nuScenes devkit scorer.

        Delegates the devkit scoring to
        ``datasets.nuscenes.detection_scoring.score_nuscenes_detection`` (shared
        with the BEVDet evaluator); this method only adds the result cache and
        passes through ``self.eval_split`` / ``self.verbose``.

        Returns
        -------
        tuple[float, float]
            ``(mAP * 100, NDS * 100)`` — percentages, matching the nuScenes
            leaderboard convention.
        """
        if self.nusc is None:
            # The generic eval pipeline builds the evaluator via get_evaluator()
            # with no devkit; load it from the dataset here (as the BEVDet
            # evaluator does). set_nusc() can inject it up front instead.
            self.nusc = NuscenesBEVFormerDataset().nusc
        if self._result_cache is not None:
            return self._result_cache

        self._result_cache = score_nuscenes_detection(
            self.nusc_annos, self.nusc, self.eval_split, verbose=self.verbose
        )
        return self._result_cache

    def get_accuracy_score(self) -> float:
        """Return mAP as a percentage in [0, 100] (higher is better).

        mAP is the primary metric for leaderboard sorting. NDS is also
        available via ``evaluate()`` / ``formatted_accuracy()``.
        """
        mAP, _NDS = self.evaluate()
        return mAP

    def formatted_accuracy(self) -> str:
        """Human-readable accuracy string, e.g. ``"31.46 NDS, 26.26 mAP"``.

        Both values are percentages in [0, 100], higher is better. Leads with
        NDS (matching the BEVDet evaluator convention), whereas
        ``get_accuracy_score`` returns the mAP figure.
        """
        mAP, NDS = self.evaluate()
        return f"{NDS:.4f} NDS, {mAP:.4f} mAP"

    def get_metric_metadata(self) -> MetricMetadata:
        """Return the primary accuracy metric descriptor."""
        return MEAN_AVERAGE_PRECISION.with_description(
            "Mean Average Precision across detected object classes."
        )
