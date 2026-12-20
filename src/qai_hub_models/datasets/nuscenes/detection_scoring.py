# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Shared official nuScenes 3D-detection scoring (mAP / NDS).

The ``detection_cvpr_2019`` devkit scoring is identical for every nuScenes 3D
detector -- it operates on decoded boxes in the global frame, independent of the
model. This module holds the single copy used by both the BEVFormer and BEVDet
evaluators; each evaluator keeps only its own model-specific box decoding
(``add_batch``) and calls ``score_nuscenes_detection`` for the metric.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes, load_gt
from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp
from nuscenes.eval.detection.constants import TP_METRICS
from nuscenes.eval.detection.data_classes import (
    DetectionBox,
    DetectionMetricDataList,
    DetectionMetrics,
)


def score_nuscenes_detection(
    nusc_annos: dict[Any, list[dict[str, Any]]],
    nusc: Any,
    eval_split: str,
    verbose: bool = False,
) -> tuple[float, float]:
    """Run the official nuScenes detection evaluation on decoded predictions.

    Uses the standard devkit sequence (nuscenes-devkit 1.2.0):
    ``config_factory`` -> ``EvalBoxes.deserialize`` -> ``load_gt`` ->
    ``add_center_dist`` -> ``filter_eval_boxes`` -> ``accumulate`` ->
    ``DetectionMetrics``.

    Parameters
    ----------
    nusc_annos
        Per-sample predictions keyed by sample token (the nuScenes submission
        format each evaluator builds in ``add_batch``).
    nusc
        NuScenes devkit object providing the ground truth.
    eval_split
        nuScenes split string to load ground truth from (e.g. ``"mini_val"``).
        Must match the split the predictions were produced on.
    verbose
        When ``True``, also print the per-class AP and TP-error diagnostic
        tables (used by manual eval runs; off for the quiet scorecard path).

    Returns
    -------
    tuple[float, float]
        ``(mAP * 100, NDS * 100)`` -- percentages, matching the nuScenes
        leaderboard convention.
    """
    cfg = config_factory("detection_cvpr_2019")
    max_boxes_per_sample = cfg.max_boxes_per_sample

    # Deserialize accumulated predictions.
    pred_boxes = EvalBoxes.deserialize(nusc_annos, DetectionBox)
    for sample_token in pred_boxes.sample_tokens:
        assert len(pred_boxes.boxes[sample_token]) <= max_boxes_per_sample, (
            f"Error: Only {max_boxes_per_sample} boxes per sample allowed!"
        )

    # Load GT and keep only the samples we predicted on (supports
    # partial-dataset / num_samples runs).
    all_gt_boxes = load_gt(nusc, eval_split, DetectionBox, verbose=False)
    gt_boxes = EvalBoxes()
    for sample_token in pred_boxes.sample_tokens:
        gt_boxes.add_boxes(sample_token, all_gt_boxes[sample_token].copy())

    assert set(pred_boxes.sample_tokens) == set(gt_boxes.sample_tokens), (
        "Samples in split doesn't match samples in predictions."
    )

    # Centre-distance + class-range filtering.
    pred_boxes = add_center_dist(nusc, pred_boxes)
    gt_boxes = add_center_dist(nusc, gt_boxes)
    pred_boxes = filter_eval_boxes(nusc, pred_boxes, cfg.class_range, verbose=False)
    gt_boxes = filter_eval_boxes(nusc, gt_boxes, cfg.class_range, verbose=False)

    # Accumulate metric data for all classes and distance thresholds.
    metric_data_list = DetectionMetricDataList()
    for class_name in cfg.class_names:
        for dist_th in cfg.dist_ths:
            md = accumulate(
                gt_boxes, pred_boxes, class_name, cfg.dist_fcn_callable, dist_th
            )
            metric_data_list.set(class_name, dist_th, md)

    # Compute AP + TP metrics via the devkit metrics object.
    metrics = DetectionMetrics(cfg)
    for class_name in cfg.class_names:
        for dist_th in cfg.dist_ths:
            metric_data = metric_data_list[(class_name, dist_th)]
            ap = calc_ap(metric_data, cfg.min_recall, cfg.min_precision)
            metrics.add_label_ap(class_name, dist_th, ap)

        for metric_name in TP_METRICS:
            metric_data = metric_data_list[(class_name, cfg.dist_th_tp)]
            # Static classes have no meaningful motion/orientation attributes
            # (nuScenes protocol sets these TP metrics to NaN).
            if (
                class_name == "traffic_cone"
                and metric_name in ("attr_err", "vel_err", "orient_err")
            ) or (class_name == "barrier" and metric_name in ("attr_err", "vel_err")):
                tp = np.nan
            else:
                tp = calc_tp(metric_data, cfg.min_recall, metric_name)
            metrics.add_label_tp(class_name, metric_name, tp)

    if verbose:
        # One serialize() drives both diagnostic tables (public API; avoids
        # reaching into the private metrics._label_aps).
        serial = metrics.serialize()
        label_aps = serial["label_aps"]
        print("\n  Per-class AP (mean over dist thresholds):")
        for class_name in cfg.class_names:
            aps = [label_aps[class_name][dist_th] for dist_th in cfg.dist_ths]
            print(f"    {class_name:<22s} {float(np.mean(aps)):.4f}")

        tp_errors = serial.get("tp_errors", {})
        print("\n  TP error metrics (lower is better):")
        for k in ("trans_err", "scale_err", "orient_err", "vel_err", "attr_err"):
            print(f"    {k:<12s} {tp_errors.get(k, float('nan')):.4f}")
        print(
            f"  mAP={serial['mean_ap'] * 100:.2f}%  NDS={serial['nd_score'] * 100:.2f}%"
        )

    return metrics.mean_ap * 100, metrics.nd_score * 100
