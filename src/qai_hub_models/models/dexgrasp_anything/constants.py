# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Constants shared across the DexGrasp-Anything model, app, dataset and evaluator."""

from __future__ import annotations

# Points per object cloud; the exported scene encoder hard-codes this count.
NUM_COND_POINTS = 2048
# Point-cloud layout: xyz position columns, then surface-normal columns.
POS_DIMS = 3

# Grasp qpos layout: translation, then ShadowHand joint angles. D_X is the
# dimensionality of the grasp pose the model generates.
NUM_TRANSLATION_DIMS = 3
NUM_JOINT_DIMS = 24
D_X = NUM_TRANSLATION_DIMS + NUM_JOINT_DIMS

NUM_DIFFUSION_STEPS = 100
