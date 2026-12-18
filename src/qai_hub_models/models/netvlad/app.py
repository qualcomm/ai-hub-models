# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from qai_hub_models.models.templates.place_recognition.app import PlaceRecognitionApp


class NetVLADApp(PlaceRecognitionApp):
    """
    End-to-end app for NetVLAD place-recognition.

    Accepts image(s) as PIL Images, numpy arrays, or [0,1] float tensors,
    resizes to the model's canonical resolution, runs the model, and returns
    L2-normalized VLAD descriptors suitable for cosine-similarity retrieval.
    """
