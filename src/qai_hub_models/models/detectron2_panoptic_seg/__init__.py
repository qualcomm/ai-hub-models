# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from qai_hub_models.extern.pkg_resources import patch_pkg_resources

with patch_pkg_resources():
    from .app import Detectron2PanopticSegApp as App
    from .model import MODEL_ID
    from .model import Detectron2PanopticSeg as Model

__all__ = ["MODEL_ID", "App", "Model"]
