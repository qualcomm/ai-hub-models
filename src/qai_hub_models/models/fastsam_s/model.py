# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Self

from qai_hub_models import Precision
from qai_hub_models.models.templates.fastsam.model import Fast_SAM

MODEL_ID = __name__.split(".")[-2]
DEFAULT_WEIGHTS = "FastSAM-s.pt"
MODEL_ASSET_VERSION = 1


class FastSAM_S(Fast_SAM):
    """Exportable FastSAM model, end-to-end."""

    @classmethod
    def from_pretrained(cls, ckpt_name: str = DEFAULT_WEIGHTS) -> Self:
        # It seems that we're using __func__ directly to ensure that the
        # returned object is a FastSAM_S rather than a FastSAM.
        return Fast_SAM.from_pretrained.__func__(FastSAM_S, ckpt_name)  # type: ignore[attr-defined]

    def get_hub_litemp_percentage(self, precision: Precision) -> float:
        """Returns the Lite-MP percentage value for the specified mixed precision quantization."""
        return 30
