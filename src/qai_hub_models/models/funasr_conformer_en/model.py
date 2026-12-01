# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Any

import torch
from funasr import AutoModel
from typing_extensions import Self

from qai_hub_models.models.funasr_conformer_en.evaluator import (
    FunASRConformerEvaluator,
)
from qai_hub_models.models.funasr_conformer_en.model_patches import (
    _ConformerEncoderWithCTC,
    patch_layer_drop,
)
from qai_hub_models.utils.base_dataset import BaseDataset
from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.input_spec import InputSpec, IoType, OutputSpec, TensorSpec

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1
HF_MODEL_ID = "funasr/conformer-en"

# Conformer-en frontend: 16kHz, 80 mel bins, LFR m=7 n=6 → input_size=560
SAMPLE_RATE = 16000
FBANK_BINS = 80
LFR_M = 7
LFR_N = 6
INPUT_SIZE = FBANK_BINS * LFR_M  # 560

# Fixed-length input: 10 seconds of raw audio at 16kHz
DEFAULT_AUDIO_LENGTH = 160000  # 10s x 16kHz

# Actual frame count produced by WavFrontend for DEFAULT_AUDIO_LENGTH samples.
# WavFrontend: 25ms window / 10ms shift → ~998 fbank frames, LFR n=6 → ceil(998/6)=167.
# This must match the model's traced input shape and the InferenceJobModel input spec.
DEFAULT_NUM_FRAMES = 167


class FunASRConformerEn(BaseModel):
    """
    FunASR Conformer-EN English ASR model.

    Architecture:
    - WavFrontend preprocessing: 16kHz audio → 80-dim mel + LFR(m=7,n=6) → 560-dim features
    - ConformerEncoder: 32 blocks, 512 hidden dim, 16 heads
    - CTC head: Linear(512 → 4200) + log_softmax

    The exported model takes pre-computed mel-LFR features as input (features
    are produced by the WavFrontend and are not part of the exported graph, as
    the frontend uses non-differentiable DSP ops that don't trace cleanly).
    CTC decoding is performed in the App layer.

    """

    def __init__(
        self,
        model: _ConformerEncoderWithCTC,
        token_list: list[str],
        frontend: Any,
    ) -> None:
        super().__init__()
        self.model = model
        self.token_list = token_list
        self.frontend = frontend

    @classmethod
    def from_pretrained(cls) -> Self:
        """Load FunASR conformer-en from HuggingFace."""
        auto = AutoModel(
            model=HF_MODEL_ID,
            hub="hf",
            disable_update=True,
            device="cpu",
        )
        inner = auto.model.cpu().eval()
        token_list = auto.kwargs["token_list"]
        frontend = auto.kwargs["frontend"]
        model = _ConformerEncoderWithCTC(inner.encoder, inner.ctc.ctc_lo)
        patch_layer_drop(model)
        return cls(model, token_list, frontend)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """
        Run Conformer encoder and CTC on pre-computed mel-LFR features.

        Parameters
        ----------
        feats
            Shape (1, T, 560) — mel-LFR features, float32.

        Returns
        -------
        log_probs: torch.Tensor
            Shape (1, T, 4200) — CTC log-probabilities.
        """
        return self.model(feats)

    def get_input_spec(
        self,
        batch_size: int = 1,
        num_frames: int = DEFAULT_NUM_FRAMES,
    ) -> InputSpec:
        """
        Input spec for the exported encoder+CTC model.

        num_frames defaults to DEFAULT_NUM_FRAMES (167), the actual frame count
        produced by WavFrontend for a full 10-second / 160,000-sample chunk.
        """
        return {
            "feats": TensorSpec(
                shape=(batch_size, num_frames, INPUT_SIZE),
                dtype="float32",
                io_type=IoType.TENSOR,
            ),
        }

    def get_output_spec(self) -> OutputSpec:
        return {"log_probs": TensorSpec()}

    def get_evaluator(self) -> BaseEvaluator:
        return FunASRConformerEvaluator(self.token_list or [])

    @classmethod
    def get_eval_dataset_classes(cls) -> list[type[BaseDataset]]:
        from qai_hub_models.models.funasr_conformer_en.dataset import (
            ConformerLibriSpeechDataset,
        )

        return [ConformerLibriSpeechDataset]

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        from qai_hub_models.models.funasr_conformer_en.dataset import (
            ConformerLibriSpeechDataset,
        )

        return ConformerLibriSpeechDataset
