# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from importlib.resources import files

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from typing_extensions import Self

from qai_hub_models import Precision
from qai_hub_models.utils.base_dataset import BaseDataset
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.input_spec import InputSpec, IoType, OutputSpec, TensorSpec

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1

# Silero-VAD operates on 512-sample chunks at 16 kHz (32 ms per chunk).
SAMPLE_RATE = 16000
CHUNK_SIZE = 512  # samples per inference step at 16 kHz
CONTEXT_SIZE = 64  # samples of look-back context prepended to each chunk
STATE_SHAPE = (
    2,
    128,
)  # LSTM state: (h_and_c, hidden_dim) — batch dim is dim 0 in get_input_spec
WEIGHTS_FILE = "silero_vad_16k.safetensors"


class _SileroInnerNative(nn.Module):
    """Eager PyTorch port of Silero-VAD's 16 kHz model.

    Mirrors upstream's readable reference (``silero_vad/tinygrad_model.py``)
    and loads the plain ``silero_vad_16k.safetensors`` weights shipped with the
    package, so the shipped TorchScript model is never used. Submodule names
    match the safetensors keys.
    """

    N_FFT = 256
    HOP_LENGTH = 128
    STFT_PAD = 64

    def __init__(self) -> None:
        super().__init__()
        self.cutoff = self.N_FFT // 2 + 1
        self.stft_conv = nn.Conv1d(
            1, 2 * self.cutoff, self.N_FFT, stride=self.HOP_LENGTH, bias=False
        )
        self.conv1 = nn.Conv1d(129, 128, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(128, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1)
        self.lstm_cell = nn.LSTMCell(input_size=128, hidden_size=128)
        # Upstream's Conv1d(128, 1, 1) is converted by QAIRT into a 1x128 spatial
        # conv on HTP (PSNR ~11 dB); Linear lowers to FullyConnected and is exact.
        self.final_conv = nn.Linear(128, 1)

    @classmethod
    def from_pretrained(cls) -> Self:
        weights_path = files("silero_vad.data").joinpath(WEIGHTS_FILE)
        state_dict = load_file(str(weights_path))
        state_dict["final_conv.weight"] = state_dict["final_conv.weight"].squeeze(-1)
        model = cls()
        model.load_state_dict(state_dict)
        return model

    def forward(
        self,
        x: torch.Tensor,  # [1, 576] context + chunk
        h: torch.Tensor,  # [1, 128] LSTM hidden state
        c: torch.Tensor,  # [1, 128] LSTM cell state
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.pad(x, (0, self.STFT_PAD), mode="reflect").unsqueeze(1)
        x = self.stft_conv(x)
        x = torch.sqrt(x[:, : self.cutoff] ** 2 + x[:, self.cutoff :] ** 2)
        x = F.relu(self.conv1(x))  # [1, 128, 4]
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x)).squeeze(-1)  # [1, 128]
        h_new, c_new = self.lstm_cell(x, (h, c))
        prob = torch.sigmoid(self.final_conv(F.relu(h_new)))  # [1, 1]
        return prob, h_new, c_new


class SileroVAD(BaseModel):
    """Silero Voice Activity Detection model.

    Processes one 32 ms audio chunk per inference call and returns a speech
    probability.  LSTM state (``h``, ``c``) and look-back context are explicit
    inputs and outputs so the caller can thread them across chunks for
    streaming inference — matching the official Silero-VAD ONNX interface.

    Interface (get_input_spec / compiled model)
    -------------------------------------------
    Inputs:
        audio_chunk : float32 [1, 512]    — 32 ms of audio at 16 kHz
        state       : float32 [1, 2, 128] — LSTM state (zeros on first call)
        context     : float32 [1, 64]     — look-back context (zeros on first call)

    Outputs:
        speech_prob : float32 [1, 1]      — speech probability in [0, 1]
        state_out   : float32 [1, 2, 128] — updated LSTM state
        context_out : float32 [1, 64]     — updated look-back context

    Evaluation note
    ---------------
    Accurate VAD evaluation requires stateful streaming inference — the LSTM
    state must be threaded across all chunks of each audio file.  The standard
    evaluate harness does not support cross-call state threading, so this model
    does not register an eval dataset.  Use ``app.py`` with the full Earnings-21
    eval-10 audio files for end-to-end streaming accuracy measurement.
    Calibration uses ``SileroVADCalibrationDataset`` for quantization (state is not
    required for calibration — only the activation distribution matters).
    """

    def __init__(self, inner: _SileroInnerNative) -> None:
        super().__init__()
        self.inner = inner

    def forward(
        self,
        audio_chunk: torch.Tensor,
        state: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one 32 ms inference step.

        Parameters
        ----------
        audio_chunk:
            Raw audio samples, shape [1, 512], float32, range [-1, 1].
        state:
            LSTM state from the previous step, shape [1, 2, 128].
            Pass ``torch.zeros(1, 2, 128)`` for the first chunk.
        context:
            Look-back context from the previous step, shape [1, 64].
            Pass ``torch.zeros(1, 64)`` for the first chunk.

        Returns
        -------
        speech_prob : torch.Tensor
            Speech probability for this chunk, shape [1, 1], range [0, 1].
        state_out : torch.Tensor
            Updated LSTM state, shape [1, 2, 128].
        context_out : torch.Tensor
            Updated look-back context, shape [1, 64].
        """
        h = state[:, 0]  # [batch, 128]
        c = state[:, 1]  # [batch, 128]
        x = torch.cat([context, audio_chunk], dim=-1)  # [1, 576]
        prob, h_new, c_new = self.inner(x, h, c)
        state_out = torch.stack([h_new, c_new], dim=1)  # [batch, 2, 128]
        context_out = x[:, -CONTEXT_SIZE:]  # [1, 64]
        return prob, state_out, context_out

    @classmethod
    def from_pretrained(cls) -> Self:
        """Load Silero VAD with bundled pretrained weights."""
        return cls(_SileroInnerNative.from_pretrained())

    @staticmethod
    def get_input_spec(
        batch_size: int = 1,
    ) -> InputSpec:
        return {
            "audio_chunk": TensorSpec(
                shape=(batch_size, CHUNK_SIZE), dtype="float32", io_type=IoType.TENSOR
            ),
            "state": TensorSpec(
                shape=(batch_size, *STATE_SHAPE), dtype="float32", io_type=IoType.TENSOR
            ),
            "context": TensorSpec(
                shape=(batch_size, CONTEXT_SIZE), dtype="float32", io_type=IoType.TENSOR
            ),
        }

    @staticmethod
    def get_output_spec() -> OutputSpec:
        return {
            "speech_prob": TensorSpec(io_type=IoType.TENSOR),
            "state_out": TensorSpec(io_type=IoType.TENSOR),
            "context_out": TensorSpec(io_type=IoType.TENSOR),
        }

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        from qai_hub_models.models.silero_vad.dataset import SileroVADCalibrationDataset

        return SileroVADCalibrationDataset

    def get_hub_litemp_percentage(self, _: Precision) -> float:
        """Returns the Lite-MP percentage value for the specified mixed precision quantization."""
        return 25.0
