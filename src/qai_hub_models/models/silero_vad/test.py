# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io.wavfile
import torch

from qai_hub_models.models.silero_vad.app import SileroVADApp
from qai_hub_models.models.silero_vad.demo import main as demo_main
from qai_hub_models.models.silero_vad.model import (
    CHUNK_SIZE,
    CONTEXT_SIZE,
    STATE_SHAPE,
    SileroVAD,
)


def _make_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return zero-initialised inputs for one inference step."""
    chunk = torch.randn(1, CHUNK_SIZE) * 0.01
    state = torch.zeros(1, *STATE_SHAPE)
    context = torch.zeros(1, CONTEXT_SIZE)
    return chunk, state, context


def test_task(tmp_path: Path) -> None:
    """Model produces correctly shaped outputs with values in [0, 1].

    Also verifies that state and context thread correctly across consecutive
    chunks and that SileroVADApp.predict returns valid speech segments.
    """
    model = SileroVAD.from_pretrained()
    chunk, state, context = _make_inputs()
    with torch.no_grad():
        prob, state_out, ctx_out = model(chunk, state, context)

    assert prob.shape == (1, 1), f"Expected [1,1], got {prob.shape}"
    assert state_out.shape == (1, *STATE_SHAPE), (
        f"Expected {(1, *STATE_SHAPE)}, got {state_out.shape}"
    )
    assert ctx_out.shape == (1, CONTEXT_SIZE), (
        f"Expected [1,{CONTEXT_SIZE}], got {ctx_out.shape}"
    )
    assert 0.0 <= float(prob) <= 1.0, f"Probability out of range: {float(prob)}"

    # Verify state and context thread correctly across consecutive chunks
    state_loop = torch.zeros(1, *STATE_SHAPE)
    context_loop = torch.zeros(1, CONTEXT_SIZE)
    probs = []
    for _ in range(10):
        chunk_loop = torch.randn(1, CHUNK_SIZE) * 0.01
        with torch.no_grad():
            prob_loop, state_loop, context_loop = model(
                chunk_loop, state_loop, context_loop
            )
        probs.append(float(prob_loop))
        assert state_loop.shape == (1, *STATE_SHAPE)
        assert context_loop.shape == (1, CONTEXT_SIZE)
    assert state_loop.abs().sum() > 0, "State unchanged after 10 chunks"
    assert all(0.0 <= p <= 1.0 for p in probs), "Probabilities out of range"

    # App.predict returns a list of dicts with start/end keys
    sr = 16000
    silence = torch.zeros(sr)
    tone = torch.sin(2 * torch.pi * 440 * torch.arange(sr) / sr)
    audio = torch.cat([silence, tone, silence]).unsqueeze(0)
    audio_path = str(tmp_path / "test.wav")
    scipy.io.wavfile.write(audio_path, sr, audio.squeeze(0).numpy().astype(np.float32))

    app = SileroVADApp(model)
    segments = app.predict(audio_path)

    assert isinstance(segments, list)
    for seg in segments:
        assert "start" in seg and "end" in seg
        assert seg["start"] >= 0.0
        assert seg["end"] > seg["start"]


def test_demo() -> None:
    """Demo script runs without error."""
    demo_main(is_test=True)
