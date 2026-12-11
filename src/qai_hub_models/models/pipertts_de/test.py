# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from qai_hub_models.models.pipertts_de.demo import main as demo_main
from qai_hub_models.models.pipertts_de.model import PiperTTS_DE
from qai_hub_models.models.templates.pipertts.test_utils import (
    pipertts_calibration_length_scale_fits_flow,
    pipertts_conv_flow_matches_upstream,
    pipertts_flow_sample_inputs_match_model,
    pipertts_synthesize_and_verify,
)
from qai_hub_models.models.whisper_large_v3_turbo.model import WhisperLargeV3Turbo


def test_synthesized_audio() -> None:
    pipertts_synthesize_and_verify(PiperTTS_DE, WhisperLargeV3Turbo)


def test_demo() -> None:
    demo_main(is_test=True)


def test_sdp_conv_flow_matches_upstream() -> None:
    pipertts_conv_flow_matches_upstream(PiperTTS_DE)


def test_calibration_length_scale_fits_flow() -> None:
    pipertts_calibration_length_scale_fits_flow(PiperTTS_DE)


def test_flow_sample_inputs_match_model() -> None:
    pipertts_flow_sample_inputs_match_model(PiperTTS_DE)
