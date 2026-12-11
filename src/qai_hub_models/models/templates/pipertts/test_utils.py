# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from piper_train.vits import modules

from qai_hub_models.models.templates.hf_whisper.model import HfWhisper
from qai_hub_models.models.templates.pipertts.app import (
    DEFAULT_TEXTS,
    LANGUAGE_MAP_ph,
    PiperTTSApp,
    calibration_phonemes,
    fit_calibration_duration,
    make_flow_sample_inputs,
    phonemize_text,
    prepare_input,
)
from qai_hub_models.models.templates.pipertts.model import (
    DEFAULT_NOISE_SCALE_W,
    MAX_SEQ_LEN,
    SDP,
    UPSAMPLED_MAX_SEQ_LEN,
    VOICE_SPEED,
    Encoder,
    get_model,
)
from qai_hub_models.models.templates.pipertts.model_patch import conv_flow_reverse
from qai_hub_models.models.templates.voiceai_tts.test_utils import (
    assert_transcription_matches,
)

if TYPE_CHECKING:
    from qai_hub_models.models.templates.pipertts.model import PiperTTS


def pipertts_synthesize_and_verify(
    model_cls: type[PiperTTS],
    whisper_model_cls: type[HfWhisper],
) -> None:
    # Pin Flow's randn-initialized fixed_noise so Whisper round-trip is stable.
    torch.manual_seed(42)
    model = model_cls.from_pretrained()
    language = model.get_language()
    out_audio_path = PiperTTSApp(
        model.encoder, model.sdp, model.flow, model.decoder, language
    ).predict(DEFAULT_TEXTS[language])

    whisper_model = whisper_model_cls.from_pretrained()
    assert_transcription_matches(
        out_audio_path,
        DEFAULT_TEXTS[language],
        whisper_model.encoder,
        whisper_model.decoder,
        whisper_model_cls.get_hf_whisper_version(),
    )


def pipertts_conv_flow_matches_upstream(model_cls: type[PiperTTS]) -> None:
    """Check the QNN-safe ConvFlow path against Piper's original reverse path."""
    voice_id = model_cls.get_voice_id()
    encoder = Encoder(get_model(voice_id))
    sdp = SDP(encoder.gen, VOICE_SPEED[voice_id])
    language = model_cls.get_language()
    phoneme_ids = phonemize_text(DEFAULT_TEXTS[language], LANGUAGE_MAP_ph[language])
    x, x_lengths = prepare_input(phoneme_ids)

    with torch.no_grad():
        x_encoded, _, _, x_mask = encoder(x, x_lengths)
        dp = sdp.gen.dp
        dp_x = dp.pre(torch.detach(x_encoded))
        dp_x = dp.convs(dp_x, x_mask)
        dp_x = dp.proj(dp_x) * x_mask
        z = (
            sdp.sdp_noise_pattern[:, :, : x_encoded.shape[2]]  # type: ignore[index, unused-ignore]
            .expand(x_encoded.size(0), -1, -1)
            .to(x_encoded.device)
            * DEFAULT_NOISE_SCALE_W
        )

        flows = list(reversed(dp.flows))
        flows = [*flows[:-2], flows[-1]]
        for flow in flows:
            expected = flow(z, x_mask, g=dp_x, reverse=True)
            if isinstance(flow, modules.ConvFlow):
                actual = conv_flow_reverse(flow, z, x_mask, dp_x)
                torch.testing.assert_close(actual, expected)
                z = actual
            else:
                z = expected


def pipertts_calibration_length_scale_fits_flow(model_cls: type[PiperTTS]) -> None:
    """Ensure calibration samples fit Flow's fixed output shape."""
    voice_id = model_cls.get_voice_id()
    encoder = Encoder(get_model(voice_id))
    sdp = SDP(encoder.gen, VOICE_SPEED[voice_id])
    language = model_cls.get_language()
    phoneme_ids, _ = calibration_phonemes(
        DEFAULT_TEXTS[language], language, MAX_SEQ_LEN
    )
    x, x_lengths = prepare_input(phoneme_ids)

    with torch.no_grad():
        x_encoded, _, _, x_mask = encoder(x, x_lengths)
        _, y_lengths, _ = fit_calibration_duration(sdp, x_encoded, x_mask, 2.0)
    assert int(y_lengths.max()) <= UPSAMPLED_MAX_SEQ_LEN


def pipertts_flow_sample_inputs_match_model(model_cls: type[PiperTTS]) -> None:
    """Guard the saved Flow sample asset against checkpoint or spec drift."""
    model = model_cls.from_pretrained()
    saved = model.flow.sample_inputs()
    expected = make_flow_sample_inputs(
        model.encoder, model.sdp, model_cls.get_language()
    )
    assert saved.keys() == expected.keys()
    for name in ("y_mask", "attn_squeezed", "noise_scale"):
        np.testing.assert_array_equal(saved[name][0], expected[name][0])
    for name in ("m_p", "logs_p"):
        np.testing.assert_allclose(saved[name][0], expected[name][0], atol=1e-5)
