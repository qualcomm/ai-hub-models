# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from unittest.mock import MagicMock

import numpy as np
import piper_phonemize
import pytest
import torch
from piper_train.vits import modules

from qai_hub_models.datasets.common_voice import TTSLanguage
from qai_hub_models.models.templates.pipertts import app, model
from qai_hub_models.models.templates.pipertts.model import (
    SDP,
    UPSAMPLED_MAX_SEQ_LEN,
    Decoder,
    Flow,
)
from qai_hub_models.models.templates.pipertts.model_patch import conv_flow_reverse
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset


@pytest.mark.parametrize("num_samples", [1000, -1])
def test_calibration_samples_larger_than_dataset(
    monkeypatch: pytest.MonkeyPatch, num_samples: int
) -> None:
    dataset: list[tuple[str, list[None]]] = [("Sample text.", []) for _ in range(100)]

    encoder = MagicMock(
        return_value=(torch.zeros(1, 1, 1),) * 3 + (torch.ones(1, 1, 1),)
    )
    sdp = MagicMock(return_value=(torch.ones(1), torch.ones(1, 1, 1)), scale=1.0)
    sdp.get_input_spec.return_value = SDP.get_input_spec(sdp)
    collection = MagicMock(
        components={"sdp": sdp},
        encoder=encoder,
        sdp=sdp,
        flow=None,
        charsiu_encoder=None,
        charsiu_decoder=None,
        get_language=lambda: TTSLanguage.ENGLISH,
        get_calibration_dataset_cls=lambda: list,
    )
    monkeypatch.setattr(app, "instantiate_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(app, "ByT5Tokenizer", lambda: None)
    monkeypatch.setattr(
        app, "phonemize_text", lambda text, language: [1] * len(text.split())
    )
    samples = app.PiperTTSApp.get_calibration_data(
        collection, "sdp", num_samples=num_samples
    )
    assert len(samples["length_scale"]) == len(dataset)
    np.testing.assert_allclose(
        np.sort(np.asarray(samples["length_scale"]).reshape(-1)),
        np.geomspace(0.5, 2.0, 100),
    )


@pytest.mark.parametrize("value", [-6.0, -5.0, -4.999, 0.4, 4.999, 5.0, 6.0])
def test_conv_flow_linear_tails(value: float) -> None:
    torch.manual_seed(42)
    flow = modules.ConvFlow(2, 4, 3, 1).eval()
    mask = torch.tensor([[[1.0, 1.0, 0.0]]])
    conditioning = torch.randn(1, 4, 3)
    x = torch.full((1, 2, 3), value)
    with torch.no_grad():
        flow.proj.weight.normal_(std=0.05)
        expected = flow(x, mask, g=conditioning, reverse=True)
        actual = conv_flow_reverse(flow, x, mask, conditioning)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


def test_app_accepts_component_callables() -> None:
    encoder = MagicMock()
    sdp = MagicMock()
    flow = MagicMock()
    decoder = MagicMock()
    instance = app.PiperTTSApp(encoder, sdp, flow, decoder, TTSLanguage.ENGLISH)
    assert instance.encoder is encoder
    assert instance.sdp is sdp
    assert instance.flow is flow
    assert instance.decoder is decoder


def test_phonemize_normalizes_language(monkeypatch: pytest.MonkeyPatch) -> None:
    phonemizer = MagicMock(return_value=[["a"]])
    monkeypatch.setattr(piper_phonemize, "phonemize_espeak", phonemizer)
    app.phonemize_text.cache_clear()
    try:
        app.phonemize_text("Normalization test.", "EN-US")
        assert phonemizer.call_args.args[1] == "en-us"
    finally:
        app.phonemize_text.cache_clear()


@pytest.mark.parametrize("component", ["flow", "decoder"])
def test_calibration_reuses_encoder_and_sdp(
    monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    encoder = MagicMock(
        return_value=(torch.zeros(1, 192, 512),) * 3 + (torch.ones(1, 1, 512),)
    )
    durations = torch.zeros(1, 1, 512)
    durations[:, :, 0] = 3
    sdp = MagicMock(return_value=(torch.tensor([3.0]), durations))
    flow = MagicMock(return_value=torch.zeros(1, 192, 1536))
    flow.get_input_spec.return_value = Flow.get_input_spec(flow)
    decoder = MagicMock()
    decoder.get_input_spec.return_value = Decoder.get_input_spec(decoder)
    collection = MagicMock(
        components={"flow": flow, "decoder": decoder},
        encoder=encoder,
        sdp=sdp,
        flow=flow,
        charsiu_encoder=None,
        charsiu_decoder=None,
        get_language=lambda: TTSLanguage.ENGLISH,
        get_calibration_dataset_cls=lambda: list,
    )
    monkeypatch.setattr(
        app, "instantiate_dataset", lambda *args, **kwargs: [("Text.", [])]
    )
    monkeypatch.setattr(app, "ByT5Tokenizer", lambda: None)
    monkeypatch.setattr(app, "phonemize_text", lambda *args: [1])
    samples = app.PiperTTSApp.get_calibration_data(collection, component, num_samples=1)
    assert samples
    assert encoder.call_count == 1
    assert sdp.call_count == 1


def test_duration_fit_returns_selected_sdp_outputs() -> None:
    def predict_duration(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = torch.ceil(args[2] * 1000)
        return length, length.reshape(1, 1, 1)

    sdp = MagicMock(side_effect=predict_duration)
    scale, lengths, durations = app.fit_calibration_duration(
        sdp, torch.zeros(1, 1, 1), torch.ones(1, 1, 1), 2.0
    )
    assert lengths.max() <= UPSAMPLED_MAX_SEQ_LEN
    torch.testing.assert_close(lengths, torch.ceil(torch.tensor([scale]) * 1000))
    torch.testing.assert_close(durations.reshape(-1), lengths)
    assert sdp.call_count == app.CALIBRATION_LENGTH_SCALE_BISECTION_STEPS + 2


def test_calibration_fails_loudly_when_sample_cannot_fit() -> None:
    encoder = MagicMock(
        return_value=(torch.zeros(1, 1, 1),) * 3 + (torch.ones(1, 1, 512),)
    )
    sdp = MagicMock(return_value=(torch.tensor([2000.0]), torch.tensor([[[2000.0]]])))
    with pytest.raises(ValueError, match="even at length_scale"):
        app.prepare_calibration_inputs(encoder, sdp, [1] * 512, 2.0)
    assert encoder.call_count == 1


def test_encoder_and_downstream_calibrate_on_same_phonemes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    durations = torch.zeros(1, 1, 512)
    durations[:, :, 0] = 3
    encoder = MagicMock(
        return_value=(torch.zeros(1, 192, 512),) * 3 + (torch.ones(1, 1, 512),)
    )
    encoder.get_input_spec.return_value = model.Encoder.get_input_spec(encoder)
    sdp = MagicMock(return_value=(torch.tensor([3.0]), durations), scale=1.0)
    sdp.get_input_spec.return_value = SDP.get_input_spec(sdp)
    collection = MagicMock(
        components={"encoder": encoder, "sdp": sdp},
        encoder=encoder,
        sdp=sdp,
        flow=None,
        charsiu_encoder=None,
        charsiu_decoder=None,
        get_language=lambda: TTSLanguage.ENGLISH,
        get_calibration_dataset_cls=lambda: list,
    )
    texts: list[tuple[str, list[None]]] = [
        (f"Sentence {index}.", []) for index in range(25)
    ]
    monkeypatch.setattr(app, "instantiate_dataset", lambda *args, **kwargs: texts)
    monkeypatch.setattr(app, "ByT5Tokenizer", lambda: None)
    monkeypatch.setattr(
        app,
        "phonemize_text",
        lambda text, language: [len(word) for word in text.split()] * 9,
    )
    encoder_samples = app.PiperTTSApp.get_calibration_data(
        collection, "encoder", num_samples=25
    )
    encoder.reset_mock()
    app.PiperTTSApp.get_calibration_data(collection, "sdp", num_samples=25)
    downstream_inputs = [call.args[0] for call in encoder.call_args_list]
    assert len(downstream_inputs) == len(encoder_samples["x"])
    for encoder_input, downstream_input in zip(
        encoder_samples["x"], downstream_inputs, strict=True
    ):
        np.testing.assert_array_equal(np.asarray(encoder_input), downstream_input)


def _bare_flow(model_id: str = "pipertts_test") -> Flow:
    flow = Flow.__new__(Flow)
    torch.nn.Module.__init__(flow)
    flow.model_id = model_id
    flow._validation_inputs = None
    return flow


def _valid_flow_arrays() -> dict[str, np.ndarray]:
    return {
        name: np.zeros(shape, dtype=dtype)
        for name, (shape, dtype) in _bare_flow().get_input_spec().items()
    }


def test_flow_sample_inputs_load_lazily_from_recipe_asset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[tuple[object, ...]] = []

    def from_asset_store(*args: object) -> str:
        requested.append(args)
        return "asset"

    monkeypatch.setattr(
        CachedWebModelAsset, "from_asset_store", staticmethod(from_asset_store)
    )
    loads = MagicMock(return_value=_valid_flow_arrays())
    monkeypatch.setattr(model, "load_numpy", loads)
    flow = _bare_flow("pipertts_de")
    assert loads.call_count == 0
    first = flow.sample_inputs()
    second = flow.sample_inputs()
    assert loads.call_count == 1
    assert requested == [
        (
            "pipertts_de",
            model.FLOW_SAMPLE_ASSET_VERSION,
            model.FLOW_SAMPLE_INPUTS_FILENAME,
        )
    ]
    assert first.keys() == flow.get_input_spec().keys()
    first["m_p"][0].fill(1)
    assert not np.any(second["m_p"][0])
    assert not np.shares_memory(first["m_p"][0], second["m_p"][0])


@pytest.mark.parametrize("problem", ["shape", "dtype", "non_finite"])
def test_flow_sample_inputs_reject_invalid_asset(
    monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    arrays = _valid_flow_arrays()
    if problem == "shape":
        arrays["m_p"] = arrays["m_p"][:, :, :10]
    elif problem == "dtype":
        arrays["m_p"] = arrays["m_p"].astype(np.float16)
    else:
        arrays["m_p"][0, 0, 0] = np.nan
    monkeypatch.setattr(
        CachedWebModelAsset, "from_asset_store", staticmethod(lambda *a: "asset")
    )
    monkeypatch.setattr(model, "load_numpy", lambda asset: arrays)
    with pytest.raises(ValueError, match="m_p"):
        _bare_flow().sample_inputs()


def test_flow_factory_passes_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    get_model = MagicMock(return_value=torch.nn.Identity())
    monkeypatch.setattr(model, "get_model", get_model)
    init = MagicMock(return_value=None)
    monkeypatch.setattr(Flow, "__init__", init)
    Flow.from_pretrained("thorsten", "pipertts_de")
    get_model.assert_called_once_with("thorsten")
    assert init.call_args.args == (get_model.return_value, "pipertts_de")


def test_piper_model_id_follows_recipe_module() -> None:
    class RecipePiperTTS(model.PiperTTS):
        __module__ = "qai_hub_models.models.pipertts_de.model"

    assert RecipePiperTTS.get_model_id() == "pipertts_de"


@pytest.mark.parametrize("num_samples", [1, 24, 25, 100])
def test_calibration_schedule_balances_targets_and_scales(num_samples: int) -> None:
    schedule = app.calibration_schedule(num_samples)
    assert schedule == app.calibration_schedule(num_samples)
    targets, scales = zip(*schedule, strict=True)
    full_length_scales = [
        scale for target, scale in schedule if target == app.FULL_LENGTH_TARGET
    ]
    assert len(full_length_scales) == (
        num_samples // app.CALIBRATION_SAMPLES_PER_FULL_LENGTH
    )
    assert all(scale <= 1.0 for scale in full_length_scales)
    if num_samples == 100:
        for low, high in app.CALIBRATION_LENGTH_BUCKETS:
            assert sum(
                low <= min(target, model.MAX_SEQ_LEN) <= high for target in targets
            ) in (33, 34)
    np.testing.assert_allclose(sorted(scales), np.geomspace(0.5, 2.0, num_samples))
    if num_samples > 1:
        assert list(scales) != sorted(scales)
        assert targets[scales.index(2.0)] <= app.CALIBRATION_LENGTH_BUCKETS[0][1]
    assert app.calibration_schedule(1)[0][1] == 0.5


@pytest.mark.parametrize(
    ("component", "repeat"),
    [("encoder", False), ("sdp", False), ("charsiu_encoder", True)],
)
def test_calibration_requests_unrepeated_text_for_piper_components(
    monkeypatch: pytest.MonkeyPatch, component: str, repeat: bool
) -> None:
    requested: dict[str, object] = {}

    def instantiate(*args: object, **kwargs: object) -> list[tuple[str, list]]:
        requested.update(kwargs)
        return [("Text.", [])]

    component_model = MagicMock(scale=1.0)
    component_model.get_input_spec.return_value = {
        "encoder": model.Encoder.get_input_spec(component_model),
        "sdp": SDP.get_input_spec(component_model),
        "charsiu_encoder": {"input_ids": ((1, 1), "int32")},
    }[component]
    collection = MagicMock(
        components={component: component_model},
        get_language=lambda: TTSLanguage.ENGLISH,
        get_calibration_dataset_cls=lambda: list,
    )
    monkeypatch.setattr(app, "instantiate_dataset", instantiate)
    monkeypatch.setattr(app, "ByT5Tokenizer", lambda: None)
    monkeypatch.setattr(app, "calibration_phonemes", lambda *args: ([1], 1))
    monkeypatch.setattr(
        app,
        "prepare_calibration_inputs",
        lambda *args: ((torch.zeros(1),) * 4, 1.0, torch.ones(1), torch.ones(1)),
    )
    monkeypatch.setattr(app, "calibrate_charsiu_encoder", lambda *args: None)
    monkeypatch.setattr(app, "make_hub_dataset_entries", lambda *args: {})
    app.PiperTTSApp.get_calibration_data(collection, component, num_samples=1)
    assert requested["repeat"] is repeat


@pytest.mark.parametrize(
    ("y_length", "expected_windows"), [(1, 1), (40, 1), (41, 2), (81, 3), (1536, 38)]
)
def test_decoder_windows_match_inference_chunking(
    y_length: int, expected_windows: int
) -> None:
    z = torch.randn(1, 192, UPSAMPLED_MAX_SEQ_LEN)
    windows = app.decoder_windows(z, torch.tensor([float(y_length)]))
    assert len(windows) == expected_windows
    window_len = model.MAX_DEC_SEQ_LEN + 2 * model.DEC_SEQ_OVERLAP
    assert all(window.shape == (1, 192, window_len) for window in windows)
    head = model.MAX_DEC_SEQ_LEN + model.DEC_SEQ_OVERLAP
    torch.testing.assert_close(windows[0][:, :, :head], z[:, :, :head])
    assert not torch.any(windows[0][:, :, head:])
    decoder_inputs: list[torch.Tensor] = []

    def decoder(window: torch.Tensor) -> torch.Tensor:
        decoder_inputs.append(window)
        return torch.zeros(1, 1, window.shape[2] * model.UPSAMPLE_FACTOR)

    app.decode_chunks(decoder, z, torch.tensor([float(y_length)]))
    assert len(decoder_inputs) == len(windows)
    for used, expected in zip(decoder_inputs, windows, strict=True):
        torch.testing.assert_close(used, expected)


@pytest.mark.parametrize("target_length", [64, 200, 450, 512])
def test_calibration_repeats_whole_sentences_within_target(
    monkeypatch: pytest.MonkeyPatch, target_length: int
) -> None:
    monkeypatch.setattr(
        app, "phonemize_text", lambda text, language: [1] * (70 * len(text.split()))
    )
    ids, repeats = app.calibration_phonemes("Text", TTSLanguage.ENGLISH, target_length)
    assert len(ids) == repeats * 70
    assert len(ids) <= max(target_length, 70)
    assert len(ids) <= 512
    assert repeats >= 1


@pytest.mark.parametrize("sentence_length", [70, 128, 512, 600])
def test_calibration_full_length_repeats_then_truncates(
    monkeypatch: pytest.MonkeyPatch, sentence_length: int
) -> None:
    monkeypatch.setattr(
        app,
        "phonemize_text",
        lambda text, language: [1] * (sentence_length * len(text.split())),
    )
    ids, repeats = app.calibration_phonemes(
        "Text", TTSLanguage.ENGLISH, app.FULL_LENGTH_TARGET
    )
    assert len(ids) == repeats * sentence_length
    assert len(ids) > model.MAX_SEQ_LEN
    x, x_lengths = app.prepare_input(ids)
    assert x.shape == (1, model.MAX_SEQ_LEN)
    assert x_lengths.item() == model.MAX_SEQ_LEN
    assert torch.all(x == 1)


def test_calibration_full_length_rejects_non_growing_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "phonemize_text", lambda *args: [1])
    with pytest.raises(ValueError, match="cannot produce a full-length"):
        app.calibration_phonemes("", TTSLanguage.ENGLISH, app.FULL_LENGTH_TARGET)
