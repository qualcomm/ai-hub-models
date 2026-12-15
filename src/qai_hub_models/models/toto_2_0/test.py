# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pyarrow as pa
import pytest
import torch

from qai_hub_models.models.toto_2_0 import App
from qai_hub_models.models.toto_2_0 import dataset as dataset_module
from qai_hub_models.models.toto_2_0.dataset import (
    BOOM_CONFIGS,
    CONTEXT_LENGTH,
    PATCH_SIZE,
    PREDICTION_LENGTH,
    WINDOWS_PER_SERIES,
    BoomDataset,
    select_windows,
    shard_filename,
)
from qai_hub_models.models.toto_2_0.demo import main as demo_main
from qai_hub_models.models.toto_2_0.evaluator import BoomForecastEvaluator
from qai_hub_models.models.toto_2_0.external_repos.toto.toto2.toto2.configuration import (
    Toto2ModelConfig,
)
from qai_hub_models.models.toto_2_0.external_repos.toto.toto2.toto2.model import (
    Toto2Model,
)
from qai_hub_models.models.toto_2_0.model import (
    FP16_RESIDUAL_SCALE,
    MODEL_ASSET_VERSION,
    MODEL_ID,
    Toto2,
)
from qai_hub_models.models.toto_2_0.model_patches import (
    causal_standardize,
    denormalize_last_patch,
    rescale_residual_for_fp16,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset
from qai_hub_models.utils.base_dataset import DatasetSplit

WINDOW_LENGTH = CONTEXT_LENGTH + PREDICTION_LENGTH
GOLDEN_FILENAME = "toto2_22m_golden_v2.npz"


def _small_toto2_source() -> torch.nn.Module:
    config = Toto2ModelConfig(
        patch_size=PATCH_SIZE,
        d_model=64,
        num_heads=4,
        num_layers=2,
        layer_group_size=2,
        num_variate_layers_per_group=1,
        variate_layer_first=True,
        residual_attn_ratio=Toto2ModelConfig.compute_residual_attn_ratio(
            CONTEXT_LENGTH, PATCH_SIZE
        ),
    )
    torch.manual_seed(0)
    return Toto2Model(config).eval()


def _write_boom_shards(root: Path, series: np.ndarray) -> None:
    table = pa.table({"item_id": ["s0"], "freq": ["5T"], "target": [series.tolist()]})
    for config in BOOM_CONFIGS:
        path = root / shard_filename(config)
        path.parent.mkdir(parents=True, exist_ok=True)
        with (
            pa.OSFile(str(path), "wb") as sink,
            pa.ipc.new_stream(sink, table.schema) as writer,
        ):
            writer.write_table(table)


def _use_local_shards(
    monkeypatch: pytest.MonkeyPatch, root: Path, series: np.ndarray
) -> None:
    _write_boom_shards(root, series)
    monkeypatch.setattr(
        dataset_module,
        "shard_asset",
        lambda config: SimpleNamespace(
            path=root / shard_filename(config),
            is_fetched=True,
            fetch=lambda: None,
        ),
    )


@pytest.fixture(scope="module")
def exported_graph(tmp_path_factory: pytest.TempPathFactory) -> onnx.ModelProto:
    output_path = tmp_path_factory.mktemp("toto2_onnx") / "toto2.onnx"
    torch.onnx.export(
        Toto2(_small_toto2_source(), "22m").eval(),
        (torch.randn(1, 1, CONTEXT_LENGTH),),
        output_path,
        input_names=["target"],
        output_names=["quantiles"],
        opset_version=19,
        dynamo=False,
    )
    return onnx.load(str(output_path))


def test_task() -> None:
    wrapper = Toto2(_small_toto2_source(), "22m").eval()
    target = (
        np.random.default_rng(0)
        .normal(10.0, 2.0, size=(2, 1, CONTEXT_LENGTH))
        .astype(np.float32)
    )
    quantiles = App(wrapper).predict(target)
    assert quantiles.shape == (2, len(wrapper.quantile_levels), 1, PREDICTION_LENGTH)
    assert np.isfinite(quantiles).all()
    assert (np.diff(quantiles, axis=1) >= 0).all()


def test_demo() -> None:
    demo_main(is_test=True)


def test_boom_windows_respect_chronological_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    length = 4096
    series = np.arange(length, dtype=np.float64)
    _use_local_shards(monkeypatch, tmp_path, series)
    val_end = length * 3 // 4
    assert (
        len(BoomDataset(split=DatasetSplit.TRAIN))
        == len(BOOM_CONFIGS) * WINDOWS_PER_SERIES
    )
    assert len(BoomDataset(split=DatasetSplit.TEST)) == len(BOOM_CONFIGS) * len(
        select_windows(series, "5T", DatasetSplit.TEST)
    )
    for start, _ in select_windows(series, "5T", DatasetSplit.TRAIN):
        assert start + WINDOW_LENGTH <= length // 2
    for start, _ in select_windows(series, "5T", DatasetSplit.VAL):
        assert start >= length // 2
        assert start + WINDOW_LENGTH <= val_end
    for start, _ in select_windows(series, "5T", DatasetSplit.TEST):
        assert start >= val_end
    target, (future, mase_scale, loc, scale) = BoomDataset(split=DatasetSplit.VAL)[0]
    assert target.shape == (1, CONTEXT_LENGTH)
    assert target.dtype == torch.float32
    assert future.shape == (1, PREDICTION_LENGTH)
    assert mase_scale.shape == (1,)
    assert loc.shape == scale.shape == (1, CONTEXT_LENGTH)


def test_boom_evaluator_known_crps_and_mase() -> None:
    wrapper = Toto2(_small_toto2_source(), "22m")
    future = torch.ones(1, 1, PREDICTION_LENGTH)
    evaluator = BoomForecastEvaluator(wrapper.quantile_levels)
    evaluator.add_batch(
        torch.zeros(1, len(wrapper.quantile_levels), 1, PREDICTION_LENGTH),
        (
            future,
            torch.full((1, 1), 2.0),
            torch.zeros(1, 1, CONTEXT_LENGTH),
            torch.ones(1, 1, CONTEXT_LENGTH),
        ),
    )
    # All quantiles forecast 0 for a target of 1: CRPS = mean over levels of 2q = 1.0; MASE = 1 / 2.
    assert evaluator.get_accuracy_score() == pytest.approx(1.0)
    assert evaluator.get_mase() == pytest.approx(0.5)


def test_forward_matches_upstream_on_observed_input() -> None:
    reference: Any = _small_toto2_source()
    wrapper = Toto2(_small_toto2_source(), "22m").eval()
    observed = torch.ones(2, 1, CONTEXT_LENGTH, dtype=torch.bool)
    series_ids = torch.zeros(2, 1, dtype=torch.int64)
    for offset in (0.0, 500.0):
        target = torch.randn(2, 1, CONTEXT_LENGTH) + offset
        with torch.no_grad():
            _, loc, scale = reference.scaler(target, observed)
            expected = denormalize_last_patch(
                reference(target, observed, observed, series_ids).quantiles.transpose(
                    0, 1
                )[..., -1, :],
                loc,
                scale,
            )
            standardized, host_loc, host_scale = causal_standardize(target, PATCH_SIZE)
            actual = denormalize_last_patch(wrapper(standardized), host_loc, host_scale)
        assert actual.shape == expected.shape
        assert torch.allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_fp16_residual_rescale_preserves_outputs() -> None:
    source = _small_toto2_source()
    wrapper = Toto2(source, "22m").eval()
    target = torch.randn(2, 1, CONTEXT_LENGTH)
    with torch.no_grad():
        expected = wrapper(target)
    rescale_residual_for_fp16(source, FP16_RESIDUAL_SCALE)
    with torch.no_grad():
        actual = wrapper(target)
    assert torch.allclose(actual, expected, atol=1e-4)


def test_toto2_onnx_export_has_no_5d_intermediates(
    exported_graph: onnx.ModelProto,
) -> None:
    graph = onnx.shape_inference.infer_shapes(exported_graph).graph
    ranks = [len(v.type.tensor_type.shape.dim) for v in graph.value_info]
    assert max(ranks) <= 4


def test_real_checkpoint_matches_golden_output() -> None:
    asset = CachedWebModelAsset.from_asset_store(
        MODEL_ID, MODEL_ASSET_VERSION, GOLDEN_FILENAME
    )
    asset.fetch()
    model = Toto2.from_pretrained("22m").eval()
    with np.load(asset.path) as golden:
        standardized, loc, scale = causal_standardize(
            torch.from_numpy(golden["target"]), PATCH_SIZE
        )
        with torch.no_grad():
            actual = denormalize_last_patch(model(standardized), loc, scale)
        np.testing.assert_allclose(
            actual.numpy(), golden["quantiles"], rtol=1e-4, atol=1e-4
        )
