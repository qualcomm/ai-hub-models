# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from unittest.mock import Mock

import pytest
import torch

pytest.importorskip(
    "lerobot",
    reason="This test requires lerobot (pi05's requirements).",
)

from qai_hub_models import Precision
from qai_hub_models.models.pi05 import model as pi05_model
from qai_hub_models.models.pi05.evaluator import (
    Pi05ActionChunkEvaluator,
    squared_error,
)
from qai_hub_models.utils.metrics import ACTION_CHUNK_RMSE
from qai_hub_models.utils.quantization_aimet_onnx import AIMETOnnxQuantizableMixin


def _rmse(pred: torch.Tensor, gt: torch.Tensor) -> float:
    evaluator = Pi05ActionChunkEvaluator()
    evaluator.add_batch(pred, gt)
    return evaluator.get_accuracy_score()


def test_identical_chunks_have_zero_rmse() -> None:
    gt = torch.randn(2, 50, 7)
    assert _rmse(gt.clone(), gt) == 0.0


def test_rmse_matches_closed_form() -> None:
    gt = torch.ones(1, 4, 2)
    assert _rmse(gt + 0.1, gt) == pytest.approx(0.1, abs=1e-6)


@pytest.mark.parametrize("pred_shape", [(1, 6, 2), (1, 4, 3), (2, 4, 2)])
def test_squared_error_rejects_a_chunk_of_another_shape(
    pred_shape: tuple[int, int, int],
) -> None:
    with pytest.raises(ValueError, match="differ"):
        squared_error(torch.ones(pred_shape), torch.ones(1, 4, 2))


def test_squared_error_of_equal_shapes() -> None:
    assert squared_error(torch.ones(1, 4, 2) * 2, torch.ones(1, 4, 2)) == (8.0, 8)


def test_rmse_accepts_other_dtype_inputs() -> None:
    gt = torch.randn(1, 5, 3, dtype=torch.float64)
    assert _rmse(gt.float(), gt) == pytest.approx(0.0, abs=1e-6)


def test_rmse_is_pooled_over_batches() -> None:
    gt = torch.ones(1, 4, 2)
    evaluator = Pi05ActionChunkEvaluator()
    evaluator.add_batch(gt + 0.1, gt)
    evaluator.add_batch(gt + 1.0, gt)
    # sqrt((0.01 + 1.0) / 2), not the mean of 0.1 and 1.0
    assert evaluator.get_accuracy_score() == pytest.approx(0.71063, abs=1e-4)
    assert evaluator.formatted_accuracy() == "0.7106 RMSE"
    evaluator.reset()
    evaluator.add_batch(gt + 0.1, gt)
    assert evaluator.get_accuracy_score() == pytest.approx(0.1, abs=1e-6)


def test_rmse_does_not_depend_on_batching() -> None:
    gt = torch.randn(6, 5, 3)
    pred = gt + torch.randn(6, 5, 3) * 0.3
    one = Pi05ActionChunkEvaluator()
    one.add_batch(pred, gt)
    split = Pi05ActionChunkEvaluator()
    for lo, hi in ((0, 1), (1, 4), (4, 6)):
        split.add_batch(pred[lo:hi], gt[lo:hi])
    assert split.get_accuracy_score() == pytest.approx(one.get_accuracy_score())


def test_rmse_without_batches_raises() -> None:
    with pytest.raises(ValueError, match="No batches"):
        Pi05ActionChunkEvaluator().get_accuracy_score()


def test_evaluator_rejects_wrong_rank() -> None:
    evaluator = Pi05ActionChunkEvaluator()
    with pytest.raises(ValueError, match="B, T, dof"):
        evaluator.add_batch(torch.ones(4, 2), torch.ones(1, 4, 2))


def test_evaluator_metadata_is_the_registered_metric() -> None:
    assert Pi05ActionChunkEvaluator().get_metric_metadata() is ACTION_CHUNK_RMSE


def test_rmse_is_an_error_metric() -> None:
    # Lower is better and it cannot be negative.
    assert not ACTION_CHUNK_RMSE.higher_is_better
    assert ACTION_CHUNK_RMSE.range == (0.0, None)


def test_rmse_description_says_normalized_action_space() -> None:
    assert "normalized action space" in ACTION_CHUNK_RMSE.description


@pytest.mark.parametrize(
    "component_cls",
    [
        pi05_model.Pi05PaliGemmaVisionQuantizable,
        pi05_model.Pi05PaliGemmaBackboneQuantizable,
        pi05_model.Pi05ActionExpertQuantizable,
    ],
)
def test_quantizing_without_the_quantization_deps_raises_a_clear_error(
    component_cls: type[AIMETOnnxQuantizableMixin],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # aimet_onnx / onnxsim have no wheels on some platforms; the module still imports
    # there and only quantizing fails.
    monkeypatch.setattr(pi05_model, "QuantSimOnnx", None)
    component = object.__new__(component_cls)
    # Only the attributes make_quant_sim reads before the dependency check.
    vars(component).update(_onnx_bundle=Mock(), _precision=Precision.w8a16)
    with pytest.raises(ImportError, match="aimet_onnx and onnxsim"):
        component.make_quant_sim()
