# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from unittest.mock import Mock

import torch

from qai_hub_models.utils.inference import InferenceJobModel, compiled_graph_input_names
from qai_hub_models.utils.precompiled_qnn_onnx import PrecompiledQnnOnnxModel


def test_graph_inputs_are_preferred_over_requested_input_names() -> None:
    compiled_model = Mock(spec=PrecompiledQnnOnnxModel)
    compiled_model.input_names = ["a", "b", "c"]
    compiled_model.graph_input_names = ["a", "b"]
    assert compiled_graph_input_names(compiled_model) == ["a", "b"]


def test_input_names_are_used_when_the_graph_inputs_are_not_reported() -> None:
    hub_model = Mock(spec=InferenceJobModel)
    hub_model.input_names = ["x", "y"]
    assert compiled_graph_input_names(hub_model) == ["x", "y"]


def test_eager_models_report_no_graph_inputs() -> None:
    module = torch.nn.Linear(2, 2)
    module.input_names = ["x"]  # type: ignore[assignment]
    assert compiled_graph_input_names(module) is None
