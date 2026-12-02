# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from unittest.mock import Mock

import torch

from qai_hub_models.utils.inference import (
    BatchedInferenceJobModel,
    InferenceJobModel,
    unbatch,
)


def test_unbatch_splits_the_batch_into_single_sample_tensors() -> None:
    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    samples = unbatch(tensor)
    assert len(samples) == 3
    for i, sample in enumerate(samples):
        assert isinstance(sample, torch.Tensor)
        assert sample.shape == (1, 4)
        assert torch.equal(sample, tensor[i : i + 1])


def test_batched_model_unbatches_every_input_and_returns_the_result() -> None:
    on_device = Mock(spec=InferenceJobModel)
    on_device.return_value = torch.zeros(2, 5)
    a, b = torch.ones(2, 3), torch.ones(2, 7)

    result = BatchedInferenceJobModel(on_device)(a, b)

    assert result is on_device.return_value
    (a_samples, b_samples) = on_device.call_args.args
    assert [s.shape for s in a_samples] == [(1, 3)] * 2
    assert [s.shape for s in b_samples] == [(1, 7)] * 2
