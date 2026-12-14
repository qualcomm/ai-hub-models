# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from unittest.mock import Mock, patch

import numpy as np
import qai_hub as hub
import torch
from qai_hub.public_rest_api import TensorSpec as HubTensorSpec

from qai_hub_models.utils.inference import (
    AsyncInferenceJobResult,
    AsyncInferenceJobTorchWrapper,
    InferenceJobTorchWrapper,
)


def _hub_model(
    inputs: Mapping[str, tuple[int, ...]],
    outputs: tuple[str, ...] = ("out",),
    compile_options: str | None = None,
    input_dtype: str = "float32",
) -> Mock:
    """A Hub model with real I/O specs, optionally produced by a compile job."""
    model = Mock()
    model.model_type = hub.SourceModelType.TFLITE
    model.input_spec = {
        None: [HubTensorSpec(n, input_dtype, s) for n, s in inputs.items()]
    }
    model.output_spec = {None: [HubTensorSpec(n, "float32", (1,)) for n in outputs]}
    if compile_options is None:
        model.get_producer.return_value = None
    else:
        compile_job = Mock(spec=hub.CompileJob)
        compile_job.options = compile_options
        compile_job.model = Mock(model_type=hub.SourceModelType.TORCHSCRIPT)
        model.get_producer.return_value = compile_job
    return model


@contextmanager
def _patched_hub() -> Iterator[Mock]:
    """Stub out Hub uploads and jobs; yields the `upload_dataset` mock."""
    with (
        patch.object(hub, "upload_dataset") as upload,
        patch.object(
            hub, "submit_inference_job", return_value=Mock(spec=hub.InferenceJob)
        ),
        patch.object(AsyncInferenceJobResult, "wait", return_value=torch.zeros(1)),
    ):
        yield upload


def _outputs_of_job(
    model: InferenceJobTorchWrapper, outputs: dict[str, list[np.ndarray]]
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Submit to `model` with a Hub job that produces `outputs`, and wait for it."""
    job = Mock(spec=hub.InferenceJob)
    job.wait.return_value.success = True
    job.get_output_dataset.return_value.download.return_value = outputs
    with patch.object(hub, "submit_inference_job", return_value=job):
        return model.submit_dataset(Mock(spec=hub.Dataset)).wait()


def test_names_and_channel_order_come_from_the_model() -> None:
    model = _hub_model(
        {"a": (1, 4, 5, 3), "b": (1, 7)},
        outputs=("x", "y"),
        compile_options="--force_channel_last_input a --force_channel_last_output x",
    )

    job_model = InferenceJobTorchWrapper(model, Mock())

    assert job_model.channel_last_input == ["a"]
    assert job_model.channel_last_output == ["x"]
    # Channel-last inputs are reported in the channel-first layout callers use.
    assert job_model.get_input_spec()["a"].shape == (1, 3, 4, 5)


def test_a_batch_is_uploaded_as_one_dataset_of_single_samples() -> None:
    model = InferenceJobTorchWrapper(_hub_model({"a": (1, 3), "b": (1, 7)}), Mock())
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    with _patched_hub() as upload:
        model(a, torch.ones(2, 7))

    upload.assert_called_once()
    entries = upload.call_args.args[0]
    assert [s.shape for s in entries["a"]] == [(1, 3)] * 2
    assert [s.shape for s in entries["b"]] == [(1, 7)] * 2
    np.testing.assert_array_equal(entries["a"][1], a[1:].numpy())


def test_samples_are_split_before_the_channel_last_conversion() -> None:
    model = InferenceJobTorchWrapper(
        _hub_model({"a": (1, 4, 5, 2)}, compile_options="--force_channel_last_input a"),
        Mock(),
    )
    a = torch.rand(3, 2, 4, 5)

    with _patched_hub() as upload:
        model(a)

    entries = upload.call_args.args[0]["a"]
    assert [s.shape for s in entries] == [(1, 4, 5, 2)] * 3
    np.testing.assert_array_equal(entries[2][0], a[2].permute(1, 2, 0).numpy())


def test_float_inputs_to_a_quantized_model_are_left_for_the_job_to_quantize() -> None:
    model = InferenceJobTorchWrapper(
        _hub_model({"a": (1, 3)}, input_dtype="uint8"), Mock()
    )

    with _patched_hub() as upload:
        model(torch.rand(2, 3))

    assert upload.call_args.args[0]["a"][0].dtype == np.float32


def test_unbatched_inputs_are_sent_whole() -> None:
    model = InferenceJobTorchWrapper(
        _hub_model({"a": (1, 3), "tokens": (80, 77)}),
        Mock(),
        unbatched_inputs=["tokens"],
    )

    with _patched_hub() as upload:
        model(torch.ones(2, 3), torch.ones(80, 77))

    entries = upload.call_args.args[0]
    assert len(entries["a"]) == 2
    assert [s.shape for s in entries["tokens"]] == [(80, 77)] * 2


def test_async_model_returns_the_pending_job_and_sync_model_waits() -> None:
    inputs = {"a": (1, 3)}

    with _patched_hub():
        pending = AsyncInferenceJobTorchWrapper(_hub_model(inputs), Mock())(
            torch.ones(1, 3)
        )
        done = InferenceJobTorchWrapper(_hub_model(inputs), Mock())(torch.ones(1, 3))

    assert isinstance(pending, AsyncInferenceJobResult)
    assert isinstance(done, torch.Tensor)


def test_a_cached_hub_dataset_is_submitted_as_given() -> None:
    model = AsyncInferenceJobTorchWrapper(_hub_model({"a": (1, 3)}), Mock())
    dataset = Mock(spec=hub.Dataset)

    with (
        _patched_hub() as upload,
        patch.object(
            hub, "submit_inference_job", return_value=Mock(spec=hub.InferenceJob)
        ) as submit,
    ):
        model.submit_dataset(dataset)

    upload.assert_not_called()
    assert submit.call_args.kwargs["inputs"] is dataset


def test_job_outputs_are_made_channel_first_and_joined_along_dim_0() -> None:
    model = InferenceJobTorchWrapper(
        _hub_model({"a": (1, 3)}, compile_options="--force_channel_last_output out"),
        Mock(),
    )
    out = _outputs_of_job(
        model, {"out": [np.full((1, 4, 5, 2), i, dtype=np.float32) for i in range(3)]}
    )

    assert isinstance(out, torch.Tensor)
    assert tuple(out.shape) == (3, 2, 4, 5)
    assert out[:, 0, 0, 0].tolist() == [0, 1, 2]


def test_job_outputs_follow_the_model_output_order() -> None:
    model = InferenceJobTorchWrapper(
        _hub_model({"a": (1, 3)}, outputs=("y", "x")), Mock()
    )
    out = _outputs_of_job(
        model,
        {
            "x": [np.zeros((1, 2), dtype=np.float32)] * 2,
            "y": [np.zeros((1, 3), dtype=np.float32)] * 2,
        },
    )

    assert isinstance(out, tuple)
    assert [tuple(t.shape) for t in out] == [(2, 3), (2, 2)]
