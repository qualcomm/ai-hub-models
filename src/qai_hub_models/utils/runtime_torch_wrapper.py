# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, cached_property
from typing import Any, Generic, Literal, TypeAlias, TypeVar, cast

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from qai_hub_models.configs.tensor_spec import TensorSpec
from qai_hub_models.protocols import ExecutableModelProtocol
from qai_hub_models.utils.input_spec import InputSpec
from qai_hub_models.utils.transpose_channel import (
    channel_first_to_last_order,
    channel_last_to_first_order,
    transpose_channel_last_to_first_input_specs,
)


@dataclass
class ModelIODetails:
    shape: tuple[int, ...]
    dtype: np.dtype

    @dataclass
    class QDQParams:
        # Quantize: (float / scale) + zero_point
        # Dequantize: (qint - zero_point) * scale
        scale: float
        zero_point: int

    qdq_params: QDQParams | None


ModelIODetailsT = TypeVar("ModelIODetailsT", bound=ModelIODetails)

InferenceOutput: TypeAlias = torch.Tensor | tuple[torch.Tensor, ...]
# Runtime I/O, one entry per model batch, as ONNX Runtime and LiteRT take and return
# it: inputs as {input name: array}, outputs as arrays in output order.
# A torch tensor stays a tensor, on its device, unless a conversion needs numpy.
Array: TypeAlias = NDArray | torch.Tensor
ModelInputs: TypeAlias = Sequence[Mapping[str, Array]]
ModelOutputs: TypeAlias = Sequence[Sequence[Array]]


def as_numpy(value: Array) -> NDArray:
    """A numpy array for `value`; a tensor on another device is copied to the CPU."""
    return value.numpy(force=True) if isinstance(value, torch.Tensor) else value


@cache
def _numpy_dtype(dtype: torch.dtype) -> np.dtype | None:
    """The numpy dtype of a torch dtype, or None if numpy has no equivalent (e.g. bfloat16)."""
    try:
        return torch.empty(0, dtype=dtype).numpy().dtype
    except TypeError:
        return None


@cache
def _torch_dtype(dtype: np.dtype) -> torch.dtype:
    return torch.from_numpy(np.empty(0, dtype=dtype)).dtype


def _dtype_of(value: Array) -> np.dtype | None:
    """The numpy dtype of an array or tensor, or None if numpy has no equivalent."""
    return _numpy_dtype(value.dtype) if isinstance(value, torch.Tensor) else value.dtype


# Below this many elements numpy is faster than torch on a CPU tensor (it shares the
# memory and has less overhead); above it torch's threads win.
_NUMPY_CONVERT_MAX_NUMEL = 1 << 18


def _convert_in_numpy(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "cpu" and tensor.numel() < _NUMPY_CONVERT_MAX_NUMEL


def _large_to_torch(array: np.ndarray) -> Array:
    """Wrap a large array as a tensor (no copy) so a conversion runs on torch's threads."""
    if (
        array.size < _NUMPY_CONVERT_MAX_NUMEL
        or not array.flags.writeable
        or any(stride < 0 for stride in array.strides)
        or array.dtype.kind not in "biuf"
    ):
        return array
    try:
        return torch.from_numpy(array)
    except TypeError:
        return array


def _astype(value: Array, dtype: np.dtype) -> Array:
    if isinstance(value, torch.Tensor):
        return value.to(_torch_dtype(dtype))
    return value.astype(dtype)


def _permute(value: Array, order: list[int]) -> Array:
    if isinstance(value, torch.Tensor):
        return value.permute(order)
    return np.transpose(value, order)


def _quantize(value: Array, qdq: ModelIODetails.QDQParams, dtype: np.dtype) -> Array:
    info = np.iinfo(dtype)
    # In place on a float32 copy: the temporaries of a one-line version cost 4x more.
    scale = np.float32(qdq.scale)
    if isinstance(value, torch.Tensor):
        scaled_t = value.to(torch.float32, copy=True)
        scaled_t.div_(float(scale)).round_().add_(qdq.zero_point)
        return scaled_t.clamp_(info.min, info.max).to(_torch_dtype(dtype))
    scaled = value.astype(np.float32)
    scaled /= scale
    np.rint(scaled, out=scaled)
    scaled += qdq.zero_point
    np.clip(scaled, info.min, info.max, out=scaled)
    return scaled.astype(dtype)


def _dequantize(value: Array, qdq: ModelIODetails.QDQParams) -> Array:
    scale = np.float32(qdq.scale)
    if isinstance(value, torch.Tensor):
        shifted_t = value.to(torch.float32, copy=True)
        return shifted_t.sub_(int(qdq.zero_point)).mul_(float(scale))
    shifted = value.astype(np.float32)
    shifted -= qdq.zero_point
    shifted *= scale
    return shifted


def _join(parts: Sequence[Array]) -> torch.Tensor:
    """Join arrays along dim 0, keeping tensors on their device."""
    if len(parts) == 1:
        part = parts[0]
        return part if isinstance(part, torch.Tensor) else torch.from_numpy(part)
    if all(isinstance(part, torch.Tensor) for part in parts):
        return torch.cat([cast(torch.Tensor, part) for part in parts])
    return torch.from_numpy(np.concatenate([as_numpy(part) for part in parts]))


def concat_samples(samples: Sequence[Sequence[Array]]) -> InferenceOutput:
    """Join per-sample outputs along dim 0; one tensor per output."""
    outputs = [_join([sample[i] for sample in samples]) for i in range(len(samples[0]))]
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


def _split_batch(
    value: torch.Tensor | np.ndarray, batch_size: int
) -> list[torch.Tensor | np.ndarray]:
    """Split [B, ...] into B / batch_size arrays, each [batch_size, ...]."""
    if value.shape[0] % batch_size:
        raise ValueError(
            f"A batch of {value.shape[0]} can't be split into batches of {batch_size}."
        )
    if isinstance(value, np.ndarray):
        return list(np.split(value, value.shape[0] // batch_size))
    return list(torch.split(value, batch_size))


class RuntimeTorchWrapper(ABC, ExecutableModelProtocol, Generic[ModelIODetailsT]):
    """
    A wrapper for an on-device runtime that provides a Torch-like inference interface.

    Implements the __call__() and forward() functions in the same way a pyTorch module would.
    This allows this class to act as drop-in replacement for a pyTorch module of the same model.

    The class will also automatically quantize and dequantize model I/O, to make it easier to
    drop the model into floating point-based pipelines even if model I/O is quantized.

    Inputs are channel-first tensors whose dim 0 is the batch. With `split_batch=True`
    they are split along dim 0 into batches of the model's batch size (see
    `model_batch_size`), each is prepared and run, and the outputs are concatenated
    back along dim 0. By default inputs are sent whole as one model batch.

    Subclasses implement `_run()`, which runs one prepared model batch. Those that can
    run many model batches at once (e.g. one inference job for all of them) override
    `forward()` instead of looping over `_run()`.
    """

    def __init__(
        self,
        inputs: dict[str, ModelIODetailsT],
        outputs: dict[str, ModelIODetailsT],
        quantize_user_input: Sequence[str] | Literal["ALL"] | None = "ALL",
        dequantize_model_output: Sequence[str] | Literal["ALL"] | None = "ALL",
        convert_inputs_to_channel_last: Sequence[str] | None = None,
        convert_outputs_to_channel_first: Sequence[str] | None = None,
        split_batch: bool = False,
        unbatched_inputs: Collection[str] = (),
    ) -> None:
        """
        Parameters
        ----------
        inputs
            Model input names & types.
            **dict entry order match the input declaration order in the model.**

        outputs
            Model output names & types.
            **dict entry order match the output declaration order in the model.**

        quantize_user_input
            If a model input is float and the corresponding model input type is
            quantized, the input will be quantized before it is fed to the model.
            The QDQ params specified in `inputs` will be used for quantization.

            - If Sequence[str]: pre-quantization applies only to the input names defined in the sequence
            - If "ALL": pre-quantization applies to all inputs
            - If None: pre-quantization is SKIPPED for all inputs

        dequantize_model_output
            If an output is quantized, the input will be automatically dequantized for you (when calling __call__ or forward())
            The QDQ params specified in `outputs` will be used for quantization.

            - If Sequence[str]: de-quantization applies only to the output names defined in the sequence
            - If "ALL": de-quantization applies to all outputs
            - If None: de-quantization is SKIPPED for all outputs

        convert_inputs_to_channel_last
            Applies a NCHW -> NHWC conversion to model inputs in this list before feeding them to the model.
            WARNING: The converter isn't smart. If the user passes a NHWC tensor, the
                     conversion will be applied anyway, resulting in a NWCH tensor.

        convert_outputs_to_channel_first
            Applies a NHWC -> NCHW conversion to model outputs in this list before returning them to the user.

        split_batch
            If True, tensor / ndarray inputs of shape [B, ...] are split along dim 0
            into batches of the model's batch size, like a torch module taking a batch,
            and the outputs are concatenated back along dim 0. B must be a multiple of
            the model's batch size. If the model's batch size is variable, inputs are
            sent whole. If False (the default), every input is sent whole as one model
            batch.

        unbatched_inputs
            Names of inputs with no batch dim. Each is sent whole and shared by every
            model batch instead of being split, and its leading dim is not used to find
            the model's batch size. Ignored if `split_batch` is False.

        Raises
        ------
        ValueError
            If `unbatched_inputs` names an input the model doesn't have.
        """
        self.inputs = inputs
        self.outputs = outputs

        self.quantize_user_input: set[str] = set()
        if quantize_user_input is not None:
            if quantize_user_input == "ALL":
                self.quantize_user_input = set(self.inputs.keys())
            else:
                self.quantize_user_input = set(quantize_user_input)

        self.dequantize_model_output: set[str] = set()
        if dequantize_model_output is not None:
            if dequantize_model_output == "ALL":
                self.dequantize_model_output = set(self.outputs.keys())
            else:
                self.dequantize_model_output = set(dequantize_model_output)

        self.input_names: list[str] = list(inputs)
        self.output_names: list[str] = list(outputs)
        self.channel_last_input: list[str] = list(convert_inputs_to_channel_last or [])
        self.channel_last_output: list[str] = list(
            convert_outputs_to_channel_first or []
        )
        self._check_input_names("unbatched_inputs", unbatched_inputs)
        self._split_batch = split_batch
        self._unbatched_inputs = frozenset(unbatched_inputs)

    @property
    def split_batch(self) -> bool:
        return self._split_batch

    @property
    def unbatched_inputs(self) -> frozenset[str]:
        return self._unbatched_inputs

    def get_input_spec(self) -> InputSpec:
        """
        Get the inputs needed to run the model, in the layout callers pass them.

        Shapes are the compiled model's, with inputs it takes channel-last
        reported channel-first. Batch splitting is ignored.

        Returns
        -------
        InputSpec
            Shape and dtype of each input, in input order.
        """
        spec = {
            name: TensorSpec(shape=details.shape, dtype=details.dtype.name)
            for name, details in self.inputs.items()
        }
        return transpose_channel_last_to_first_input_specs(
            spec, self.channel_last_input
        )

    def __call__(
        self, *args: ArrayLike, **kwargs: ArrayLike
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """
        Calls the model with the given args and kwargs.
        Identical behavior (I/O) to calling forward() on a pyTorch Module.

        Parameters
        ----------
        *args
            Ordered model inputs of any type that can be converted to a numpy array.
            Must be in the same order as self.inputs.
        **kwargs
            Keyword model inputs of any type that can be converted to a numpy array.
            Order is not considered.

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, ...]
            Model output in the same order as elements of self.outputs.
            If the model has 1 output, it will be returned as a Tensor. Otherwise this returns a tuple of Tensors.
        """
        return self.forward(*args, **kwargs)

    def forward(
        self, *args: ArrayLike, **kwargs: ArrayLike
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """
        Calls the model with the given args and kwargs.
        Identical behavior (I/O) to calling forward() on a pyTorch Module.

        Parameters
        ----------
        *args
            Ordered model inputs of any type that can be converted to a numpy array.
            Must be in the same order as self.inputs.
        **kwargs
            Keyword model inputs of any type that can be converted to a numpy array.
            Order is not considered.

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, ...]
            Model output in the same order as elements of self.outputs.
            If the model has 1 output, it will be returned as a Tensor. Otherwise this returns a tuple of Tensors.
        """
        batches = self._prepare_model_batches(args, kwargs)
        return self.join_batches([self._run(batch) for batch in batches])

    def _prepare_model_batches(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> list[Mapping[str, Array]]:
        """Split the inputs into model batches and prepare each for the runtime."""
        return [
            self._prepare_inputs(batch)
            for batch in self._to_model_batches(args, kwargs)
        ]

    def _to_model_batches(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> list[dict[str, ArrayLike]]:
        """Name the inputs and split them into batches of the model's batch size."""
        if len(args) > len(self.inputs):
            raise ValueError(
                f"Expected {len(self.inputs)} inputs {list(self.inputs)}, "
                f"got {len(args)}."
            )
        named = kwargs_to_dict(self.inputs.keys(), *args, **kwargs)
        batch_size = self.model_batch_size if self.split_batch else None
        if batch_size is None:
            return [named]
        split: dict[str, list[Any]] = {}
        whole: dict[str, Any] = {}
        for name, value in named.items():
            if name in self.unbatched_inputs:
                whole[name] = value
            else:
                if not isinstance(value, (torch.Tensor, np.ndarray)):
                    value = np.asarray(value)
                split[name] = _split_batch(value, batch_size)
        counts = {len(batches) for batches in split.values()}
        if len(counts) > 1:
            raise ValueError(
                f"Inputs split into inconsistent numbers of model batches: "
                f"{sorted(counts)}."
            )
        num_batches = counts.pop() if counts else 1
        return [
            {**whole, **{name: batches[i] for name, batches in split.items()}}
            for i in range(num_batches)
        ]

    def _check_input_names(self, arg: str, names: Collection[str]) -> None:
        if unknown := set(names) - set(self.inputs):
            raise ValueError(
                f"{arg} names {sorted(unknown)} are not model inputs "
                f"{list(self.inputs)}."
            )

    @cached_property
    def model_batch_size(self) -> int | None:
        """
        The model's batch size: the fixed leading dim shared by its batched inputs.

        Returns
        -------
        int | None
            The batch size, or None if the model takes a variable batch.

        Raises
        ------
        ValueError
            If the batched inputs have different fixed leading dims.
        """
        dims: dict[str, int] = {}
        for name, details in self.inputs.items():
            dim = details.shape[0] if details.shape else None
            # Dynamic dims are recorded as strings, None, 0 or -1.
            if name not in self.unbatched_inputs and isinstance(dim, int) and dim > 0:
                dims[name] = dim
        sizes = set(dims.values())
        if len(sizes) > 1:
            raise ValueError(
                f"The model's batched inputs have different leading dims {dims}, so "
                "its batch size is ambiguous. Pass inputs that have no batch dim in "
                "`unbatched_inputs`, or set `split_batch=False`."
            )
        return sizes.pop() if sizes else None

    @abstractmethod
    def _run(self, inputs: Mapping[str, Array]) -> Sequence[Array]:
        """
        Run the runtime on one model batch that is already prepared.

        Parameters
        ----------
        inputs
            `{input name: array}` in the compiled model's dtypes and layout. A
            value is a tensor if it needed no conversion, so a backend that needs
            numpy converts it with `as_numpy`.

        Returns
        -------
        Sequence[Array]
            The raw outputs, in output order. Tensors are kept on their device.
        """

    def join_batches(self, outputs: ModelOutputs) -> InferenceOutput:
        """
        Convert the raw outputs of each model batch and join them along dim 0.

        Parameters
        ----------
        outputs
            Per model batch, the raw output arrays in output order.

        Returns
        -------
        InferenceOutput
            One tensor per output, or a tuple of them if there are several.
        """
        return concat_samples([self._process_outputs(batch) for batch in outputs])

    def _prepare_inputs(
        self, inputs: Sequence[ArrayLike] | Mapping[str, ArrayLike]
    ) -> Mapping[str, Array]:
        """
        Prepare the input dictionary by:
            * converting each value to a numpy array, unless it is a tensor (which
              is kept as a tensor, and converted in torch, on its device)
            * applying NCHW -> NHWC conversion if the input is in self.channel_last_input
            * casting each value to the associated input type (if applicable)
            * quantizing float values to integers if:
                - qdq parameters are defined in self.inputs
                - self.quantize_user_input contains this input

        Parameters
        ----------
        inputs
            Model inputs
            If this is a sequence, order must match the order of self.inputs.
            If this is a mapping, keys must match those defined by self.inputs, and order is not considered.

        Returns
        -------
        Mapping[str, Array]
            Processed nodel inputs, in order of self.inputs.

        Raises
        ------
        ValueError
            If:
            - "inputs" contains input names that aren't defined by the model.
            - An input's dtype is not compatible with the input dtype defined by the model.
        """
        if isinstance(inputs, Mapping):
            if inputs.keys() != self.inputs.keys():
                raise ValueError(
                    f"Inputs are not compatible with the model. Expected ( {self.inputs.keys()}), but got ({inputs.keys()})"
                )
            inputs = [inputs[iname] for iname in self.inputs]

        prepared_inputs: dict[str, Array] = {}
        for (input_name, input_details), input_val in zip(
            self.inputs.items(), inputs, strict=False
        ):
            if input_name not in self.inputs:
                raise ValueError(
                    f"Unknown input with name {input_name}. Expected inputs: {self.inputs.keys()}"
                )
            input_details = self.inputs[input_name]

            if isinstance(input_val, torch.Tensor):
                input_val = input_val.detach()
                if _convert_in_numpy(input_val) and (
                    input_name in self.channel_last_input
                    or _numpy_dtype(input_val.dtype) != input_details.dtype
                ):
                    input_val = input_val.numpy()
            else:
                input_val = np.asarray(input_val)
                if (
                    input_name in self.channel_last_input
                    or input_val.dtype != input_details.dtype
                ):
                    input_val = _large_to_torch(input_val)

            src_dtype = _dtype_of(input_val)
            assert src_dtype is not None
            if src_dtype != input_details.dtype:
                input_val_is_float = np.issubdtype(src_dtype, np.floating)
                input_val_is_int = not input_val_is_float and np.issubdtype(
                    src_dtype, np.integer
                )
                model_dtype_is_float = np.issubdtype(input_details.dtype, np.floating)
                model_dtype_is_int = np.issubdtype(input_details.dtype, np.integer)

                if (
                    (input_val_is_int and model_dtype_is_int)
                    or (input_val_is_float and model_dtype_is_float)
                    or (
                        input_details.dtype.itemsize >= 4
                        and input_details.qdq_params is None
                    )
                ):
                    # Cast the input to the appropriate type if either:
                    #  - it's the same fundamental type (int / float)
                    #   or
                    #  - the destination type is 32-bit or greater.
                    input_val = _astype(input_val, input_details.dtype)
                elif (
                    self.quantize_user_input
                    and input_name in self.quantize_user_input
                    and input_val_is_float
                    and input_details.qdq_params is not None
                ):
                    # Quantize input if it's a float and the target dtype is quantized with known QDQ params.
                    input_val = _quantize(
                        input_val, input_details.qdq_params, input_details.dtype
                    )
                else:
                    raise ValueError(
                        f"Input {input_name} has incorrect type {src_dtype}. Expected type {input_details.dtype}."
                        + (
                            f" If you expected this input to be quantized for you, {self.__class__.__name__} was unable to extract the quantization parameters."
                            if input_val_is_float
                            and model_dtype_is_int
                            and input_name in self.quantize_user_input
                            and input_details.qdq_params is None
                            else ""
                        )
                    )

            if input_name in self.channel_last_input:
                input_val = _permute(
                    input_val, channel_first_to_last_order(input_val.ndim)
                )

            prepared_inputs[input_name] = input_val

        return prepared_inputs

    def _process_outputs(self, outputs: Sequence[Array]) -> list[Array]:
        """
        Process the output dictionary by:
            * dequantizing integer values to float if:
                - qdq parameters are defined in self.outputs
                - self.dequantize_model_output includes this output
            * converting from NHWC -> NCHW if the output is in self.channel_last_output

        Parameters
        ----------
        outputs
            Model outputs, in order of self.output_names.

        Returns
        -------
        list[Array]
            Processed model outputs, in order of self.output_names. A tensor
            that needs no conversion is returned as is, on its device.

        Raises
        ------
        ValueError
            If "outputs" contains a different number of outputs than defined by the model.
        """
        if len(outputs) != len(self.outputs):
            raise ValueError(
                f"Expected {len(self.outputs)} outputs, but got {len(outputs)} outputs."
            )

        processed_outputs: list[Array] = []
        for output, output_name in zip(outputs, self.output_names, strict=True):
            output_details = self.outputs[output_name]
            qdq = output_details.qdq_params
            dequantize = qdq is not None and output_name in self.dequantize_model_output
            channel_last = output_name in self.channel_last_output
            if isinstance(output, torch.Tensor):
                if not dequantize and not channel_last:
                    processed_outputs.append(output)
                    continue
                output = output.detach()
                if _convert_in_numpy(output):
                    output = output.numpy()
            elif dequantize or channel_last:
                output = _large_to_torch(output)
            if dequantize:
                assert qdq is not None
                output = _dequantize(output, qdq)
            if channel_last:
                output = _permute(output, channel_last_to_first_order(output.ndim))

            processed_outputs.append(output)
        return processed_outputs


T = TypeVar("T")


def kwargs_to_dict(argnames: Iterable[str], *args: T, **kwargs: T) -> dict[str, T]:
    """
    Convert args + kwargs to a key / value dictionary.

    Parameters
    ----------
    argnames
        Argument names, in order. Orderd arguments will be mapped to these names.
    *args
        Ordered arguments
    **kwargs
        Keyword arguments

    Returns
    -------
    dict[str, T]
        Ordered key / value dictionary, in order of "argnames"

    Raises
    ------
    ValueError
        if an input is passed twice or an argname is missing.
    """
    input_dict: dict[str, T] = {}
    for idx, input_name in enumerate(argnames):
        if len(args) > idx:
            input_val = args[idx]
            if input_name in kwargs:
                raise ValueError(
                    f"Cannot pass input {input_name} twice (as a positional arg and a keyword arg)."
                )
        elif input_name in kwargs:
            input_val = kwargs[input_name]
        else:
            raise ValueError(f"Missing input {input_name}")
        input_dict[input_name] = input_val
    return input_dict
