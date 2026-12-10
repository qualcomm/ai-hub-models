# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from qai_hub_models.utils.input_spec import (
    InputSpec,
    TensorSpec,
    get_batch_size,
    get_unbatched_inputs,
)
from qai_hub_models.utils.transpose_channel import (
    transpose_channel_last_to_first_input_specs,
)


def _spec(**shapes: tuple[int, ...]) -> InputSpec:
    return {name: TensorSpec(shape=s, dtype="float32") for name, s in shapes.items()}


def test_tensor_spec_has_a_batch_dim_by_default() -> None:
    assert TensorSpec(shape=(1, 3), dtype="float32").has_batch_dim


def test_has_batch_dim_roundtrips_through_the_proto() -> None:
    spec = TensorSpec(shape=(4, 3), dtype="int32", has_batch_dim=False)

    proto = spec.to_proto("tokens")

    assert proto.HasField("has_batch_dim")
    assert not proto.has_batch_dim
    assert not TensorSpec.from_proto(proto).has_batch_dim


def test_a_default_has_batch_dim_is_left_out_of_the_proto() -> None:
    proto = TensorSpec(shape=(1, 3), dtype="float32").to_proto("x")

    assert not proto.HasField("has_batch_dim")
    assert TensorSpec.from_proto(proto).has_batch_dim


def test_has_batch_dim_survives_a_copy() -> None:
    spec = TensorSpec(shape=(4, 3), dtype="int32", has_batch_dim=False)

    assert not spec.model_copy(update={"shape": (3, 4)}).has_batch_dim


def test_has_batch_dim_survives_channel_reordering() -> None:
    spec = {
        "a": TensorSpec(shape=(1, 8, 8, 3), dtype="float32", has_batch_dim=False),
    }

    out = transpose_channel_last_to_first_input_specs(spec, ["a"])

    assert out["a"].shape == (1, 3, 8, 8)
    assert not out["a"].has_batch_dim


def test_get_unbatched_inputs() -> None:
    spec = _spec(a=(1, 3), b=(80, 77))
    spec["b"] = spec["b"].model_copy(update={"has_batch_dim": False})

    assert get_unbatched_inputs(spec) == ["b"]


def test_get_unbatched_inputs_is_empty_by_default() -> None:
    assert get_unbatched_inputs(_spec(a=(1, 3), b=(1, 7))) == []


def test_get_batch_size_ignores_unbatched_inputs() -> None:
    spec = _spec(a=(2, 3), b=(80, 77))
    spec["b"] = spec["b"].model_copy(update={"has_batch_dim": False})

    assert get_batch_size(spec) == 2


def test_get_batch_size_is_unknown_when_no_input_has_a_batch_dim() -> None:
    spec = _spec(a=(80, 77))
    spec["a"] = spec["a"].model_copy(update={"has_batch_dim": False})

    assert get_batch_size(spec) is None


def test_get_batch_size_still_detects_mismatched_batch_dims() -> None:
    assert get_batch_size(_spec(a=(1, 3), b=(4, 7))) is None
