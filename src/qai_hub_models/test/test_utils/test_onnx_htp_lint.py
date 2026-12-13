# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from qai_hub_models.utils.onnx.htp_lint import (
    HTPLintSeverity,
    lint_onnx_for_htp,
    rewrite_decomposed_layernorm_fp16_safe,
)


def _make_clean_4d_model() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])
    scale = numpy_helper.from_array(np.array(0.5, dtype=np.float32), "scale")
    node = helper.make_node("Mul", ["x", "scale"], ["y"], name="mul_0")
    graph = helper.make_graph([node], "clean_4d", [x], [y], initializer=[scale])
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )


def _make_decomposed_layernorm_model() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8])
    two = numpy_helper.from_array(np.array(2.0, dtype=np.float32), "two")
    eps = numpy_helper.from_array(np.array(1e-5, dtype=np.float32), "eps")
    nodes = [
        helper.make_node(
            "ReduceMean", ["x"], ["mean"], axes=[-1], keepdims=1, name="ln_mean"
        ),
        helper.make_node("Sub", ["x", "mean"], ["diff"], name="ln_sub"),
        helper.make_node("Pow", ["diff", "two"], ["sq"], name="ln_pow"),
        helper.make_node(
            "ReduceMean", ["sq"], ["var"], axes=[-1], keepdims=1, name="ln_var"
        ),
        helper.make_node("Add", ["var", "eps"], ["var_eps"], name="ln_add"),
        helper.make_node("Sqrt", ["var_eps"], ["std"], name="ln_sqrt"),
        helper.make_node("Div", ["diff", "std"], ["y"], name="ln_div"),
    ]
    graph = helper.make_graph(nodes, "decomposed_ln", [x], [y], initializer=[two, eps])
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )


def test_clean_4d_model_passes_from_proto_and_path(tmp_path: Path) -> None:
    model = _make_clean_4d_model()
    onnx.checker.check_model(model)

    rep_proto = lint_onnx_for_htp(model)
    assert rep_proto.ok
    assert rep_proto.errors == []
    assert rep_proto.warnings == []
    assert rep_proto.num_nodes == 1

    model_path = tmp_path / "clean.onnx"
    onnx.save(model, str(model_path))
    rep_path = lint_onnx_for_htp(model_path)
    assert rep_path.ok
    assert rep_path.num_nodes == 1


def test_detects_rank_gt_4() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 3, 4, 5])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 3, 4, 5])
    node = helper.make_node("Relu", ["x"], ["y"], name="relu_5d")
    graph = helper.make_graph([node], "rank5", [x], [y])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )

    rep = lint_onnx_for_htp(model)
    assert not rep.ok
    assert rep.rank_violations_by_op == {"Relu": 1}
    assert any(
        i.check == "rank" and i.severity is HTPLintSeverity.ERROR for i in rep.errors
    )


def test_detects_bool_data_movement_op() -> None:
    mask = helper.make_tensor_value_info("mask", TensorProto.BOOL, [1, 4, 8])
    out = helper.make_tensor_value_info("out", TensorProto.BOOL, [1, 8, 4])
    node = helper.make_node(
        "Transpose", ["mask"], ["out"], perm=[0, 2, 1], name="tr_bool"
    )
    graph = helper.make_graph([node], "bool_transpose", [mask], [out])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )

    rep = lint_onnx_for_htp(model)
    assert not rep.ok
    assert rep.bool_data_ops == {"Transpose": 1}
    assert any(i.check == "bool-data" for i in rep.errors)


def test_detects_fp16_constant_overflow() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    big = numpy_helper.from_array(np.array(-1e10, dtype=np.float32), "big")
    node = helper.make_node("Add", ["x", "big"], ["y"], name="add_big")
    graph = helper.make_graph([node], "fp16_const", [x], [y], initializer=[big])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )

    rep = lint_onnx_for_htp(model)
    assert not rep.ok
    assert rep.fp16_const_overflow_by_op == {"Add": 1}
    assert any(i.check == "fp16-range" for i in rep.errors)


def test_detects_and_rewrites_decomposed_layernorm_fp16_safe(tmp_path: Path) -> None:
    orig = _make_decomposed_layernorm_model()
    rep_before = lint_onnx_for_htp(orig)
    assert rep_before.ok  # warning only, does not block
    assert rep_before.decomposed_layernorm_count == 1
    assert any(w.check == "fp16-layernorm" for w in rep_before.warnings)

    patched = onnx.ModelProto()
    patched.CopyFrom(orig)
    n_rewritten = rewrite_decomposed_layernorm_fp16_safe(patched)
    assert n_rewritten == 1
    onnx.checker.check_model(patched)

    rep_after = lint_onnx_for_htp(patched)
    assert rep_after.ok
    assert rep_after.decomposed_layernorm_count == 0
    assert rep_after.warnings == []

    # Verify numerical parity on large activations (|x| ~ 45,000 where naive d**2 overflows FP16)
    orig_path = tmp_path / "orig.onnx"
    patched_path = tmp_path / "patched.onnx"
    onnx.save(orig, str(orig_path))
    onnx.save(patched, str(patched_path))

    rng = np.random.default_rng(0)
    x_large = (rng.standard_normal((1, 4, 8)).astype(np.float32)) * 15000.0
    ref_out = ort.InferenceSession(
        str(orig_path), providers=["CPUExecutionProvider"]
    ).run(None, {"x": x_large})[0]
    safe_out = ort.InferenceSession(
        str(patched_path), providers=["CPUExecutionProvider"]
    ).run(None, {"x": x_large})[0]
    assert np.all(np.isfinite(safe_out))
    assert float(np.max(np.abs(ref_out - safe_out))) < 1e-4
