# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BOOL_SENSITIVE_OPS: frozenset[str] = frozenset(
    {
        "Slice",
        "Gather",
        "GatherElements",
        "GatherND",
        "Concat",
        "Pad",
        "Reshape",
        "Transpose",
        "Expand",
        "Split",
        "Squeeze",
        "Unsqueeze",
        "Tile",
        "ScatterND",
    }
)
DEFAULT_MAX_HTP_RANK = 4
FP16_MAX = 65504.0


class HTPLintSeverity(str, Enum):
    """Severity of a static Hexagon HTP compatibility finding."""

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class HTPLintIssue:
    """Single static Hexagon HTP compatibility issue found in an ONNX graph."""

    check: str
    severity: HTPLintSeverity
    op_type: str
    node_name: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class HTPLintReport:
    """Result of running static Hexagon HTP pre-flight lint on an ONNX model."""

    issues: list[HTPLintIssue]
    num_nodes: int
    rank_violations_by_op: dict[str, int]
    bool_data_ops: dict[str, int]
    fp16_const_overflow_by_op: dict[str, int]
    decomposed_layernorm_count: int

    @property
    def errors(self) -> list[HTPLintIssue]:
        return [i for i in self.issues if i.severity is HTPLintSeverity.ERROR]

    @property
    def warnings(self) -> list[HTPLintIssue]:
        return [i for i in self.issues if i.severity is HTPLintSeverity.WARNING]

    @property
    def ok(self) -> bool:
        """True when no blocking HTP errors were detected (warnings allowed)."""
        return len(self.errors) == 0


def _collect_small_constants(
    graph: onnx.GraphProto, max_elements: int = 16
) -> dict[str, np.ndarray[Any, Any]]:
    """Extract small inline initializers and Constant nodes without touching external data."""
    small: dict[str, np.ndarray[Any, Any]] = {}
    for init in graph.initializer:
        if (
            init.data_location != TensorProto.EXTERNAL
            and int(np.prod(init.dims)) <= max_elements
        ):
            small[init.name] = numpy_helper.to_array(init)
    for node in graph.node:
        if (
            node.op_type == "Constant"
            and node.attribute
            and node.attribute[0].type == onnx.AttributeProto.TENSOR
        ):
            arr = numpy_helper.to_array(node.attribute[0].t)
            if arr.size <= max_elements:
                small[node.output[0]] = arr
    return small


def lint_onnx_for_htp(
    model_or_path: onnx.ModelProto | str | Path,
    max_rank: int = DEFAULT_MAX_HTP_RANK,
    max_issues_per_op: int = 3,
) -> HTPLintReport:
    """Run local CPU-side pre-flight checks on an ONNX graph targeting Hexagon HTP.

    Catches common QNN HTP compile and FP16 execution failures before submitting
    an AI Hub Workbench compile job:

    * ``rank`` (error): Tensors with rank > ``max_rank`` (default 4).
    * ``bool-data`` (error): Data-movement ops (Slice, Gather, Concat, Reshape,
      etc.) receiving ``BOOL`` tensors, which lack a ``BOOL_8`` HTP kernel.
    * ``fp16-range`` (error): Small float constants with finite ``|value| > 65504``
      (e.g. ``+-1e10`` attention/clamp masks) that saturate to ``+-inf`` in FP16.
    * ``fp16-layernorm`` (warning): Exporter-decomposed LayerNorm
      ``mean((x - mean(x)) ** 2)`` squaring unscaled activations, which can
      overflow FP16 on large residual streams (fixable via
      :func:`rewrite_decomposed_layernorm_fp16_safe`).

    Parameters
    ----------
    model_or_path
        Loaded :class:`onnx.ModelProto` or path to an ``.onnx`` file. External
        weight files are not loaded when a path is passed.
    max_rank
        Maximum tensor rank allowed on HTP (default 4).
    max_issues_per_op
        Maximum per-op issue entries recorded for each error check.

    Returns
    -------
    HTPLintReport
        Structured report containing errors, warnings, and per-op counts.
    """
    model = (
        model_or_path
        if isinstance(model_or_path, onnx.ModelProto)
        else onnx.load(str(model_or_path), load_external_data=False)
    )
    inferred = onnx.shape_inference.infer_shapes(model)
    graph = inferred.graph

    tensor_info: dict[str, tuple[int, int | None]] = {}
    for value in list(graph.value_info) + list(graph.input) + list(graph.output):
        ttype = value.type.tensor_type
        rank = len(ttype.shape.dim) if ttype.HasField("shape") else None
        tensor_info[value.name] = (ttype.elem_type, rank)
    for init in graph.initializer:
        tensor_info[init.name] = (init.data_type, len(init.dims))
    init_names = {init.name for init in graph.initializer}

    small = _collect_small_constants(graph)
    producers: dict[str, onnx.NodeProto] = {
        out: node for node in graph.node for out in node.output
    }

    issues: list[HTPLintIssue] = []
    rank_ops: Counter[str] = Counter()
    bool_ops: Counter[str] = Counter()
    fp16_ops: Counter[str] = Counter()

    for node in graph.node:
        if node.op_type not in ("Cast", "Constant"):
            for inp in node.input:
                src = inp
                if (
                    inp not in small
                    and inp in producers
                    and producers[inp].op_type == "Cast"
                ):
                    src = producers[inp].input[0]
                arr = small.get(src)
                if arr is None or not np.issubdtype(arr.dtype, np.floating):
                    continue
                finite = arr[np.isfinite(arr)]
                if finite.size and float(np.abs(finite).max()) > FP16_MAX:
                    max_val = float(np.abs(finite).max())
                    fp16_ops[node.op_type] += 1
                    if fp16_ops[node.op_type] <= max_issues_per_op:
                        issues.append(
                            HTPLintIssue(
                                check="fp16-range",
                                severity=HTPLintSeverity.ERROR,
                                op_type=node.op_type,
                                node_name=node.name,
                                message=(
                                    f"Constant magnitude {max_val:.3g} exceeds FP16 max "
                                    f"({FP16_MAX:g}) and saturates to +-inf on FP16 HTP."
                                ),
                                detail={"max_abs_value": max_val},
                            )
                        )
                    break

        active_tensors = [
            t for t in list(node.input) + list(node.output) if t and t not in init_names
        ]
        high_ranks = [
            r
            for t in active_tensors
            if (r := tensor_info.get(t, (0, None))[1]) is not None and r > max_rank
        ]
        if high_ranks:
            worst = max(high_ranks)
            rank_ops[node.op_type] += 1
            if rank_ops[node.op_type] <= max_issues_per_op:
                issues.append(
                    HTPLintIssue(
                        check="rank",
                        severity=HTPLintSeverity.ERROR,
                        op_type=node.op_type,
                        node_name=node.name,
                        message=(
                            f"Op {node.op_type} uses rank-{worst} tensor "
                            f"(HTP limit is rank <= {max_rank})."
                        ),
                        detail={"max_rank": worst},
                    )
                )

        if node.op_type in BOOL_SENSITIVE_OPS and node.input:
            dtype = tensor_info.get(node.input[0], (0, None))[0]
            if dtype == TensorProto.BOOL:
                bool_ops[node.op_type] += 1
                if bool_ops[node.op_type] <= max_issues_per_op:
                    issues.append(
                        HTPLintIssue(
                            check="bool-data",
                            severity=HTPLintSeverity.ERROR,
                            op_type=node.op_type,
                            node_name=node.name,
                            message=(
                                f"Op {node.op_type} receives BOOL tensor; cast mask to "
                                "int32 or float32 for Hexagon HTP compatibility."
                            ),
                        )
                    )

    naive_ln_count = 0
    for node in graph.node:
        if node.op_type != "Pow" or len(node.input) < 2:
            continue
        exp = small.get(node.input[1])
        sub = producers.get(node.input[0])
        if (
            exp is not None
            and exp.size > 0
            and float(exp.reshape(-1)[0]) == 2.0
            and sub is not None
            and sub.op_type == "Sub"
            and len(sub.input) > 1
        ):
            mean = producers.get(sub.input[1])
            if mean is not None and mean.op_type == "ReduceMean":
                naive_ln_count += 1

    if naive_ln_count:
        issues.append(
            HTPLintIssue(
                check="fp16-layernorm",
                severity=HTPLintSeverity.WARNING,
                op_type="Pow",
                node_name="",
                message=(
                    f"Found {naive_ln_count} decomposed LayerNorm pattern(s) squaring "
                    "unscaled activations (d**2 overflows FP16 once |d| > ~256). "
                    "Consider rewrite_decomposed_layernorm_fp16_safe()."
                ),
                detail={"count": naive_ln_count},
            )
        )

    return HTPLintReport(
        issues=issues,
        num_nodes=len(graph.node),
        rank_violations_by_op=dict(rank_ops),
        bool_data_ops=dict(bool_ops),
        fp16_const_overflow_by_op=dict(fp16_ops),
        decomposed_layernorm_count=naive_ln_count,
    )


def _axes_attr(node: onnx.NodeProto) -> list[int] | None:
    for attr in node.attribute:
        if attr.name == "axes":
            return [int(v) for v in helper.get_attribute_value(attr)]
    return None


def rewrite_decomposed_layernorm_fp16_safe(
    model: onnx.ModelProto,
    min_scale: float = 1.0e-4,
) -> int:
    """Rewrite decomposed LayerNorm subgraphs in place so intermediates stay inside FP16.

    Replaces::

        d = x - mean(x)
        y = d / sqrt(mean(d ** 2) + eps)

    with the algebraically equivalent scaled form::

        s = max(max(|d|), min_scale)
        u = d / s
        y = u / sqrt(mean(u ** 2) + (sqrt(eps) / s) ** 2)

    Keeping ``|u| <= 1`` prevents ``d ** 2`` from saturating FP16 (max 65504)
    on large transformer/conformer residual streams without ever forming ``s ** 2``.

    Parameters
    ----------
    model
        ONNX model (opset 13-17 with ReduceMean ``axes`` attribute) modified in place.
    min_scale
        Lower clamp on per-row max-abs scale ``s`` to prevent division by zero.

    Returns
    -------
    int
        Number of decomposed LayerNorm subgraphs rewritten.
    """
    graph = model.graph
    producers: dict[str, onnx.NodeProto] = {
        out: node for node in graph.node for out in node.output
    }
    small = _collect_small_constants(graph, max_elements=1)
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)

    insertions: dict[int, list[onnx.NodeProto]] = {}
    dead_ids: set[int] = set()
    rewritten = 0

    for idx, div in enumerate(graph.node):
        if div.op_type != "Div" or len(div.input) != 2:
            continue
        sqrt = producers.get(div.input[1])
        if sqrt is None or sqrt.op_type != "Sqrt":
            continue
        add = producers.get(sqrt.input[0])
        if add is None or add.op_type != "Add" or len(add.input) != 2:
            continue
        mean2, eps_name = producers.get(add.input[0]), add.input[1]
        if mean2 is None or mean2.op_type != "ReduceMean":
            mean2, eps_name = producers.get(add.input[1]), add.input[0]
        if mean2 is None or mean2.op_type != "ReduceMean":
            continue
        axes = _axes_attr(mean2)
        if axes is None:
            continue
        eps_arr = small.get(eps_name)
        if eps_arr is None or eps_arr.size != 1:
            continue
        eps_val = float(eps_arr.reshape(-1)[0])
        if eps_val < 0:
            continue
        pow_node = producers.get(mean2.input[0])
        if pow_node is None or pow_node.op_type != "Pow" or len(pow_node.input) != 2:
            continue
        exp_arr = small.get(pow_node.input[1])
        if exp_arr is None or float(exp_arr.reshape(-1)[0]) != 2.0:
            continue
        diff_name = pow_node.input[0]
        if diff_name != div.input[0]:
            continue
        sub = producers.get(diff_name)
        if sub is None or sub.op_type != "Sub" or len(sub.input) != 2:
            continue
        mean1 = producers.get(sub.input[1])
        if mean1 is None or mean1.op_type != "ReduceMean":
            continue

        # Only prune intermediate nodes exclusively consumed by this LayerNorm chain.
        chain = [pow_node, mean2, add, sqrt]
        if any(len(consumers.get(n.output[0], [])) != 1 for n in chain):
            continue

        pfx = f"htp_fp16safe_ln_{rewritten}"
        min_s_name = f"{pfx}_min_s"
        sqrt_eps_name = f"{pfx}_sqrt_eps"
        graph.initializer.append(
            numpy_helper.from_array(np.array(min_scale, dtype=np.float32), min_s_name)
        )
        graph.initializer.append(
            numpy_helper.from_array(
                np.array(np.sqrt(eps_val), dtype=np.float32), sqrt_eps_name
            )
        )
        new_nodes = [
            helper.make_node("Abs", [diff_name], [f"{pfx}_abs"], name=f"{pfx}_Abs"),
            helper.make_node(
                "ReduceMax",
                [f"{pfx}_abs"],
                [f"{pfx}_max"],
                axes=axes,
                keepdims=1,
                name=f"{pfx}_ReduceMax",
            ),
            helper.make_node(
                "Max", [f"{pfx}_max", min_s_name], [f"{pfx}_s"], name=f"{pfx}_Max"
            ),
            helper.make_node(
                "Div", [diff_name, f"{pfx}_s"], [f"{pfx}_u"], name=f"{pfx}_DivU"
            ),
            helper.make_node(
                "Mul", [f"{pfx}_u", f"{pfx}_u"], [f"{pfx}_u2"], name=f"{pfx}_MulU2"
            ),
            helper.make_node(
                "ReduceMean",
                [f"{pfx}_u2"],
                [f"{pfx}_var"],
                axes=axes,
                keepdims=1,
                name=f"{pfx}_ReduceMean",
            ),
            helper.make_node(
                "Div", [sqrt_eps_name, f"{pfx}_s"], [f"{pfx}_es"], name=f"{pfx}_DivEps"
            ),
            helper.make_node(
                "Mul", [f"{pfx}_es", f"{pfx}_es"], [f"{pfx}_es2"], name=f"{pfx}_MulEps2"
            ),
            helper.make_node(
                "Add",
                [f"{pfx}_var", f"{pfx}_es2"],
                [f"{pfx}_ve"],
                name=f"{pfx}_AddEps",
            ),
            helper.make_node("Sqrt", [f"{pfx}_ve"], [f"{pfx}_std"], name=f"{pfx}_Sqrt"),
            helper.make_node(
                "Div", [f"{pfx}_u", f"{pfx}_std"], [div.output[0]], name=f"{pfx}_DivOut"
            ),
        ]
        insertions[idx] = new_nodes
        for dead_node in [*chain, div]:
            dead_ids.add(id(dead_node))
        rewritten += 1

    if rewritten:
        rebuilt: list[onnx.NodeProto] = []
        for idx, node in enumerate(graph.node):
            if idx in insertions:
                rebuilt.extend(insertions[idx])
            if id(node) not in dead_ids:
                rebuilt.append(node)
        del graph.node[:]
        graph.node.extend(rebuilt)
    return rewritten
