# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest
import torch

from qai_hub_models.models.templates.place_recognition.place_recognition_evaluator import (
    PlaceRecognitionEvaluator,
)

# Rows: query 0, query 1, then db 0, db 1, db 2 (positions in metres on a line).
# db 0 is 10 m from query 0, db 1 is 10 m from query 1, and db 2 is far from both.
_UTMS = np.array([[0.0, 0.0], [1000.0, 0.0], [10.0, 0.0], [1010.0, 0.0], [5000.0, 0.0]])
_IS_QUERY = np.array([True, True, False, False, False])
# Query 0's nearest descriptor is db 2 (wrong), then db 0 (right); query 1's is db 1.
_DESCRIPTORS = torch.tensor(
    [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.9, 0.1],
        [0.0, 0.95],
        [0.95, 0.0],
    ]
)


def _make_evaluator(**kwargs: object) -> PlaceRecognitionEvaluator:
    evaluator = PlaceRecognitionEvaluator(**kwargs)  # type: ignore[arg-type]
    evaluator.add_batch(_DESCRIPTORS, (_UTMS, _IS_QUERY))
    return evaluator


def test_recall_at_k() -> None:
    evaluator = _make_evaluator(recall_values=(1, 2, 3))
    # Query 1 is correct at K=1; query 0 only once db 0 enters the top-2.
    assert evaluator.get_accuracy_score() == pytest.approx(50.0)
    assert evaluator.formatted_accuracy() == "R@1: 50.0%, R@2: 100.0%, R@3: 100.0%"


def test_accepts_numpy_and_single_samples() -> None:
    evaluator = PlaceRecognitionEvaluator(recall_values=(1,))
    for i in range(len(_IS_QUERY)):
        evaluator.add_batch(_DESCRIPTORS[i].numpy(), (_UTMS[i], bool(_IS_QUERY[i])))
    assert evaluator.get_accuracy_score() == pytest.approx(50.0)


def test_reset_clears_state() -> None:
    evaluator = _make_evaluator()
    evaluator.get_accuracy_score()
    evaluator.reset()
    with pytest.raises(ValueError, match="No descriptors"):
        evaluator.get_accuracy_score()


def test_missing_queries_or_database_raises() -> None:
    evaluator = PlaceRecognitionEvaluator()
    evaluator.add_batch(_DESCRIPTORS[2:], (_UTMS[2:], _IS_QUERY[2:]))
    with pytest.raises(ValueError, match="query and database"):
        evaluator.get_accuracy_score()


def test_mismatched_counts_raise() -> None:
    evaluator = PlaceRecognitionEvaluator()
    with pytest.raises(ValueError, match="counts differ"):
        evaluator.add_batch(_DESCRIPTORS, (_UTMS[:3], _IS_QUERY))


def test_recall_values_must_include_one() -> None:
    with pytest.raises(ValueError, match="must include 1"):
        PlaceRecognitionEvaluator(recall_values=(5, 10))
