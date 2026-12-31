# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Self

import torch
from qai_hub.client import Device
from transformers import ElectraForPreTraining, ElectraTokenizer

from qai_hub_models import Precision, TargetRuntime
from qai_hub_models.datasets.wikitext import ElectraWikiTextMasked
from qai_hub_models.models.electra_bert_base_discrim_google.evaluator import (
    ElectraDiscriminatorEvaluator,
)
from qai_hub_models.models.templates.bert_hf.model import BertModelBase
from qai_hub_models.models.templates.bert_hf.model_patches import (
    patch_get_extended_attention_mask,
)
from qai_hub_models.utils.base_dataset import BaseDataset
from qai_hub_models.utils.base_evaluator import BaseEvaluator
from qai_hub_models.utils.input_spec import InputSpec, IoType, OutputSpec, TensorSpec

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 1
WEIGHTS_NAME = "google/electra-base-discriminator"


class ElectraBertBaseDiscrimGoogle(BertModelBase):
    """Exportable HuggingFace ElectraBertBaseDiscrimGoogle Model"""

    def __init__(self, model: torch.nn.Module, tokenizer: Any) -> None:
        super().__init__(model, tokenizer)

    @staticmethod
    def default_weights() -> str:
        return WEIGHTS_NAME

    @classmethod
    def from_pretrained(cls, weights: str = WEIGHTS_NAME) -> Self:
        """Load HuggingFace Bert Model for Embeddings."""
        model = ElectraForPreTraining.from_pretrained(weights)
        tokenizer = ElectraTokenizer.from_pretrained(weights)
        model.electra.get_extended_attention_mask = patch_get_extended_attention_mask
        return cls(model, tokenizer)

    def get_evaluator(self) -> BaseEvaluator:
        return ElectraDiscriminatorEvaluator()

    @classmethod
    def get_eval_dataset_classes(cls) -> list[type[BaseDataset]]:
        return [ElectraWikiTextMasked]

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        return ElectraWikiTextMasked

    def forward(
        self,
        input_tokens: torch.Tensor,
        attention_masks: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        input_tokens
            Input token IDs with shape [batch_size, seq_len]
        attention_masks
            Attention masks with shape [batch_size, seq_len]

        Returns
        -------
        predictions : torch.Tensor
            Binary predictions for every token position, shape [batch_size, seq_len].
            Values: 1 = fake/replaced, 0 = real.
        """
        logits = self.model(input_tokens, attention_mask=attention_masks).logits
        return (logits > 0).float()

    @classmethod
    def get_dataset_class(cls, tokenizer_name: str) -> type:
        return ElectraWikiTextMasked

    def get_input_spec(
        self,
        batch_size: int = 1,
        sample_length: int = 384,
    ) -> InputSpec:
        return {
            "input_tokens": TensorSpec(
                shape=(batch_size, sample_length),
                dtype="int32",
                io_type=IoType.TENSOR,
            ),
            "attention_masks": TensorSpec(
                shape=(batch_size, sample_length),
                dtype="float32",
                io_type=IoType.TENSOR,
            ),
        }

    def get_output_spec(self) -> OutputSpec:
        return {
            "predictions": TensorSpec(),
        }

    def get_hub_compile_options(
        self,
        target_runtime: TargetRuntime,
        precision: Precision,
        other_compile_options: str = "",
        device: Device | None = None,
        context_graph_name: str | None = None,
    ) -> str:
        # -O2 works around severe 2.50 numerical regressions (tetracode #21273).
        if target_runtime == TargetRuntime.QNN_DLC:
            other_compile_options += " -O2"
        return super().get_hub_compile_options(
            target_runtime, precision, other_compile_options, device, context_graph_name
        )
