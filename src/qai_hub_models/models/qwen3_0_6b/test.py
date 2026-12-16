# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Any

from transformers import AutoConfig

from qai_hub_models.models.qwen3_0_6b.model import (
    HF_REPO_NAME,
    NUM_LAYERS,
    Qwen3_0_6B_PreSplit,
)
from qai_hub_models.models.templates.llm.llm_helpers import create_genie_config


def test_create_genie_config() -> None:
    context_length = 1024
    llm_config = AutoConfig.from_pretrained(HF_REPO_NAME)
    model_list = [f"qwen3_0_6b_part_{i}_of_2.bin" for i in range(1, 3)]
    actual_config = create_genie_config(context_length, llm_config, "rope", model_list)
    expected_config: dict[str, Any] = {
        "dialog": {
            "version": 1,
            "type": "basic",
            "max-num-tokens": 2048,
            "context": {
                "version": 1,
                "size": 1024,
                "n-vocab": 151936,
                "bos-token": 151643,
                "eos-token": 151645,
            },
            "sampler": {
                "version": 1,
                "seed": 42,
                "temp": 0.8,
                "top-k": 40,
                "top-p": 0.95,
            },
            "tokenizer": {"version": 1, "path": "tokenizer.json"},
            "engine": {
                "version": 1,
                "n-threads": 3,
                "backend": {
                    "version": 1,
                    "type": "QnnHtp",
                    "QnnHtp": {
                        "version": 1,
                        "use-mmap": True,
                        "spill-fill-bufsize": 0,
                        "mmap-budget": 0,
                        "poll": True,
                        "cpu-mask": "0xe0",
                        "kv-dim": 128,
                        "pos-id-dim": 64,
                        "allow-async-init": False,
                        "rope-theta": 1000000,
                    },
                    "extensions": "htp_backend_ext_config.json",
                },
                "model": {
                    "version": 1,
                    "type": "binary",
                    "binary": {
                        "version": 1,
                        "ctx-bins": model_list,
                    },
                },
            },
        }
    }

    assert expected_config == actual_config


def test_full_context_input_spec_keeps_kv_cache_inputs() -> None:
    context_length = 512
    input_spec = Qwen3_0_6B_PreSplit._static_input_spec(
        sequence_length=context_length,
        context_length=context_length,
    )

    kv_inputs = {
        name: spec for name, spec in input_spec.items() if name.startswith("past_")
    }
    assert len(kv_inputs) == NUM_LAYERS * 2
    assert input_spec["past_key_0_in"].shape == (8, 1, 128, 0)
    assert input_spec["past_value_0_in"].shape == (8, 1, 0, 128)
