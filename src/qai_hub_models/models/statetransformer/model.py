# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from qai_hub.client import Device
from typing_extensions import Self

from qai_hub_models import (
    Precision,
    TargetRuntime,
)
from qai_hub_models.models.statetransformer.external_repos.statetransformer.transformer4planning.models.backbone.str_base import (
    build_model_from_path,
)
from qai_hub_models.models.statetransformer.model_patch import (
    custom_one_hot,
    patch_attention_mask_vmap,
    patch_mixtral_moe,
)
from qai_hub_models.utils.asset_loaders import CachedWebModelAsset
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.input_spec import (
    InputSpec,
    IoType,
    OutputSpec,
    TensorSpec,
)

MODEL_ID = __name__.split(".")[-2]
MODEL_ASSET_VERSION = 3
# Default path to pretrained model weights
MODEL_PATH = CachedWebModelAsset.from_asset_store(
    MODEL_ID, MODEL_ASSET_VERSION, "checkpoint-66000.zip"
)


class StateTransformer(BaseModel):
    """
    A wrapper class for the STR-based transformer model used in planning tasks.
    Provides methods for loading pretrained weights, running inference, and
    specifying input/output formats for deployment or profiling.
    """

    def __init__(self, model: StateTransformer) -> None:
        super().__init__()
        self.model: torch.nn.Module = model
        self.encoder: torch.nn.Module = self.model.encoder
        self.embedding_to_hidden: torch.nn.Module = self.model.embedding_to_hidden
        self.traj_decoder: torch.nn.Module = self.model.traj_decoder
        self.generate_trajs: Any = self.traj_decoder.generate_trajs
        self.generate: torch.nn.Module = self.model.generate

    @classmethod
    def from_pretrained(
        cls, weights_path: str | CachedWebModelAsset | Path = MODEL_PATH
    ) -> Self:
        """
        Load a pretrained StateTransformer model from the specified weights path.

        Parameters
        ----------
        weights_path
            Path to the model weights. Defaults to MODEL_PATH.

        Returns
        -------
        model : Self
            An instance of the StateTransformer class with the loaded model.
        """
        if isinstance(weights_path, CachedWebModelAsset):
            weights_path = weights_path.fetch(extract=True)
        model = build_model_from_path(str(weights_path))
        patch_mixtral_moe(model)
        patch_attention_mask_vmap()
        return cls(model)

    def forward(
        self,
        high_res_raster: torch.Tensor,
        low_res_raster: torch.Tensor,
        context_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass of the trajectory prediction model.

        This function processes multi-resolution bird's-eye-view (BEV) raster inputs
        along with temporal context of past ego actions to predict the future trajectory
        of the ego vehicle. It combines fine-grained local details with global scene
        context and motion history to generate a robust motion plan.

        During inference, the `generate` method of the model is used to produce
        raw prediction outputs, which include trajectory logits and optionally
        key points for trajectory refinement.

        Parameters
        ----------
        high_res_raster
            Rasterized high-resolution BEV image of the scene.
            Shape: (batch_size, 224, 224, 58)
            Dtype: float32
            Represents a fine-grained, small-range view around the ego vehicle,
            capturing detailed road geometry, nearby agents, and traffic elements.
        low_res_raster
            Rasterized low-resolution BEV image covering a larger spatial range.
            Shape: (batch_size, 224, 224, 58)
            Dtype: float32
            Provides global context for high-speed or long-distance planning.
        context_actions
            Past ego motion states or control context describing the vehicle's
            recent actions.
            Shape: (batch_size, 4, 7)
            Dtype: float32
            Typically represents 4 timesteps of ego states such as position (x, y),
            orientation (yaw), velocity, acceleration, and steering.

        Returns
        -------
        traj_logits : torch.Tensor
            Predicted trajectory tensor representing the model's future motion plan.
            Shape: (batch_size, 80, 4)
            Dtype: float32
            Each sample corresponds to an 8-second predicted trajectory consisting of
            80 timesteps and 4 features per step (e.g., x, y, yaw, speed).

        Notes
        -----
        The `generate` method is used for inference only and returns a dictionary
        called `prediction_generation` with the following keys:
            - 'traj_logits': ndarray of shape (batch_size, 80, 4)
            Predicted trajectory logits.
            - 'key_points_logits' (optional): ndarray of shape (batch_size, N, 4)
            Predicted key points for trajectory refinement.
        """
        prepared_data = {
            "high_res_raster": high_res_raster,
            "low_res_raster": low_res_raster,
            "context_actions": context_actions,
        }
        serializing = torch.compiler.is_exporting()
        F.one_hot = custom_one_hot if serializing else F.one_hot
        if not serializing:
            out_dict = self.generate(**prepared_data)
            return out_dict["traj_logits"]
        input_embeds, info_dict = self.encoder(is_training=False, **prepared_data)
        transformer_outputs = self.embedding_to_hidden(input_embeds)
        hidden_state = transformer_outputs["last_hidden_state"]
        return self.generate_trajs(hidden_state, info_dict)

    def get_input_spec(self, batch_size: int = 1) -> InputSpec:
        """
        Returns the input specification for the model.

        This specification includes the expected shapes and data types for each input.

        Parameters
        ----------
        batch_size
            The batch size to use in the input specification. Default is 1.

        Returns
        -------
        input_spec : InputSpec
            A dictionary mapping input names to a tuple of (shape, dtype).
        """
        return {
            "high_res_raster": TensorSpec(
                shape=(batch_size, 224, 224, 58),
                dtype="float32",
                io_type=IoType.TENSOR,
                apply_runtime_channel_reordering=True,
            ),
            "low_res_raster": TensorSpec(
                shape=(batch_size, 224, 224, 58),
                dtype="float32",
                io_type=IoType.TENSOR,
                apply_runtime_channel_reordering=True,
            ),
            "context_actions": TensorSpec(
                shape=(batch_size, 4, 7),
                dtype="float32",
                io_type=IoType.TENSOR,
            ),
        }

    def get_hub_compile_options(
        self,
        target_runtime: TargetRuntime,
        precision: Precision,
        other_compile_options: str = "",
        device: Device | None = None,
        context_graph_name: str | None = None,
    ) -> str:
        if (
            target_runtime == TargetRuntime.TFLITE
            and "--truncate_64bit_tensors" not in other_compile_options
        ):
            other_compile_options += " --truncate_64bit_tensors"
        return super().get_hub_compile_options(
            target_runtime, precision, other_compile_options, device, context_graph_name
        )

    def get_output_spec(self) -> OutputSpec:
        """
        Returns the output spec for this model.

        Returns
        -------
        OutputSpec
            Mapping of output tensor names to their specs.
        """
        return {"traj_logits": TensorSpec()}
