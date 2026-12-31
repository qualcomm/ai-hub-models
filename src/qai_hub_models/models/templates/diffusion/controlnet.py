# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

# isort: off
# This verifies aimet is installed, and this must be included first.
from qai_hub_models.utils.input_spec import OutputSpec
from qai_hub_models.utils.base_dataset import BaseDataset
from qai_hub_models.utils.quantization_aimet_onnx import (
    AIMETOnnxQuantizableMixin,
)

# isort: on

if TYPE_CHECKING:
    from aimet_onnx.quantsim import QuantizationSimModel as QuantSimOnnx

import torch
from diffusers import ControlNetModel, UNet2DConditionModel

from qai_hub_models.models.templates.diffusion.model_adaptation import (
    get_timestep_embedding,
    monkey_patch_model,
)
from qai_hub_models.utils.aimet.config_loader import get_aimet_config_path
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.checkpoint import (
    CheckpointSpec,
    CheckpointType,
    FromPretrainedMixin,
)
from qai_hub_models.utils.input_spec import (
    ColorFormat,
    ImageMetadata,
    InputSpec,
    IoType,
    TensorSpec,
)
from qai_hub_models.utils.onnx.helpers import ONNXBundle

DEFAULT_H, DEFAULT_W = 512, 512


class ControlUnetBase(BaseModel, FromPretrainedMixin):
    """
    Similar to Unet in stable diffusion, but extend the input to include
    residuals from controlnet. Output is the same as UnetBase.
    """

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        seq_len: int = 77,
        text_emb_dim: int = 768,
    ) -> None:
        super().__init__(model)
        self.seq_len = seq_len
        self.text_emb_dim = text_emb_dim

    @classmethod
    def adapt_torch_model(
        cls, model: UNet2DConditionModel, on_device_opt: bool = True
    ) -> torch.nn.Module:
        """The torch model is used to generate data in addition to generating
        the onnx model
        """
        model.get_time_embed = get_timestep_embedding  # type: ignore[attr-defined]

        if on_device_opt:
            monkey_patch_model(model)  # type: ignore[arg-type]

        class ControlUNet2DConditionModelWrapper(torch.nn.Module):
            """Call with return_dict=false and unpack the output tuple"""

            def __init__(self, model: UNet2DConditionModel) -> None:
                super().__init__()
                self.model = model

            def forward(
                self,
                latent: torch.Tensor,
                timestep: torch.Tensor,
                text_emb: torch.Tensor,
                controlnet_downblock0: torch.Tensor,
                controlnet_downblock1: torch.Tensor,
                controlnet_downblock2: torch.Tensor,
                controlnet_downblock3: torch.Tensor,
                controlnet_downblock4: torch.Tensor,
                controlnet_downblock5: torch.Tensor,
                controlnet_downblock6: torch.Tensor,
                controlnet_downblock7: torch.Tensor,
                controlnet_downblock8: torch.Tensor,
                controlnet_downblock9: torch.Tensor,
                controlnet_downblock10: torch.Tensor,
                controlnet_downblock11: torch.Tensor,
                controlnet_midblock: torch.Tensor,
            ) -> torch.Tensor:
                down_block_res_samples = (
                    controlnet_downblock0,
                    controlnet_downblock1,
                    controlnet_downblock2,
                    controlnet_downblock3,
                    controlnet_downblock4,
                    controlnet_downblock5,
                    controlnet_downblock6,
                    controlnet_downblock7,
                    controlnet_downblock8,
                    controlnet_downblock9,
                    controlnet_downblock10,
                    controlnet_downblock11,
                )

                return self.model(  # type: ignore[operator]
                    latent,
                    timestep,
                    text_emb,
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=controlnet_midblock,
                    return_dict=False,
                )[0]

        return ControlUNet2DConditionModelWrapper(model)

    def forward(
        self,
        latent: torch.Tensor,
        timestep: torch.Tensor,
        text_emb: torch.Tensor,
        controlnet_downblock0: torch.Tensor,
        controlnet_downblock1: torch.Tensor,
        controlnet_downblock2: torch.Tensor,
        controlnet_downblock3: torch.Tensor,
        controlnet_downblock4: torch.Tensor,
        controlnet_downblock5: torch.Tensor,
        controlnet_downblock6: torch.Tensor,
        controlnet_downblock7: torch.Tensor,
        controlnet_downblock8: torch.Tensor,
        controlnet_downblock9: torch.Tensor,
        controlnet_downblock10: torch.Tensor,
        controlnet_downblock11: torch.Tensor,
        controlnet_midblock: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(
            latent,
            timestep,
            text_emb,
            controlnet_downblock0,
            controlnet_downblock1,
            controlnet_downblock2,
            controlnet_downblock3,
            controlnet_downblock4,
            controlnet_downblock5,
            controlnet_downblock6,
            controlnet_downblock7,
            controlnet_downblock8,
            controlnet_downblock9,
            controlnet_downblock10,
            controlnet_downblock11,
            controlnet_midblock,
        )

    def get_output_spec(self) -> OutputSpec:
        return {
            "output_latent": TensorSpec(
                apply_runtime_channel_reordering=True,
            ),
        }

    def get_input_spec(
        self,
        batch_size: int = 1,
    ) -> InputSpec:
        return {
            "latent": TensorSpec(
                shape=(batch_size, 4, 64, 64),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "timestep": TensorSpec(shape=(batch_size, 1), dtype="float32"),
            "text_emb": TensorSpec(
                shape=(batch_size, self.seq_len, self.text_emb_dim), dtype="float32"
            ),
            "controlnet_downblock0": TensorSpec(
                shape=(batch_size, 320, 64, 64),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock1": TensorSpec(
                shape=(batch_size, 320, 64, 64),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock2": TensorSpec(
                shape=(batch_size, 320, 64, 64),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock3": TensorSpec(
                shape=(batch_size, 320, 32, 32),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock4": TensorSpec(
                shape=(batch_size, 640, 32, 32),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock5": TensorSpec(
                shape=(batch_size, 640, 32, 32),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock6": TensorSpec(
                shape=(batch_size, 640, 16, 16),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock7": TensorSpec(
                shape=(batch_size, 1280, 16, 16),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock8": TensorSpec(
                shape=(batch_size, 1280, 16, 16),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock9": TensorSpec(
                shape=(batch_size, 1280, 8, 8),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock10": TensorSpec(
                shape=(batch_size, 1280, 8, 8),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_downblock11": TensorSpec(
                shape=(batch_size, 1280, 8, 8),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "controlnet_midblock": TensorSpec(
                shape=(batch_size, 1280, 8, 8),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
        }


class ControlUnetQuantizableBase(AIMETOnnxQuantizableMixin, ControlUnetBase):  # type: ignore[misc]
    default_subfolder = "unet"

    def __init__(
        self,
        sim_model: QuantSimOnnx,
        host_device: torch.device = torch.device("cpu"),
        onnx_bundle: ONNXBundle | None = None,
        seq_len: int = 77,
        text_emb_dim: int = 768,
    ) -> None:
        AIMETOnnxQuantizableMixin.__init__(self, sim_model, onnx_bundle=onnx_bundle)
        ControlUnetBase.__init__(self, None, seq_len=seq_len, text_emb_dim=text_emb_dim)
        self.host_device = host_device

    @classmethod
    def from_pretrained(
        cls,
        *args: Any,
        checkpoint: CheckpointSpec = "DEFAULT",
        subfolder: str = "",
        host_device: torch.device | str = torch.device("cpu"),
        torch_from_pretrained_kwargs: dict[str, Any] | None = None,
        cls_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Self:
        """
        Create AimetQuantSim from checkpoint. QuantSim is calibrated if the
        checkpoint is an AIMET_ONNX_EXPORT or DEFAULT
        """
        import aimet_onnx
        from aimet_onnx.common.defs import QuantScheme
        from aimet_onnx.quantsim import QuantizationSimModel as QuantSimOnnx
        from aimet_onnx.quantsim import load_encodings_to_sim

        host_device = torch.device(host_device)
        subfolder = subfolder or cls.default_subfolder
        bundle = cls.onnx_from_pretrained(
            checkpoint=checkpoint,
            subfolder=subfolder,
            host_device=host_device,
            torch_to_onnx_options={"opset_version": 20},
        )
        onnx_model = bundle.load_onnx_model()

        quant_sim = QuantSimOnnx(
            model=onnx_model,
            quant_scheme=QuantScheme.min_max,
            param_type=aimet_onnx.int8,
            activation_type=aimet_onnx.int16,
            config_file=get_aimet_config_path("default_per_tensor_config_v69"),
            providers=cls.get_ort_providers(host_device),
        )
        if bundle.aimet_encodings_path:
            load_encodings_to_sim(
                quant_sim, str(bundle.aimet_encodings_path), strict=False
            )
        return cls(quant_sim, host_device=host_device, onnx_bundle=bundle)

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        from qai_hub_models.models.templates.diffusion.dataset import (
            StableDiffusionCalibDatasetUnet,
        )

        return StableDiffusionCalibDatasetUnet


class ControlNetBase(BaseModel, FromPretrainedMixin):
    def __init__(
        self,
        model: torch.nn.Module | None = None,
        seq_len: int = 77,
        text_emb_dim: int = 768,
    ) -> None:
        super().__init__(model)
        self.seq_len = seq_len
        self.text_emb_dim = text_emb_dim

    @classmethod
    def adapt_torch_model(
        cls, model: ControlNetModel, on_device_opt: bool = True
    ) -> torch.nn.Module:
        class ControlNetWrapper(torch.nn.Module):
            """Just to unpack the output dict with key "sample"."""

            def __init__(self, model: ControlNetModel) -> None:
                super().__init__()
                assert isinstance(model, ControlNetModel)
                self.model = model

            def forward(
                self,
                latent: torch.Tensor,
                timestep: torch.Tensor,
                text_emb: torch.Tensor,
                image_cond: torch.Tensor,
            ) -> tuple[torch.Tensor, ...]:
                down_block_res_samples, mid_block_res_sample = self.model(  # type: ignore[operator]
                    latent,
                    # model expects timestep without batch dim
                    timestep.squeeze(0),
                    text_emb,
                    controlnet_cond=image_cond,
                    return_dict=False,
                )
                return (*down_block_res_samples, mid_block_res_sample)

        return ControlNetWrapper(model)

    def forward(
        self,
        latent: torch.Tensor,
        time_emb: torch.Tensor,
        text_emb: torch.Tensor,
        image_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return self.model(latent, time_emb, text_emb, image_cond)

    def get_input_spec(self, batch_size: int = 1) -> InputSpec:
        return {
            "latent": TensorSpec(
                shape=(batch_size, 4, 64, 64),
                dtype="float32",
                apply_runtime_channel_reordering=True,
            ),
            "timestep": TensorSpec(shape=(batch_size, 1), dtype="float32"),
            "text_emb": TensorSpec(
                shape=(batch_size, self.seq_len, self.text_emb_dim), dtype="float32"
            ),
            "image_cond": TensorSpec(
                shape=(batch_size, 3, DEFAULT_H, DEFAULT_W),
                dtype="float32",
                io_type=IoType.IMAGE,
                value_range=(0.0, 1.0),
                image_metadata=ImageMetadata(
                    color_format=ColorFormat.RGB,
                ),
                apply_runtime_channel_reordering=True,
            ),
        }

    def get_output_spec(self) -> OutputSpec:
        return {
            name: TensorSpec(apply_runtime_channel_reordering=True)
            for name in [f"down_block_{i}" for i in range(12)] + ["mid_block"]
        }

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        from qai_hub_models.models.templates.diffusion.dataset import (
            StableDiffusionCalibDatasetUnet,
        )

        return StableDiffusionCalibDatasetUnet


class ControlNetQuantizableBase(AIMETOnnxQuantizableMixin, ControlNetBase):  # type: ignore[misc]
    """Exportable ControlNet that can be quantized by AIMET-ONNX."""

    default_subfolder = "controlnet"

    def __init__(
        self,
        sim_model: QuantSimOnnx,
        host_device: torch.device = torch.device("cpu"),
        onnx_bundle: ONNXBundle | None = None,
        seq_len: int = 77,
        text_emb_dim: int = 768,
    ) -> None:
        AIMETOnnxQuantizableMixin.__init__(self, sim_model, onnx_bundle=onnx_bundle)
        ControlNetBase.__init__(self, None, seq_len=seq_len, text_emb_dim=text_emb_dim)
        self.host_device = host_device

    @classmethod
    def from_pretrained(
        cls,
        *args: Any,
        checkpoint: CheckpointSpec = "DEFAULT",
        subfolder: str = "",
        host_device: torch.device | str = torch.device("cpu"),
        **kwargs: Any,
    ) -> Self:
        """
        Create AimetQuantSim from checkpoint. QuantSim is calibrated if the
        checkpoint is an AIMET_ONNX_EXPORT or DEFAULT
        """
        import aimet_onnx
        from aimet_onnx.common.defs import QuantScheme
        from aimet_onnx.quantsim import QuantizationSimModel as QuantSimOnnx
        from aimet_onnx.quantsim import load_encodings_to_sim

        host_device = torch.device(host_device)
        if checkpoint == CheckpointType.DEFAULT_UNQUANTIZED:
            # controlnet HF subfolder is "" but locally we use "controlnet" as
            # subfolder
            subfolder = cls.default_subfolder_hf
        else:
            subfolder = subfolder or cls.default_subfolder
        bundle = cls.onnx_from_pretrained(
            checkpoint=checkpoint,
            subfolder=subfolder,
            host_device=host_device,
            torch_to_onnx_options={"opset_version": 20},
        )
        onnx_model = bundle.load_onnx_model()

        quant_sim = QuantSimOnnx(
            model=onnx_model,
            quant_scheme=QuantScheme.min_max,
            param_type=aimet_onnx.int8,
            activation_type=aimet_onnx.int16,
            config_file=get_aimet_config_path("default_per_tensor_config_v69"),
            providers=cls.get_ort_providers(host_device),
        )
        if bundle.aimet_encodings_path:
            load_encodings_to_sim(
                quant_sim, str(bundle.aimet_encodings_path), strict=False
            )
        return cls(quant_sim, host_device=host_device, onnx_bundle=bundle)

    def get_calibration_dataset_cls(self) -> type[BaseDataset]:
        from qai_hub_models.models.templates.diffusion.dataset import (
            StableDiffusionCalibDatasetControlNet,
        )

        return StableDiffusionCalibDatasetControlNet
