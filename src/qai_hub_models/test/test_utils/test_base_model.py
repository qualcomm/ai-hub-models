# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from typing import Any
from unittest import mock

import qai_hub as hub
from typing_extensions import Self

from qai_hub_models import TargetRuntime
from qai_hub_models.utils.base_collection_model import (
    CollectionModel,
    WorkbenchModelCollection,
)
from qai_hub_models.utils.base_model import BaseModel
from qai_hub_models.utils.input_spec import InputSpec, OutputSpec

# The QAIRT version is passed explicitly so the link options don't look it up.
QAIRT = "--qairt_version 2.51"
TWO_CORES = "--qnn_options default_graph_htp_num_cores=2"
DEVICE = hub.Device("fake", attributes=["num-htp-cores:4"])
RUNTIME = TargetRuntime.QNN_CONTEXT_BINARY


class SimpleBaseModel(BaseModel):
    def get_input_spec(*args: Any, **kwargs: Any) -> InputSpec:
        return {}

    def get_output_spec(*args: Any, **kwargs: Any) -> OutputSpec:
        return {}

    @classmethod
    def from_pretrained(cls) -> Self:
        return cls()


def test_collection_model_demo() -> None:
    """Demo on how to use WorkbenchModelCollection"""

    class Component1(SimpleBaseModel):
        pass

    class Component2(SimpleBaseModel):
        pass

    class DummyCollection(WorkbenchModelCollection):
        def __init__(self, component_1: Component1, component_2: Component2) -> None:
            super().__init__({"component_1": component_1, "component_2": component_2})

        @classmethod
        def from_pretrained(cls) -> "DummyCollection":
            return cls(Component1.from_pretrained(), Component2.from_pretrained())

    model = DummyCollection.from_pretrained()

    assert model.component_names == ["component_1", "component_2"]
    assert list(model.components.keys()) == ["component_1", "component_2"]
    assert isinstance(model.components["component_1"], Component1)
    assert isinstance(model.components["component_2"], Component2)

    comp1_instance = Component1()
    comp2_instance = Component2()
    model2 = DummyCollection(comp1_instance, comp2_instance)
    assert model2.components["component_1"] is comp1_instance
    assert model2.components["component_2"] is comp2_instance


class TwoCoreModel(SimpleBaseModel):
    def get_hub_qairt_prepare_options(
        self, target_runtime: TargetRuntime, device: hub.Device
    ) -> str:
        return TWO_CORES


def test_link_options_use_qairt_prepare_options() -> None:
    assert SimpleBaseModel().get_hub_link_options(RUNTIME, DEVICE, QAIRT) == QAIRT
    assert (
        TwoCoreModel().get_hub_link_options(RUNTIME, DEVICE, QAIRT)
        == f"{QAIRT} {TWO_CORES}"
    )


def test_inference_options_use_qairt_prepare_options_only_for_on_device_qairt() -> None:
    model = TwoCoreModel()
    dlc = model.get_hub_inference_options(TargetRuntime.QNN_DLC, DEVICE, QAIRT)
    assert dlc == f"{QAIRT} {TWO_CORES}"
    # An AOT runtime already got them in its link job, and TFLite is not QAIRT.
    assert model.get_hub_inference_options(RUNTIME, DEVICE, QAIRT) == QAIRT
    assert model.get_hub_inference_options(TargetRuntime.TFLITE, DEVICE, QAIRT) == QAIRT


class EightCoreModel(SimpleBaseModel):
    def get_hub_qairt_prepare_options(
        self, target_runtime: TargetRuntime, device: hub.Device
    ) -> str:
        return "--qnn_options default_graph_htp_num_cores=8"


def test_cores_a_model_requests_are_limited_to_the_device() -> None:
    model = EightCoreModel()
    one_core = hub.Device("fake", attributes=["num-htp-cores:1"])
    four_cores = f"{QAIRT} --qnn_options default_graph_htp_num_cores=4"
    dlc = TargetRuntime.QNN_DLC

    # DEVICE has 4 cores, so the request for 8 is lowered to 4 in both jobs.
    assert model.get_hub_link_options(RUNTIME, DEVICE, QAIRT) == four_cores
    assert model.get_hub_inference_options(dlc, DEVICE, QAIRT) == four_cores
    # One core is Workbench's default, so the option is left out.
    assert model.get_hub_link_options(RUNTIME, one_core, QAIRT) == QAIRT
    assert model.get_hub_inference_options(dlc, one_core, QAIRT) == QAIRT


def test_collection_link_options_use_component_qairt_prepare_options() -> None:
    class DummyCollection(WorkbenchModelCollection):
        @classmethod
        def from_pretrained(cls) -> "DummyCollection":
            return cls({"one": SimpleBaseModel(), "two": TwoCoreModel()})

    collection = DummyCollection.from_pretrained()

    assert (
        collection.get_component_hub_link_options("one", RUNTIME, DEVICE, QAIRT)
        == QAIRT
    )
    assert (
        collection.get_component_hub_link_options("two", RUNTIME, DEVICE, QAIRT)
        == f"{QAIRT} {TWO_CORES}"
    )


def test_collection_link_options_use_component_qairt_prepare_options_hook() -> None:
    instance = mock.MagicMock()
    instance.get_component_hub_qairt_prepare_options.return_value = TWO_CORES

    options = CollectionModel.get_component_hub_link_options(
        instance, "a", RUNTIME, DEVICE, QAIRT
    )

    assert options == f"{QAIRT} {TWO_CORES}"


def test_collection_inference_options_use_component_qairt_prepare_options() -> None:
    instance = mock.MagicMock()
    instance.get_component_hub_qairt_prepare_options.return_value = TWO_CORES
    inference_options = CollectionModel.get_component_hub_inference_options

    dlc = inference_options(instance, "a", TargetRuntime.QNN_DLC, DEVICE, QAIRT)
    assert dlc == f"{QAIRT} {TWO_CORES}"
    # An AOT runtime was already prepared in its link job.
    assert inference_options(instance, "a", RUNTIME, DEVICE, QAIRT) == QAIRT
