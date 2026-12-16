# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

####
# setuptools>=82 removed pkg_resources. Import dependencies that still use it inside
# patch_pkg_resources(); they keep a reference to the stand-in after the context exits.
#   resource_filename: detectron2, sam3 | DistributionNotFound, declare_namespace: pytorch-lightning 1.2
####

from __future__ import annotations

import importlib.machinery
import importlib.resources
import importlib.util
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager


class DistributionNotFound(Exception):
    pass


def resource_filename(package: str, resource: str) -> str:
    return str(importlib.resources.files(package) / resource)


def declare_namespace(name: str) -> None:
    pass


@contextmanager
def patch_pkg_resources() -> Iterator[None]:
    """Within this context, `import pkg_resources` resolves to a minimal stand-in if setuptools no longer provides it."""
    if importlib.util.find_spec("pkg_resources") is not None:
        yield
        return

    stub = types.ModuleType("pkg_resources")
    # Without a spec, importlib.util.find_spec("pkg_resources") raises ValueError.
    stub.__spec__ = importlib.machinery.ModuleSpec("pkg_resources", None)
    stub.DistributionNotFound = DistributionNotFound  # type: ignore[attr-defined]
    stub.resource_filename = resource_filename  # type: ignore[attr-defined]
    stub.declare_namespace = declare_namespace  # type: ignore[attr-defined]
    sys.modules["pkg_resources"] = stub
    try:
        yield
    finally:
        del sys.modules["pkg_resources"]
