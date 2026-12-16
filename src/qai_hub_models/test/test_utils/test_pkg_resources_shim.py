# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

import subprocess
import sys

# Runs in a fresh interpreter so the stub never leaks into this test session.
# A None entry in sys.modules makes pkg_resources look uninstalled (setuptools>=82).
_SCRIPT = """
import importlib.util, os, sys
sys.modules["pkg_resources"] = None
from qai_hub_models.extern.pkg_resources import patch_pkg_resources
with patch_pkg_resources():
    import pkg_resources
    from pkg_resources import DistributionNotFound, declare_namespace
    assert importlib.util.find_spec("pkg_resources") is not None
assert "pkg_resources" not in sys.modules
assert issubclass(DistributionNotFound, Exception)
declare_namespace("anything")
assert os.path.isfile(pkg_resources.resource_filename("qai_hub_models", "__init__.py"))
"""


def test_pkg_resources_stub_when_missing() -> None:
    subprocess.run([sys.executable, "-c", _SCRIPT], check=True)
