# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
# Creates a venv with native ARM64 Python and installs qai_hub_models into it
# on a Windows-on-Snapdragon machine with no C compiler. Packages without a
# win_arm64 wheel are excluded by markers in requirements.txt; the rest of the
# gaps are handled here.
#
# Usage: powershell -File scripts\util\setup_windows_arm64.ps1 [-VenvDir C:\Temp\venv]
param(
    [string]$VenvDir = "C:\Temp\venv",
    [string]$Python = "$env:LOCALAPPDATA\Programs\Python\Python311-arm64\python.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path

function Invoke-Pip {
    & "$VenvDir\Scripts\python.exe" -m pip install @args
    if ($LASTEXITCODE -ne 0) { throw "pip install $args failed" }
}

if (-not (Test-Path $Python)) {
    winget install --id Python.Python.3.11 --architecture arm64 --scope user --silent --accept-package-agreements --accept-source-agreements
}
$arch = & $Python -c "import platform; print(platform.machine())"
if ($arch -ne "ARM64") { throw "$Python reports $arch, expected ARM64" }

& $Python -m venv $VenvDir

# Not on PyPI for win_arm64.
Invoke-Pip --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu "torch>=2.9,<=2.14.1" "torchvision>=0.19,<=0.29.1"

# Pure-Python build: PyYAML's C accelerator needs a compiler.
$env:PYYAML_FORCE_LIBYAML = "0"
Invoke-Pip --no-binary=pyyaml pyyaml

# A source archive has no .git for setuptools-scm to read.
if (-not (Test-Path "$RepoRoot\.git")) {
    $env:SETUPTOOLS_SCM_PRETEND_VERSION = "0.0.1"
}

Invoke-Pip --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu -e "$RepoRoot\cli" -e "$RepoRoot\src" transformers pytest

Write-Host "Done. Activate with: $VenvDir\Scripts\Activate.ps1"
