# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from qai_hub_models.utils.envvar_bases import (
    QAIHMBoolEnvvar,
    QAIHMIntEnvvar,
    QAIHMStringEnvvar,
)


class IsOnCIEnvvar(QAIHMBoolEnvvar):
    """If this is true, the tests are running in a continuous integration environment."""

    VARNAME = "QAIHM_CI"
    CLI_ARGNAMES = ["--ci-mode"]
    CLI_HELP_MESSAGE = "If set, acts as if the script is running in CI."

    @classmethod
    def default(cls) -> bool:
        return False


class RunNightlyTestsEnvvar(QAIHMBoolEnvvar):
    """If this is true, tests marked `nightly` run alongside the default tests."""

    VARNAME = "QAIHM_TEST_RUN_NIGHTLY"
    CLI_ARGNAMES = ["--run-nightly"]
    CLI_HELP_MESSAGE = "If set, also run tests marked @pytest.mark.nightly."

    @classmethod
    def default(cls) -> bool:
        return False


class CacheFromPretrainedEnvvar(QAIHMBoolEnvvar):
    """
    If true, a model class's `from_pretrained` returns the instance it built on
    the previous call with the same arguments, instead of building a new one.
    This saves repeated model loads when the scorecard runs many parameterizations
    of one model. It is also on whenever QAIHM_CI is set.
    """

    VARNAME = "QAIHM_CACHE_FROM_PRETRAINED"
    CLI_ARGNAMES = ["--cache-from-pretrained"]
    CLI_HELP_MESSAGE = "Reuse the model instance from the previous `from_pretrained` call when the arguments match."

    @classmethod
    def default(cls) -> bool:
        return False


class DevModeEnvvar(QAIHMBoolEnvvar):
    """
    If true, disables interactive prompts and validation checks for development.

    This skips:
    - The unpublished model warning prompt (auto-accepts)
    - The supported precision/runtime validation (allows any combination)
    """

    VARNAME = "QAIHM_DEV_MODE"
    CLI_ARGNAMES = ["--dev-mode"]
    CLI_HELP_MESSAGE = "If set, skips interactive prompts and allows unsupported precision/runtime combinations."

    @classmethod
    def default(cls) -> bool:
        return False


DEFAULT_VALIDATE_TEST_TIMEOUT_S = 300


class ValidateTestTimeoutEnvvar(QAIHMIntEnvvar):
    """Seconds `qai-hub-models validate` lets a recipe's test.py run; 0 disables the limit."""

    VARNAME = "QAIHM_VALIDATE_TEST_TIMEOUT_S"
    CLI_ARGNAMES = ["--test-timeout"]
    CLI_HELP_MESSAGE = (
        "Seconds `validate` allows a recipe's test.py to run. 0 disables the limit."
    )

    @classmethod
    def default(cls) -> int:
        return DEFAULT_VALIDATE_TEST_TIMEOUT_S


class CheckpointEnvvar(QAIHMStringEnvvar):
    """
    Key of a quantize_and_upload checkpoint in the private S3 bucket, used instead
    of the model's published DEFAULT checkpoint.

    Envvar:
        A bare key such as
        ``ephemeral_quantize_assets/gh_actions/<run_id>/<model_id>-w4a16.zip``,
        or ``.../<run_id>/model.encodings`` for a model that restricts sharing;
        the bucket is added for you. Empty means use the published asset. It is
        only correct for the one model it was quantized from.
    """

    VARNAME = "QAIHM_TEST_CHECKPOINT"
    CLI_ARGNAMES = ["--checkpoint-s3-key"]
    CLI_HELP_MESSAGE = (
        "Private-bucket key of a calibrated checkpoint (a .zip, or a model.encodings "
        "for models that restrict sharing) to use instead of the model's published "
        "DEFAULT checkpoint."
    )

    @classmethod
    def default(cls) -> str:
        return ""
