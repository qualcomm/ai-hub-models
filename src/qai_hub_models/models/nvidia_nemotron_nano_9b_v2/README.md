> [!WARNING]
> This model is not published. Use with caution; it may not meet performance/accuracy standards and may not support some runtimes or chipsets/devices. We do not provide support for unpublished models. If this model was previously published, use earlier releases.

# [NVIDIA-Nemotron-Nano-9B-v2: Hybrid Mamba-Transformer reasoning model from NVIDIA with controllable thinking](https://aihub.qualcomm.com/models/nvidia_nemotron_nano_9b_v2)

NVIDIA-Nemotron-Nano-9B-v2 is a reasoning and chat language model from NVIDIA trained from scratch. It uses a hybrid architecture made mostly of Mamba-2 and MLP layers with four attention layers, and its reasoning traces can be switched on or off through the system prompt. This model card uses the bartowski Q4_0 GGUF conversion for GenieX llama.cpp.

This is based on the implementation of NVIDIA-Nemotron-Nano-9B-v2 found [here](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2).
This repository contains scripts for optimized on-device export suitable to run on Qualcomm® devices. More details on model performance across various devices, can be found [here](https://aihub.qualcomm.com/models/nvidia_nemotron_nano_9b_v2).

Qualcomm AI Hub Models uses [Qualcomm AI Hub Workbench](https://workbench.aihub.qualcomm.com) to compile, profile, and evaluate this model. [Sign up](https://myaccount.qualcomm.com/signup) to run these models on a hosted Qualcomm® device.

## Quick Start

Use our lightweight command-line interface to inspect and download NVIDIA-Nemotron-Nano-9B-v2:

```bash
pip install qai_hub_models_cli # (the CLI is also available with the qai-hub-models package)

# Inspect the model and list the available download options
qai-hub-models info NVIDIA-Nemotron-Nano-9B-v2

# Print performance and accuracy metrics
qai-hub-models perf NVIDIA-Nemotron-Nano-9B-v2
qai-hub-models numerics NVIDIA-Nemotron-Nano-9B-v2
```
See the [CLI README](../../../../cli/README.md)
for the full list of commands and filters.

## Deploying NVIDIA-Nemotron-Nano-9B-v2 on-device

Follow the [GenieX quickstart](https://geniex.aihub.qualcomm.com/en/get-started/quickstart) to install GenieX and deploy the model on a target device.


## License
* The license for the original implementation of NVIDIA-Nemotron-Nano-9B-v2 can be found
  [here](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license).

## References
* [NVIDIA Nemotron Nano 2: An Accurate and Efficient Hybrid Mamba-Transformer Reasoning Model](https://arxiv.org/abs/2508.14444)
* [Source Model Implementation](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2)

## Community
* Join [our AI Hub Slack community](https://aihub.qualcomm.com/community/slack) to collaborate, post questions and learn more about on-device AI.
* For questions or feedback please [reach out to us](mailto:ai-hub-support@qti.qualcomm.com).

## Usage and Limitations

This model may not be used for or in connection with any of the following applications:

- Accessing essential private and public services and benefits;
- Administration of justice and democratic processes;
- Assessing or recognizing the emotional state of a person;
- Biometric and biometrics-based systems, including categorization of persons based on sensitive characteristics;
- Education and vocational training;
- Employment and workers management;
- Exploitation of the vulnerabilities of persons resulting in harmful behavior;
- General purpose social scoring;
- Law enforcement;
- Management and operation of critical infrastructure;
- Migration, asylum and border control management;
- Predictive policing;
- Real-time remote biometric identification in public spaces;
- Recommender systems of social media platforms;
- Scraping of facial images (from the internet or otherwise); and/or
- Subliminal manipulation
