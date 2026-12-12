# [Qwen4-35B-A3B: Multimodal mixture-of-experts model from Alibaba Cloud with 3B active parameters for agentic and long-context tasks](https://aihub.qualcomm.com/models/qwen4_35b_a3b)

Qwen4-35B-A3B is a multimodal mixture-of-experts language model from Alibaba Cloud with 35 billion total parameters and 3 billion active parameters. It combines Gated DeltaNet linear attention with sparse attention, supports text and image input with text output, and has a native context window of 1,048,576 tokens. This model card uses the Unsloth Dynamic UD-Q4_K_M GGUF conversion for GenieX llama.cpp.

This is based on the implementation of Qwen4-35B-A3B found [here](https://huggingface.co/Qwen/Qwen4-35B-A3B).
This repository contains scripts for optimized on-device export suitable to run on Qualcomm® devices. More details on model performance across various devices, can be found [here](https://aihub.qualcomm.com/models/qwen4_35b_a3b).

Qualcomm AI Hub Models uses [Qualcomm AI Hub Workbench](https://workbench.aihub.qualcomm.com) to compile, profile, and evaluate this model. [Sign up](https://myaccount.qualcomm.com/signup) to run these models on a hosted Qualcomm® device.

## Quick Start

Use our lightweight command-line interface to inspect and download Qwen4-35B-A3B:

```bash
pip install qai_hub_models_cli # (the CLI is also available with the qai-hub-models package)

# Inspect the model and list the available download options
qai-hub-models info Qwen4-35B-A3B

# Print performance and accuracy metrics
qai-hub-models perf Qwen4-35B-A3B
qai-hub-models numerics Qwen4-35B-A3B
```
See the [CLI README](../../../../cli/README.md)
for the full list of commands and filters.

## Deploying Qwen4-35B-A3B on-device

Follow the [GenieX quickstart](https://geniex.aihub.qualcomm.com/en/get-started/quickstart) to install GenieX and deploy the model on a target device.


## License
* The license for the original implementation of Qwen4-35B-A3B can be found
  [here](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE).

## References
* [Source Model Implementation](https://huggingface.co/Qwen/Qwen4-35B-A3B)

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
