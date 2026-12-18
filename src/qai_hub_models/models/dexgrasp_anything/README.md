> [!WARNING]
> This model is not published. Use with caution; it may not meet performance/accuracy standards and may not support some runtimes or chipsets/devices. We do not provide support for unpublished models. If this model was previously published, use earlier releases.

# [DexGrasp-Anything: Diffusion-based model that generates diverse dexterous robotic grasps conditioned on an object's point cloud](https://aihub.qualcomm.com/models/dexgrasp_anything)

DexGrasp-Anything is a diffusion-based model that generates diverse dexterous robotic hand grasps conditioned on an object's point cloud, denoising a random grasp pose over 100 reverse-diffusion steps.

This is based on the implementation of DexGrasp-Anything found [here](https://github.com/4DVLab/DexGrasp-Anything).
This repository contains scripts for optimized on-device export suitable to run on Qualcomm® devices. More details on model performance across various devices, can be found [here](https://aihub.qualcomm.com/models/dexgrasp_anything).

Qualcomm AI Hub Models uses [Qualcomm AI Hub Workbench](https://workbench.aihub.qualcomm.com) to compile, profile, and evaluate this model. [Sign up](https://myaccount.qualcomm.com/signup) to run these models on a hosted Qualcomm® device.

## Quick Start

Use our lightweight command-line interface to inspect and download DexGrasp-Anything:

```bash
pip install qai_hub_models_cli # (the CLI is also available with the qai-hub-models package)

# Inspect the model and list the available download options
qai-hub-models info DexGrasp-Anything

# Print performance and accuracy metrics
qai-hub-models perf DexGrasp-Anything
qai-hub-models numerics DexGrasp-Anything

# Download a ready-to-deploy asset
qai-hub-models fetch DexGrasp-Anything --runtime tflite --precision float
```
See the [CLI README](../../../../cli/README.md)
for the full list of commands and filters.

## Model output

The model generates grasp pose parameters normalized to [-1, 1] (3
translation + 24 ShadowHand joint angles). The demo denormalizes this to
metres and radians before printing. The output is not physics-refined:
this repo does not ship DexGrasp-Anything's upstream physics-guided
refinement step, so a generated grasp may not be collision-free.


## Setup
### 1. Install the package
Install the base package, then use the `qai-hub-models` CLI to install this
recipe's dependencies:
```bash
# NOTE: 3.10 <= PYTHON_VERSION < 3.14 is supported.
pip install qai-hub-models
qai-hub-models install dexgrasp_anything
```

### 2. Configure Qualcomm® AI Hub Workbench
Sign-in to [Qualcomm® AI Hub Workbench](https://workbench.aihub.qualcomm.com/) with your
Qualcomm® ID. Once signed in navigate to `Account -> Settings -> API Token`.

With this API token, you can configure your client to run models on the cloud
hosted devices.
```bash
qai-hub configure --api_token API_TOKEN
```
Navigate to [docs](https://workbench.aihub.qualcomm.com/docs/) for more information.

## Run CLI Demo
Run the following simple CLI demo to verify the model is working end to end:

```bash
qai-hub-models demo dexgrasp_anything
```
More details on the CLI tool can be found with the `--help` option. See
[demo.py](demo.py) for sample usage of the model including pre/post processing
scripts. Please refer to our [general instructions on using
models](../../../#getting-started) for more usage instructions.

## Export for on-device deployment
To run the model on Qualcomm® devices, you must export the model for use with an edge runtime such as
TensorFlow Lite, ONNX Runtime, or Qualcomm AI Engine Direct.
Use the following command to export the model:
```bash
qai-hub-models export dexgrasp_anything
```
Additional options are documented with the `--help` option.

## License
* The license for the original implementation of DexGrasp-Anything can be found
  [here](https://github.com/4DVLab/DexGrasp-Anything/blob/main/LICENSE).

## References
* [DexGrasp-Anything: Towards Universal Robotic Dexterous Grasping with Physics Awareness](https://arxiv.org/abs/2503.08257)
* [Source Model Implementation](https://github.com/4DVLab/DexGrasp-Anything)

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
