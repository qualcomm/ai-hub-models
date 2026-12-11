> [!WARNING]
> This model is not published. Use with caution; it may not meet performance/accuracy standards and may not support some runtimes or chipsets/devices. We do not provide support for unpublished models. If this model was previously published, use earlier releases.

# [Llama-v3.2-3B-Instruct-SSD: State-of-the-art large language model useful on a variety of language understanding and generation tasks, with Self Speculative Decoding offering faster token rates](https://aihub.qualcomm.com/models/llama_v3_2_3b_instruct_ssd)

Llama 3 is a family of LLMs. The model is quantized to w4a16 (4-bit weights and 16-bit activations) and part of the model is quantized to w8a16 (8-bit weights and 16-bit activations) making it suitable for on-device deployment. This variant uses Self Speculative Decoding (SSD), inference acceleration solution that achieves on-target speed up with guaranteed output accuracy identical to the base model. Choose this variant over llama_v3_2_3b_instruct for faster token generation on supported devices.

This is based on the implementation of Llama-v3.2-3B-Instruct-SSD found [here](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/).
This repository contains scripts for optimized on-device export suitable to run on Qualcomm® devices. More details on model performance across various devices, can be found [here](https://aihub.qualcomm.com/models/llama_v3_2_3b_instruct_ssd).

Qualcomm AI Hub Models uses [Qualcomm AI Hub Workbench](https://workbench.aihub.qualcomm.com) to compile, profile, and evaluate this model. [Sign up](https://myaccount.qualcomm.com/signup) to run these models on a hosted Qualcomm® device.

## Quick Start

Use our lightweight command-line interface to inspect Llama-v3.2-3B-Instruct-SSD:

```bash
pip install qai_hub_models_cli # (the CLI is also available with the qai-hub-models package)

# Inspect the model's metadata
qai-hub-models info Llama-v3.2-3B-Instruct-SSD

# Print performance and accuracy metrics
qai-hub-models perf Llama-v3.2-3B-Instruct-SSD
qai-hub-models numerics Llama-v3.2-3B-Instruct-SSD

# Pre-exported assets are not available to download for this model due to
# licensing restrictions. Continue to the next section to export it yourself.
```
See the [CLI README](../../../../cli/README.md)
for the full list of commands and filters.

## Deploying Llama-v3.2-3B-Instruct-SSD on-device

Follow the [GenieX quickstart](https://geniex.aihub.qualcomm.com/en/get-started/quickstart) to install GenieX and deploy the model on a target device.

You'll need to export the model artifact using the steps below, then follow [Run a Local Model with GenieX](https://geniex.aihub.qualcomm.com/en/run/cli/quickstart/#run-a-local-model).

See the [LLM-on-Genie](https://github.com/qualcomm/ai-hub-apps/tree/main/tutorials/llm_on_genie) tutorial to run with the Genie runtime. Note: Genie support will be deprecated soon.


## Export

### Setup
#### 1. Install the package
Install the base package, then use the `qai-hub-models` CLI to install this
recipe's dependencies:
```bash
# NOTE: 3.11 <= PYTHON_VERSION < 3.14 is supported.
pip install qai-hub-models
qai-hub-models install llama_v3_2_3b_instruct_ssd
```
For llama_v3_2_3b_instruct_ssd, some additional functionality can be faster or is available
only with a GPU on the host machine.

- 🟢 Exporting the model for on-device deployment (GPU not required)
- 🟡 Running the demo (GPU recommended for speed, but not required)
- 🟡 Running evaluation (GPU recommended for speed, but not required)
- 🔴 Quantizing the model (GPU required)

If you are quantizing your own variant of llama_v3_2_3b_instruct_ssd, a dedicated CUDA enabled
GPU (40 GB VRAM for 3B models to 80 GB VRAM for 8B models) is recommended. A GPU
can also increase the speed of evaluation and demo of your quantized model
significantly but is not strictly required. The CLI auto-detects CUDA and installs
the GPU-flavored dependencies (e.g. the AIMET ONNX wheel) when available.

#### 2. Configure Qualcomm® AI Hub Workbench
Sign-in to [Qualcomm® AI Hub Workbench](https://workbench.aihub.qualcomm.com/) with your
Qualcomm® ID. Once signed in navigate to `Account -> Settings -> API Token`.

With this API token, you can configure your client to run models on the cloud
hosted devices.
```bash
qai-hub configure --api_token API_TOKEN
```
Navigate to [docs](https://workbench.aihub.qualcomm.com/docs/) for more information.

### Verify with CLI Demo
Run the following simple CLI demo to verify the model is working end to end:

```bash
qai-hub-models demo llama_v3_2_3b_instruct_ssd
```
More details on the CLI tool can be found with the `--help` option. See
[demo.py](demo.py) for sample usage of the model including pre/post processing
scripts. Please refer to our [general instructions on using
models](../../../#getting-started) for more usage instructions.

### Export the model artifact
To run the model on Qualcomm® devices, you must export the model for use with an edge runtime such as
TensorFlow Lite, ONNX Runtime, or Qualcomm AI Engine Direct.
Export the pre-quantized model (published on AI Hub) for on-device deployment:
```bash
qai-hub-models export llama_v3_2_3b_instruct_ssd --checkpoint DEFAULT_W4A16
```
`--checkpoint` also accepts `DEFAULT` (the model's default precision).

Optionally, quantize your own variant first and export the resulting checkpoint:
```bash
python -m qai_hub_models.models.llama_v3_2_3b_instruct_ssd.quantize --precision w4a16 --output-dir ./quantized_checkpoint
qai-hub-models export llama_v3_2_3b_instruct_ssd --checkpoint ./quantized_checkpoint
```
Additional options are documented with the `--help` option.

## License
* The license for the original implementation of Llama-v3.2-3B-Instruct-SSD can be found
  [here](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/blob/main/LICENSE.txt).

## References
* [LLaMA: Open and Efficient Foundation Language Models](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md)
* [Source Model Implementation](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/)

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
