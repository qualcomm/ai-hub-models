# [Qwen3-Embedding-0.6B: Text embeddings from Qwen3 for retrieval and semantic similarity](https://aihub.qualcomm.com/models/qwen3_embedding_0_6b)

Qwen3-Embedding-0.6B is a 0.6B-parameter text embedding model that produces high-quality 1024-dimensional embeddings for retrieval, semantic similarity, and classification tasks.

This is based on the implementation of Qwen3-Embedding-0.6B found [here](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).
This repository contains scripts for optimized on-device export suitable to run on Qualcomm® devices. More details on model performance across various devices, can be found [here](https://aihub.qualcomm.com/models/qwen3_embedding_0_6b).

Qualcomm AI Hub Models uses [Qualcomm AI Hub Workbench](https://workbench.aihub.qualcomm.com) to compile, profile, and evaluate this model. [Sign up](https://myaccount.qualcomm.com/signup) to run these models on a hosted Qualcomm® device.

## Quick Start

Use our lightweight command-line interface to inspect and download Qwen3-Embedding-0.6B:

```bash
pip install qai_hub_models_cli # (the CLI is also available with the qai-hub-models package)

# Inspect the model and list the available download options
qai-hub-models info Qwen3-Embedding-0.6B

# Print performance and accuracy metrics
qai-hub-models perf Qwen3-Embedding-0.6B
qai-hub-models numerics Qwen3-Embedding-0.6B
```
See the [CLI README](../../../../cli/README.md)
for the full list of commands and filters.

## Deploying Qwen3-Embedding-0.6B on-device

Follow the [GenieX quickstart](https://geniex.aihub.qualcomm.com/en/get-started/quickstart) to install GenieX and deploy the model on a target device.


## License
* The license for the original implementation of Qwen3-Embedding-0.6B can be found
  [here](https://huggingface.co/datasets/choosealicense/licenses/blob/main/markdown/apache-2.0.md).

## References
* [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176)
* [Source Model Implementation](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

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
