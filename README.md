# WT-LLM: Code and Artifact Release

[中文版](./README_zh.md) | **English**

This repository corresponds to our paper submitted to IEEE GLOBECOM 2026: Wavelet-Enhanced Representation Alignment for Channel Prediction with Large Language Models.

We currently provide a partial release of the project artifacts, including selected code, configuration files, evaluation scripts, and experimental results, to facilitate reproducibility and transparency during the review period.

The model checkpoints are not included in the current release. They are being cleaned, verified, and prepared for public hosting. We plan to release the full implementation and all checkpoints upon acceptance/publication.

The current release may include:
- source code for the main method and evaluation pipeline;
- configuration files for the reported experiments;
- scripts for data processing and result evaluation;
- experimental logs, result files, or summarized outputs;
- instructions for reproducing the available results.

The full release will include:
- complete training and evaluation code;
- environment setup instructions;
- dataset preparation instructions;
- commands for reproducing the main experimental results;
- all model checkpoints, where applicable and permitted.

### Repository Status

| Component | Status |
|---|---|
| Source code | Partially released |
| Evaluation scripts | Released |
| Configuration files | Released |
| Experimental results | Released |
| Model checkpoints | To be released later |
| Full reproduction instructions | To be released later |

## Repository Structure

```text
.
├── checkpoints/            # Model checkpoints and training history logs
├── compared_models/        # Baseline models (GRU, Informer, LSTM, LLM4CP, etc.)
├── results/                # Experimental results and evaluation outputs
├── utils/                  # Utility functions (evaluation, IO, plotting, training)
├── csi_dataset.py          # Dataset loading and processing script
├── fair_evaluation_unified.py # Unified evaluation pipeline
├── model_evaluation.py     # Main script for evaluating models
├── model_training.py       # Main script for training models
├── result_visualization.py # Script for generating result figures
├── requirements.txt        # Python environment dependencies
└── *.sh                    # Shell scripts for training and visualization (train_model.sh, etc.)
```
*(Note: Some directories like the full dataset or intermediate test pages may have been omitted from this tree for clarity.)*

## Acknowledgments

This project is built upon the foundation of [SCA-LLM](https://github.com/hele082/SCA-LLM), which is licensed under the MIT License. We sincerely thank the authors for their open-source contribution.

