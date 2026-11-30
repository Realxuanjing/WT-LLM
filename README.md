# WT-LLM: Code and Artifact Release

[中文版](./README_zh.md) | **English**

This repository corresponds to the experiments for our paper submitted to IEEE GLOBECOM 2026: *Wavelet-Enhanced Representation Alignment for Channel Prediction with Large Language Models*.

This release provides the code and artifacts used to reproduce the reported WT-LLM results, including source code, configuration files, training/evaluation scripts, plotting utilities, and saved experimental results.

Please download the dataset from the links below and place model checkpoints under `checkpoints/` when they are available.

The current release includes:
- source code for the WT-LLM method and evaluation pipeline;
- baseline model code and experiment configuration files;
- scripts for artifact checking, training, evaluation, and result plotting;
- saved experimental result files for regenerating figures;
- instructions for reproducing the reported results and extending the model set.

### Repository Status

| Component | Status |
|---|---|
| Source code | Released |
| Training scripts | Released |
| Evaluation scripts | Released |
| Configuration files | Released |
| Experimental results | Released |
| Dataset | External download from SCA-LLM |
| Model checkpoints | Place under `checkpoints/` when available |
| Reproduction instructions | Released |

## Repository Structure

```text
.
├── checkpoints/              # Model checkpoints and training history logs
├── compared_models/          # Baseline models (GRU, Informer, LSTM, LLM4CP, SCA-LLM, etc.)
├── proposed_models/          # WT-LLM model and ablation variants
├── channel_data/             # CSI datasets, if available locally
├── experiments/              # Experiment and plotting manifests
├── figures/                  # Original and regenerated figures
├── results/                  # Experimental results and evaluation outputs
├── scripts/                  # Artifact checking, batch evaluation, and plotting helpers
├── utils/                    # Utility functions for evaluation, IO, plotting, and training
├── csi_dataset.py            # Dataset loading and processing script
├── model_evaluation.py       # Main script for evaluating one model checkpoint
├── model_training.py         # Main script for training one model
├── result_visualization.py   # Script for generating result figures
├── requirements.txt          # Python environment dependencies
└── *.sh                      # One-click shell scripts for training, evaluation, and plotting
```

*(Note: Some directories like the full dataset or intermediate temporary files may be omitted from the public release for clarity and size.)*

## Setup

Create or activate a Python environment with PyTorch, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

This repository uses the CSI dataset released by [SCA-LLM](https://github.com/hele082/SCA-LLM/). Please download the dataset from one of the following links:

**[>> Google Drive <<](https://drive.google.com/file/d/1fZbpsHKDjFYntIostH2jFfX1wC_OUUdj/view?usp=sharing)**

**[>> Baidu Net Disk <<](https://pan.baidu.com/s/1_Ynj3kZ3IvvCkQOXTvwyWA?pwd=scal)**

After downloading, place the files with the following layout:

```text
channel_data/2.4GHz/UMa_NLOS/2.4GHz_UMa_Train.mat
channel_data/2.4GHz/UMa_NLOS/2.4GHz_UMa_Test.mat
channel_data/2.4GHz/UMi_NLOS/2.4GHz_UMi_Train.mat
channel_data/2.4GHz/UMi_NLOS/2.4GHz_UMi_Test.mat
```

WT-LLM loads GPT-2 through Hugging Face Transformers by default. For offline use, put the downloaded GPT-2 files under a local directory and set `WT_LLM_GPT2_DIR`, for example `WT_LLM_GPT2_DIR=/path/to/gpt2-cache`.

## Check Files

Before running evaluation or plotting, check whether required datasets, checkpoints, and result files exist:

```bash
python scripts/check_artifacts.py --suite all
```

If checkpoints are not present, the command prints the exact missing `.pth` paths. Original results under `results/` are kept unchanged; recomputed outputs are written to `results/recomputed/`.

## Run Evaluation

To evaluate all runnable experiments with multiple GPUs:

```bash
bash evaluate_all.sh
```

Useful environment variables:

```bash
PYTHON=python GPUS=0,1,2,3 WORKERS=8 bash evaluate_all.sh
SUITE=baseline SCENARIO=uma GPUS=0,1 WORKERS=4 bash evaluate_all.sh
DRY_RUN=1 bash evaluate_all.sh
```

You can also run a single suite with the Python helper:

```bash
python scripts/run_evaluation.py --suite main --device cuda:0
python scripts/run_evaluation.py --suite baseline --device cuda:0
python scripts/run_evaluation.py --suite ablation --device cuda:0
```

The main paper setting is `seq_len=24`, `pred_len=6`.

## Train and Evaluate One Model

Train one model with `model_training.py`:

```bash
python model_training.py \
  --model_class proposed_models.wt_llm.WTLLM_original \
  --seq_len 24 \
  --pred_len 6 \
  --train_file channel_data/2.4GHz/UMa_NLOS/2.4GHz_UMa_Train.mat \
  --save_dir checkpoints/new_runs \
  --device cuda:0
```

Evaluate one checkpoint with `model_evaluation.py`:

```bash
python model_evaluation.py \
  --model_path checkpoints/new_runs/your_checkpoint.pth \
  --model_class proposed_models.wt_llm.WTLLM_original \
  --data_file_path channel_data/2.4GHz/UMa_NLOS/2.4GHz_UMa_Test.mat \
  --seq_len 24 \
  --pred_len 6 \
  --output_dir results/recomputed/single_model \
  --device cuda:0
```

## Add a New Model

To add another model:

1. Add the model implementation under `proposed_models/` or `compared_models/`.
2. Implement a PyTorch `nn.Module` whose `forward()` accepts CSI history with shape `[batch, seq_len, feature_size]` and returns predictions with shape `[batch, pred_len, feature_size]`.
3. Train or evaluate it using the full import path, for example `my_models.my_model.MyModel`.
4. To include it in batch evaluation or plotting, add an entry to `experiments/experiments.json` and, if needed, `experiments/plot_groups.json`.

## Generate Figures

Use saved JSON results to regenerate figures:

```bash
bash plot_all.sh
```

For a dry run or a specific plot group:

```bash
DRY_RUN=1 bash plot_all.sh
GROUP=baseline_uma bash plot_all.sh
GROUP=baseline_umi bash plot_all.sh
GROUP=ablation_uma bash plot_all.sh
```

Available groups are listed in `experiments/plot_groups.json`.

## Optional Training

Training all listed models is available through:

```bash
bash train_all.sh
```

The training script saves new checkpoints under `checkpoints/trained/<timestamp>/` and logs under `results/training_logs/<timestamp>/`, so released checkpoints and original results are not overwritten.

Common overrides:

```bash
PYTHON=python DEVICE=cuda:0 EPOCHS=500 bash train_all.sh
DRY_RUN=1 bash train_all.sh
```

To run the full training, evaluation, and plotting pipeline:

```bash
bash run_full_pipeline.sh
```

For artifact reproduction using existing checkpoints without retraining:

```bash
RUN_TRAIN=0 bash run_full_pipeline.sh
```

## Acknowledgments

This project is built upon the foundation of [SCA-LLM](https://github.com/hele082/SCA-LLM), which is licensed under the MIT License. We sincerely thank the authors for their open-source contribution.
