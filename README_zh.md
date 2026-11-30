# WT-LLM: 代码与实验产物发布

**中文** | [English](./README.md)

本仓库对应我们投稿至 IEEE GLOBECOM 2026 的论文实验：*Wavelet-Enhanced Representation Alignment for Channel Prediction with Large Language Models*。

当前版本提供复现 WT-LLM 已报告结果所需的代码与实验产物，包括源代码、配置文件、训练/评估脚本、画图工具和已保存的实验结果。

请按下方链接下载数据集；模型 checkpoint 可在提供后放置到 `checkpoints/` 目录下。

当前版本包括：
- WT-LLM 主方法和评估流程相关源代码；
- baseline 模型代码和实验配置文件；
- 用于检查文件、训练、模型评估和结果画图的脚本；
- 可用于重新生成图像的已保存实验结果；
- 复现已报告结果以及扩展新模型的说明。

### 仓库状态

| 组件 | 状态 |
|---|---|
| 源代码 | 已发布 |
| 训练脚本 | 已发布 |
| 评估脚本 | 已发布 |
| 配置文件 | 已发布 |
| 实验结果 | 已发布 |
| 数据集 | 使用 SCA-LLM 提供的外部下载链接 |
| 模型 checkpoint | 获取后放置到 `checkpoints/` |
| 复现说明 | 已发布 |

## 仓库结构

```text
.
├── checkpoints/              # 模型 checkpoint 和训练历史日志
├── compared_models/          # Baseline 模型（GRU、Informer、LSTM、LLM4CP、SCA-LLM 等）
├── proposed_models/          # WT-LLM 主模型和消融模型
├── channel_data/             # 本地 CSI 数据集目录
├── experiments/              # 实验和画图 manifest
├── figures/                  # 原始图和重新生成的图
├── results/                  # 实验结果和重新评估输出
├── scripts/                  # 文件检查、批量评估和画图辅助脚本
├── utils/                    # 评估、IO、画图和训练工具函数
├── csi_dataset.py            # 数据加载和处理脚本
├── model_evaluation.py       # 单个 checkpoint 的主评估脚本
├── model_training.py         # 单个模型的主训练脚本
├── result_visualization.py   # 结果画图脚本
├── requirements.txt          # Python 环境依赖
└── *.sh                      # 训练、评估和画图的一键 shell 脚本
```

*(说明：公开版本中可能会省略完整数据集或临时中间文件，以控制仓库大小并保持结构清晰。)*

## 环境配置

先创建或激活包含 PyTorch 的 Python 环境，然后安装依赖：

```bash
pip install -r requirements.txt
```

## 数据集

本仓库使用 [SCA-LLM](https://github.com/hele082/SCA-LLM/) 发布的 CSI 数据集。请从以下任一链接下载：

**[>> Google Drive <<](https://drive.google.com/file/d/1fZbpsHKDjFYntIostH2jFfX1wC_OUUdj/view?usp=sharing)**

**[>> Baidu Net Disk <<](https://pan.baidu.com/s/1_Ynj3kZ3IvvCkQOXTvwyWA?pwd=scal)**

下载后请按如下目录结构放置：

```text
channel_data/2.4GHz/UMa_NLOS/2.4GHz_UMa_Train.mat
channel_data/2.4GHz/UMa_NLOS/2.4GHz_UMa_Test.mat
channel_data/2.4GHz/UMi_NLOS/2.4GHz_UMi_Train.mat
channel_data/2.4GHz/UMi_NLOS/2.4GHz_UMi_Test.mat
```

WT-LLM 默认通过 Hugging Face Transformers 加载 GPT-2。如果需要离线使用，可以将下载好的 GPT-2 文件放在本地目录中，并设置 `WT_LLM_GPT2_DIR`，例如 `WT_LLM_GPT2_DIR=/path/to/gpt2-cache`。

## 检查文件

运行评估或画图前，先检查所需数据、checkpoint 和结果文件是否存在：

```bash
python scripts/check_artifacts.py --suite all
```

如果缺少 checkpoint，该命令会打印具体缺失的 `.pth` 路径。原始结果保存在 `results/` 下不会被覆盖；重新评估的输出会写入 `results/recomputed/`。

## 运行评估

使用多 GPU 评估所有可运行实验：

```bash
bash evaluate_all.sh
```

常用环境变量：

```bash
PYTHON=python GPUS=0,1,2,3 WORKERS=8 bash evaluate_all.sh
SUITE=baseline SCENARIO=uma GPUS=0,1 WORKERS=4 bash evaluate_all.sh
DRY_RUN=1 bash evaluate_all.sh
```

也可以直接用 Python 辅助脚本运行某一类实验：

```bash
python scripts/run_evaluation.py --suite main --device cuda:0
python scripts/run_evaluation.py --suite baseline --device cuda:0
python scripts/run_evaluation.py --suite ablation --device cuda:0
```

论文中的主要设置为 `seq_len=24`、`pred_len=6`。

## 训练和测试单个模型

使用 `model_training.py` 训练单个模型：

```bash
python model_training.py \
  --model_class proposed_models.wt_llm.WTLLM_original \
  --seq_len 24 \
  --pred_len 6 \
  --train_file channel_data/2.4GHz/UMa_NLOS/2.4GHz_UMa_Train.mat \
  --save_dir checkpoints/new_runs \
  --device cuda:0
```

使用 `model_evaluation.py` 测试单个 checkpoint：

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

## 添加新模型

如需添加其他模型：

1. 将模型实现放在 `proposed_models/` 或 `compared_models/` 下。
2. 模型应实现 PyTorch `nn.Module`，其中 `forward()` 接收形状为 `[batch, seq_len, feature_size]` 的历史 CSI，并输出形状为 `[batch, pred_len, feature_size]` 的预测结果。
3. 训练或测试时通过完整导入路径指定模型，例如 `my_models.my_model.MyModel`。
4. 如需加入批量评估或画图流程，请在 `experiments/experiments.json` 中添加实验条目，并按需更新 `experiments/plot_groups.json`。

## 生成图像

使用已有 JSON 结果重新生成图像：

```bash
bash plot_all.sh
```

只查看命令或生成指定图组：

```bash
DRY_RUN=1 bash plot_all.sh
GROUP=baseline_uma bash plot_all.sh
GROUP=baseline_umi bash plot_all.sh
GROUP=ablation_uma bash plot_all.sh
```

可用图组见 `experiments/plot_groups.json`。

## 可选训练

训练所有列出的模型：

```bash
bash train_all.sh
```

训练脚本会将新 checkpoint 保存到 `checkpoints/trained/<timestamp>/`，将训练日志保存到 `results/training_logs/<timestamp>/`，不会覆盖已发布 checkpoint 和原始结果。

常用覆盖参数：

```bash
PYTHON=python DEVICE=cuda:0 EPOCHS=500 bash train_all.sh
DRY_RUN=1 bash train_all.sh
```

如需一键完成训练、评估和画图：

```bash
bash run_full_pipeline.sh
```

如果只想用已有 checkpoint 复现实验产物，不重新训练：

```bash
RUN_TRAIN=0 bash run_full_pipeline.sh
```

## 致谢

本项目基于 [SCA-LLM](https://github.com/hele082/SCA-LLM) 的开源工作构建，该项目采用 MIT License。我们诚挚感谢原作者的开源贡献。
