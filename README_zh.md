# WT-LLM: 代码与相关材料

**中文版** | [English](./README.md)

本仓库对应我们投稿至 IEEE GLOBECOM 2026 的论文: Wavelet-Enhanced Representation Alignment for Channel Prediction with Large Language Models。

目前，我们先公开部分项目材料，包括部分代码、配置文件、评测脚本和实验结果，以便在审稿阶段提供一定的可复现性和透明度。

当前版本暂不包含模型 checkpoint。相关模型文件正在整理、校验，并准备公开。我们计划在论文接收后发布完整实现和所有 checkpoint。

当前版本包括：
- 主要方法和评测流程的源代码；
- 论文实验所使用的配置文件；
- 数据处理和结果评测脚本；
- 实验日志、结果文件或汇总结果；
- 复现当前已公开结果的说明。

完整版本将包括：
- 完整的训练与测试代码；
- 环境配置说明；
- 数据集准备说明；
- 复现主要实验结果的运行命令；
- 在条件允许的情况下，公开所有模型 checkpoint。


### 仓库状态

| 项目组件 | 当前状态 |
|---|---|
| 源代码 | 已公开部分 |
| 评测脚本 | 已公开 |
| 配置文件 | 已公开 |
| 实验结果 | 已公开 |
| 模型权重 (Checkpoints) | 后续公开 |
| 完整复现说明 |  后续公开 |

## 仓库结构 (Repository Structure)

```text
.
├── checkpoints/            # 模型权重 (Checkpoints) 与训练历史日志
├── compared_models/        # 对比基线模型 (GRU, Informer, LSTM, LLM4CP 等)
├── results/                # 实验结果与评估输出
├── utils/                  # 工具函数 (评估指标、文件读写、画图、训练辅助)
├── csi_dataset.py          # 数据集加载与预处理脚本
├── fair_evaluation_unified.py # 统一的公平评测流水线
├── model_evaluation.py     # 模型评估主脚本
├── model_training.py       # 模型训练主脚本
├── result_visualization.py # 结果可视化绘图脚本
├── requirements.txt        # Python 依赖项清单
└── *.sh                    # 用于自动化训练与可视化的 Shell 脚本 (train_model.sh 等)
```
*(注: 为了清晰起见，此处省略了部分完整数据集目录或中间测试文件夹。)*

## 致谢 (Acknowledgments)

本项目基于 [SCA-LLM](https://github.com/hele082/SCA-LLM) 进行，该项目采用 MIT 许可证。我们真诚地感谢原作者的开源贡献。
