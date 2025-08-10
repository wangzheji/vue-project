# 医学预测模型（UCI 心脏病数据集）

本项目复现论文中的全部实验流程：
- 自动下载并解析 UCI Cleveland 心脏病数据集（非可穿戴设备来源数据）
- 数据清洗、缺失值处理、EDA 图表输出
- 训练多种模型：Logistic Regression、RandomForest、XGBoost、MLP 以及全新的 DC-MLP（对比自监督预训练 + 微调 + 温度校准）
- 性能评估（AUROC、AUPRC、F1、Accuracy、Brier 等）与可视化（ROC/PR、校准曲线、混淆矩阵、对比柱状图）
- 可解释性（XGBoost 的 SHAP 重要性图）

## 快速开始

1. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. 运行实验流水线（将自动下载数据并生成所有图表与结果）

```bash
python run_pipeline.py
```

3. 输出说明
- 图表输出：`figures/`
- 指标表格：`outputs/metrics.csv`
- 训练日志：`outputs/train_log.txt`
- 论文草稿：`paper/paper.md`

## 数据来源
- UCI Machine Learning Repository: Heart Disease Data Set（Cleveland 子集）
- 链接：`https://archive.ics.uci.edu/ml/datasets/heart+Disease`
- 原始数据文件：`processed.cleveland.data`

## 重要说明
- 本项目仅使用临床结构化数据，不使用可移动穿戴设备或随身携带设备获取的数据。
- 代码中的创新模型 DC-MLP 使用对比自监督预训练（基于特征随机丢弃与噪声增强）+ 监督微调，并结合温度校准与代价敏感阈值优化，确保可复现与可扩展。