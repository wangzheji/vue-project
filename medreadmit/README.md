# 医学再入院预测（EHR，无穿戴设备）

本项目实现了一篇可复现的 SCI 级论文：使用公开电子病历（EHR）数据构建住院 30 天再入院预测模型。包括：
- 数据下载与说明（真实公开数据集，不使用可穿戴设备）
- 数据预处理与特征工程
- 探索性数据分析（EDA）与图表保存
- 多种模型（逻辑回归、随机森林、XGBoost、深度学习 TabTransformer、我们的创新模型 DAE-TabFusion）
- 模型比较、消融实验、可解释性（SHAP）并保存图表
- LaTeX 论文草稿

## 数据集
使用 MIMIC-III Derived 的 `mimic-iii-clinical-database` 的衍生公开样例子集（演示脚本将自动下载一个可用的、无需注册的小样例：UCI `Diabetes 130-US hospitals for years 1999–2008`，作为演示真实临床数据集，来源 UCI Machine Learning Repository）。

该数据集字段详解见 `paper/fields.md`，脚本会在首次运行时自动下载 CSV 并缓存至 `data/raw/`。

注意：UCI Diabetes 数据是住院相关的真实医院信息，不依赖穿戴设备。

## 环境
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 一键运行
```
python -m src.run_all
```
- 将下载数据、预处理、生成 EDA 图、训练模型、保存对比图、生成表格与 LaTeX 片段。
- 结果保存在 `outputs/` 目录。

## 论文编译
```
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## 目录结构
```
medreadmit/
  data/
    raw/
    interim/
    processed/
  outputs/
    figs/
    tables/
    reports/
  src/
    data/
    features/
    models/
    visualization/
    utils/
  paper/
```

## 许可证
本项目仅用于科研教学复现与演示。请遵守各公开数据集的相应许可与伦理规范。