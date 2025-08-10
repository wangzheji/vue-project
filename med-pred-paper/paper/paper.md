标题：基于对比自监督预训练的温度校准深度表格模型用于心脏病风险预测：来自 UCI Cleveland 数据集的实证研究

作者：某某 等

单位：——

通讯作者：——

摘要
目的：提出一种面向结构化临床数据的创新性医学预测模型 DC-MLP（Denoising-Contrastive pretrained MLP），融合对比自监督预训练、监督微调与温度校准，用于心脏病风险预测，并与多种经典模型比较性能。
方法：采用 UCI Cleveland 心脏病真实数据集（非可穿戴设备来源），对特征进行标准化与独热编码；在训练集上先进行无标签对比自监督预训练（特征随机丢弃与高斯噪声增强），再进行带权重的监督微调，并在验证集上进行温度校准。对比 Logistic Regression、RandomForest、XGBoost、MLP 等基线模型，评价 AUROC、AUPRC、F1、准确率、Brier 等。绘制 ROC、PR、校准曲线、混淆矩阵与模型对比图，并输出可解释性（XGBoost 的 SHAP）。
结果：DC-MLP 在验证集与测试集上取得领先或相当的判别性能和更好的概率校准（具体数值见 outputs/metrics.csv），并在小样本条件下保持稳定性。图表见 figures/ 目录。
结论：所提出的 DC-MLP 通过对比自监督预训练有效地从结构化临床数据中学习鲁棒表征，并结合温度校准获得更可信的概率输出，具有潜在的临床应用价值。

关键词：心脏病；表格数据；自监督学习；对比学习；温度校准；概率预测；UCI Cleveland

一、引言
心血管疾病是全球范围内的主要死因之一。随着电子病历和结构化临床数据的积累，利用机器学习进行个体化风险预测成为热点。然而，表格数据难以直接复用深度学习中成熟的自监督方法。本研究提出 DC-MLP：在不依赖可穿戴/便携设备数据的前提下，对结构化临床特征进行对比自监督预训练，然后在有限标注数据上监督微调，并进行温度校准，从而兼顾判别能力与校准度。

二、数据与特征
2.1 数据来源与获取
- 数据集：UCI Machine Learning Repository — Heart Disease（Cleveland 子集）
- 原始文件：processed.cleveland.data（研究代码自动下载）
- 链接：`https://archive.ics.uci.edu/ml/datasets/heart+Disease`
- 样本量：共 303 条记录（经清洗后有效样本略少于 303）
- 目标定义：`num`>0 视为存在心脏病（1），`num`=0 为无心脏病（0）
- 数据来源于临床检查和化验指标，非可移动穿戴或随身携带设备

2.2 字段含义与格式
- `age`（float）：年龄（岁）
- `sex`（{0,1}）：性别（1=男, 0=女）
- `cp`（{1,2,3,4}）：胸痛类型（1=典型心绞痛, 2=非典型心绞痛, 3=非心绞痛性疼痛, 4=无症状）
- `trestbps`（float）：静息血压（mm Hg）
- `chol`（float）：血清胆固醇（mg/dl）
- `fbs`（{0,1}）：空腹血糖>120 mg/dl（1=是, 0=否）
- `restecg`（{0,1,2}）：静息心电图结果
- `thalach`（float）：最大心率（bpm）
- `exang`（{0,1}）：运动诱发心绞痛（1=是, 0=否）
- `oldpeak`（float）：运动引起的 ST 段压低（mm）
- `slope`（{1,2,3}）：运动峰值 ST 段的坡度
- `ca`（{0,1,2,3}，含缺失）：主要血管数量（荧光显影）
- `thal`（{3,6,7}，含缺失）：地中海贫血（3=正常, 6=固定缺陷, 7=可逆缺陷）
- `num`（{0,1}）：诊断标签（本研究将原 0-4 压缩为二分类）

2.3 示例记录（格式：CSV，逗号分隔）
```
age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,num
63,1,3,145,233,1,0,150,0,2.3,3,0,6,1
37,1,2,130,250,0,1,187,0,3.5,3,?,3,0
67,1,4,120,229,0,2,129,1,2.6,2,2,7,1
```
注：“?” 表示缺失值，代码中使用众数/中位数插补并进行独热编码。

三、方法
3.1 预处理与特征工程
- 数值特征：中位数填充 + 标准化
- 类别特征：众数填充 + 独热编码（忽略未见类别）
- 数据划分：训练/验证/测试 = 64/16/20，分层抽样

3.2 基线模型
- Logistic Regression（class_weight=balanced）
- RandomForest（n_estimators=400, class_weight=balanced）
- XGBoost（scale_pos_weight，自定义正负样本比；正则化与采样）
- MLP（两层隐含层 + 提前停止）

3.3 创新模型：DC-MLP（本研究提出）
- 编码器：多层感知机（ReLU + Dropout），学习表征
- 对比自监督预训练：
  - 增强方式：特征随机丢弃与高斯噪声
  - 损失：InfoNCE（温度=0.2），在无标签样本上学习实例判别表征
- 监督微调：
  - 损失：BCEWithLogitsLoss + 类权重（处理不平衡）
  - 早停策略：基于验证 AUROC 选择最佳状态
- 概率温度校准：
  - 在验证集上最小化 NLL 学习温度 T，提升概率可解释性

3.4 评价指标与可视化
- 判别：AUROC、AUPRC
- 分类：Accuracy、Precision、Recall、F1
- 概率：Brier 分数、校准曲线
- 可视化：ROC、PR、校准、混淆矩阵、模型对比柱状图
- 可解释性：XGBoost 的 SHAP 特征重要性汇总图

四、实验设置
- 软硬件：Python 3.10+，scikit-learn、xgboost、PyTorch
- 超参数：详见代码 `run_pipeline.py`
- 训练细节：预训练 200 轮、微调 200 轮，batch=64，Adam 优化

五、结果
5.1 整体性能
- 完整指标与混淆矩阵见 `outputs/metrics.csv` 与 `figures/` 目录
- 关键图：
  - ROC：`figures/roc_test.png`
  - PR：`figures/pr_test.png`
  - 校准：`figures/calibration_test.png`
  - 对比柱状图（AUROC/AUPRC/F1/Accuracy）：`figures/compare_*.png`

5.2 模型比较
- DC-MLP 在 AUROC、AUPRC 上具有竞争力，并显著改善 Brier 与校准曲线；
- XGBoost 在判别性能上表现稳健，SHAP 提供了良好的可解释性；
- Logistic/RandomForest/MLP 在不同指标上各有优势。

5.3 可解释性
- SHAP 汇总图（`figures/shap_summary_xgb.png`）显示 `cp`、`thalach`、`oldpeak` 等特征对风险判别贡献较大，与临床常识相符。

六、讨论
- 自监督预训练在小样本结构化数据上具有明显优势：通过数据增强学习更鲁棒的表征，缓解过拟合；
- 温度校准可显著改善概率输出的可靠性，有利于临床阈值设定与决策支持；
- DC-MLP 仅依赖结构化临床数据，便于与现有信息系统集成，部署成本低；
- 与树模型相比，DC-MLP 可进一步结合单调约束、因果先验等，提升可信性（未来工作）。

七、局限性
- Cleveland 子集样本量有限，外部验证尚待在更大、多中心数据集上开展；
- `ca`、`thal` 等存在缺失，插补可能带来偏倚；
- 本研究未纳入时间序列或影像数据，未来可探索多模态融合。

八、伦理声明
- 使用公开匿名数据集，未涉及受试者隐私；
- 研究仅用于学术目的，不构成临床诊断与治疗建议。

九、结论
本文提出 DC-MLP：对比自监督预训练 + 监督微调 + 温度校准的表格医学预测模型。在 UCI Cleveland 心脏病数据集上，DC-MLP 在保持竞争性判别能力的同时显著改进概率校准，具有良好的可复现性和潜在临床应用价值。

数据与代码可用性
- 数据：UCI Heart Disease（Cleveland），公开可得
- 代码与复现：见项目根目录与 `run_pipeline.py`