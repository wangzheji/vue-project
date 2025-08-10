#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
整体可复现实验流水线脚本：
- 下载并解析 UCI Cleveland 心脏病数据集
- 数据清洗、划分与预处理
- EDA 图表（保存到 figures/）
- 训练基线模型与创新模型 DC-MLP（对比自监督预训练 + 微调 + 温度校准）
- 评估（AUROC、AUPRC、F1、Accuracy、Brier、混淆矩阵等）与可视化（ROC/PR/校准/对比柱状图）
- XGBoost 的 SHAP 可解释性分析
- 保存所有图片与结果（outputs/metrics.csv; outputs/train_log.txt）

注：本脚本仅使用结构化临床数据，不涉及可穿戴/便携设备。
"""

import os
import io
import json
import math
import time
import textwrap
import requests
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_recall_fscore_support,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

import scipy

# 第三方树模型与可解释性
from xgboost import XGBClassifier

# 深度学习（创新模型）
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# 可解释性（可选）
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


# ============ 基本路径 ============
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(PROJECT_ROOT, 'figures')
OUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
PAPER_DIR = os.path.join(PROJECT_ROOT, 'paper')
for d in [FIG_DIR, OUT_DIR, PAPER_DIR]:
    os.makedirs(d, exist_ok=True)

LOG_FPATH = os.path.join(OUT_DIR, 'train_log.txt')


def log(msg: str):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FPATH, 'a', encoding='utf-8') as f:
        f.write(line + "\n")


# ============ 数据集下载与解析 ============
UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
)

UCI_COLUMNS = [
    'age',        # 年龄（岁），数值
    'sex',        # 性别（1=男, 0=女），二元类别
    'cp',         # 胸痛类型（1~4），有序/类别
    'trestbps',   # 静息血压（mm Hg），数值
    'chol',       # 血清胆固醇（mg/dl），数值
    'fbs',        # 空腹血糖 > 120 mg/dl（1=是, 0=否），二元类别
    'restecg',    # 静息心电图结果（0/1/2），类别
    'thalach',    # 最大心率（bpm），数值
    'exang',      # 运动诱发心绞痛（1=是, 0=否），二元类别
    'oldpeak',    # 运动引起的 ST 段压低（mm），数值
    'slope',      # 运动峰值 ST 段的坡度（1/2/3），类别
    'ca',         # 主要血管数量（0~3）通过荧光显影，数值/类别，含缺失
    'thal',       # 地中海贫血（3=正常, 6=固定缺陷, 7=可逆缺陷），类别，含缺失
    'num',        # 诊断标签（0=无心脏病, 1~4=有心脏病）
]

CATEGORICAL_COLS = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
NUMERIC_COLS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
TARGET_COL = 'num'


def download_uci_heart(local_path: str) -> pd.DataFrame:
    """下载并读取 UCI Cleveland 心脏病数据，返回 DataFrame。
    - 自动处理缺失值符号 '?'
    - 将目标变量二值化：num>0 -> 1，否则 0
    """
    log("开始下载 UCI Cleveland 心脏病数据集...")
    resp = requests.get(UCI_URL, timeout=30)
    resp.raise_for_status()

    raw = resp.text
    with open(local_path, 'w', encoding='utf-8') as f:
        f.write(raw)

    # 读取
    df = pd.read_csv(local_path, header=None, names=UCI_COLUMNS)
    # 将 '?' 处理为 NaN
    df.replace('?', np.nan, inplace=True)

    # 转数值
    for c in UCI_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors='ignore')

    # 目标二值化
    df[TARGET_COL] = (df[TARGET_COL] > 0).astype(int)

    log(f"数据集维度: {df.shape}, 阳性占比: {df[TARGET_COL].mean():.3f}")
    return df


# ============ 预处理与特征工程 ============

def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """构建列变换器：
    - 数值列：中位数填充 + 标准化
    - 类别列：最频填充 + One-Hot
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_COLS),
            ('cat', categorical_transformer, CATEGORICAL_COLS)
        ]
    )
    return preprocessor


# ============ EDA 可视化 ============

def run_eda(df: pd.DataFrame):
    log("开始 EDA 并保存图表...")

    # 1) 目标分布
    plt.figure(figsize=(5,4))
    sns.countplot(x=TARGET_COL, data=df)
    plt.title('目标分布 (0=无心脏病, 1=有心脏病)')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'target_distribution.png'), dpi=200)
    plt.close()

    # 2) 数值列直方图
    for col in NUMERIC_COLS:
        plt.figure(figsize=(5,4))
        sns.histplot(df[col].astype(float), kde=True, bins=20)
        plt.title(f'{col} 分布')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f'hist_{col}.png'), dpi=200)
        plt.close()

    # 3) 类别列计数图
    for col in CATEGORICAL_COLS:
        plt.figure(figsize=(6,4))
        sns.countplot(x=col, data=df)
        plt.title(f'{col} 频数')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f'count_{col}.png'), dpi=200)
        plt.close()

    # 4) 数值列相关性热力图
    plt.figure(figsize=(6,5))
    corr = df[NUMERIC_COLS + [TARGET_COL]].astype(float).corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0)
    plt.title('数值特征与目标的相关性')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'correlation_heatmap.png'), dpi=200)
    plt.close()


# ============ 模型定义（基线） ============

def build_baseline_models(pos_weight: float) -> Dict[str, object]:
    """构建多个基线模型。
    pos_weight: 用于处理类不平衡（例如在 XGBoost 中作为 scale_pos_weight）
    """
    models = {}

    models['LogisticRegression'] = LogisticRegression(
        class_weight='balanced', max_iter=200, solver='lbfgs'
    )

    models['RandomForest'] = RandomForestClassifier(
        n_estimators=400, max_depth=None, min_samples_split=4,
        class_weight='balanced', random_state=42, n_jobs=-1
    )

    models['XGBoost'] = XGBClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        scale_pos_weight=pos_weight, objective='binary:logistic',
        eval_metric='logloss', n_jobs=-1, random_state=42
    )

    models['MLP'] = MLPClassifier(
        hidden_layer_sizes=(128, 64), activation='relu', alpha=1e-4,
        learning_rate_init=1e-3, batch_size=32, max_iter=200,
        early_stopping=True, random_state=42
    )

    return models


# ============ 创新模型：DC-MLP ============

class TabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray = None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = None if y is None else torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


def make_augment(x: torch.Tensor, feature_dropout: float = 0.1, noise_std: float = 0.01) -> torch.Tensor:
    """对比学习的数据增强：
    - 随机将部分特征置零（模拟缺失/鲁棒性）
    - 添加高斯噪声
    """
    mask = (torch.rand_like(x) > feature_dropout).float()
    x_aug = x * mask
    if noise_std > 0:
        x_aug = x_aug + torch.randn_like(x_aug) * noise_std
    return x_aug


class Encoder(nn.Module):
    """表格数据编码器（多层感知机）。"""
    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 128], dropout: float = 0.2):
        super().__init__()
        dims = [input_dim] + hidden_dims
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.ReLU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DCMLP(nn.Module):
    """Denoising-Contrastive pretrained MLP + Classification Head + Temperature Scaling"""
    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 128], dropout: float = 0.2):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dims, dropout)
        self.head = nn.Linear(hidden_dims[-1], 1)
        # 温度标定的可学习参数（初始化为 1.0）
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        h = self.encode(x)
        logits = self.head(h)
        return logits.squeeze(-1)

    def probability(self, x):
        # 应用温度缩放：logits / T
        T = torch.exp(self.log_temperature).clamp(min=1e-4, max=100.0)
        logits = self.forward(x) / T
        return torch.sigmoid(logits)


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """对比学习 InfoNCE 损失（简单实现）。
    z1, z2: 形状 (B, D)
    """
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    B = z1.size(0)
    representations = torch.cat([z1, z2], dim=0)  # (2B, D)
    similarity_matrix = torch.matmul(representations, representations.T)  # (2B, 2B)

    # 构建标签：正样本对为 (i, i+B) 与 (i+B, i)
    labels = torch.arange(B, device=z1.device)
    labels = torch.cat([labels + B, labels], dim=0)

    # 掩蔽自身相似度
    mask = torch.eye(2 * B, device=z1.device).bool()
    similarity_matrix = similarity_matrix / temperature
    similarity_matrix = similarity_matrix.masked_fill(mask, -9e15)

    loss = F.cross_entropy(similarity_matrix, labels)
    return loss


def train_dcmlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    pretrain_epochs: int = 200,
    finetune_epochs: int = 200,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = 'cpu',
) -> DCMLP:
    """训练 DC-MLP：先对比自监督预训练，再监督微调，最后温度标定。"""
    input_dim = X_train.shape[1]
    model = DCMLP(input_dim=input_dim).to(device)

    # ---------- 预训练（对比学习） ----------
    log("[DC-MLP] 开始对比自监督预训练...")
    train_ds = TabularDataset(X_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(pretrain_epochs):
        model.train()
        epoch_loss = 0.0
        for xb in train_loader:
            xb = xb.to(device)
            xa = make_augment(xb)
            xb2 = make_augment(xb)
            za = model.encode(xa)
            zb = model.encode(xb2)
            loss = info_nce_loss(za, zb)

            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 50 == 0:
            log(f"[DC-MLP][预训练] epoch {epoch+1}/{pretrain_epochs}, loss={epoch_loss/len(train_loader):.4f}")

    # ---------- 微调（监督学习） ----------
    log("[DC-MLP] 开始监督微调...")
    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # 使用加权 BCE/Focal Loss；这里简单使用 BCEWithLogitsLoss + 类权重
    pos_weight = (len(y_train) - y_train.sum()) / (y_train.sum() + 1e-8)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_auc = 0.0
    best_state = None

    for epoch in range(finetune_epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model.forward(xb)
            loss = criterion(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        # 验证集 AUROC
        model.eval()
        with torch.no_grad():
            probs = []
            ys = []
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                p = model.probability(xb)
                probs.append(p.cpu().numpy())
                ys.append(yb.cpu().numpy())
            probs = np.concatenate(probs)
            ys = np.concatenate(ys)
            auc = roc_auc_score(ys, probs)
        if auc > best_val_auc:
            best_val_auc = auc
            best_state = model.state_dict()
        if (epoch + 1) % 50 == 0:
            log(f"[DC-MLP][微调] epoch {epoch+1}/{finetune_epochs}, val AUROC={auc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # ---------- 温度标定（在验证集上最小化 NLL） ----------
    log("[DC-MLP] 开始温度标定...")
    model.eval()
    val_ds = TabularDataset(X_val, y_val)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    opt_T = torch.optim.LBFGS([model.log_temperature], lr=0.1, max_iter=50)

    def nll_obj():
        def closure():
            opt_T.zero_grad()
            nll = 0.0
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                p = model.probability(xb)
                # 避免数值问题
                p = torch.clamp(p, 1e-6, 1 - 1e-6)
                nll_batch = - (yb * torch.log(p) + (1 - yb) * torch.log(1 - p)).mean()
                nll = nll + nll_batch
            nll = nll / len(val_loader)
            nll.backward()
            return nll
        return closure

    opt_T.step(nll_obj())
    log(f"[DC-MLP] 标定后温度 T = {float(torch.exp(model.log_temperature).detach().cpu()):.3f}")

    return model


# ============ 评估与可视化 ============

def evaluate_and_plot(
    name_to_proba: Dict[str, np.ndarray],
    y_true: np.ndarray,
    save_prefix: str = 'test'
) -> pd.DataFrame:
    """根据各模型预测概率进行评估，并绘制 ROC/PR/校准/混淆矩阵与对比柱状图。"""
    metrics_rows = []

    # ROC 曲线
    plt.figure(figsize=(6,5))
    for name, proba in name_to_proba.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUROC={auc:.3f})")
    plt.plot([0,1], [0,1], 'k--', label='随机')
    plt.xlabel('1-特异度 (FPR)')
    plt.ylabel('灵敏度 (TPR)')
    plt.title('ROC 曲线（测试集）')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'roc_{save_prefix}.png'), dpi=200)
    plt.close()

    # PR 曲线
    plt.figure(figsize=(6,5))
    for name, proba in name_to_proba.items():
        prec, rec, _ = precision_recall_curve(y_true, proba)
        auprc = average_precision_score(y_true, proba)
        plt.plot(rec, prec, label=f"{name} (AUPRC={auprc:.3f})")
    baseline = y_true.mean()
    plt.hlines(baseline, 0, 1, colors='k', linestyles='--', label=f'基线={baseline:.3f}')
    plt.xlabel('召回率')
    plt.ylabel('精确率')
    plt.title('PR 曲线（测试集）')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'pr_{save_prefix}.png'), dpi=200)
    plt.close()

    # 校准曲线与 Brier 分数
    plt.figure(figsize=(6,5))
    for name, proba in name_to_proba.items():
        frac_pos, mean_pred = calibration_curve_smooth(y_true, proba, n_bins=10)
        brier = brier_score_loss(y_true, proba)
        plt.plot(mean_pred, frac_pos, marker='o', label=f"{name} (Brier={brier:.3f})")
    plt.plot([0,1], [0,1], 'k--', label='完美校准')
    plt.xlabel('平均预测概率')
    plt.ylabel('阳性比例')
    plt.title('校准曲线（测试集）')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'calibration_{save_prefix}.png'), dpi=200)
    plt.close()

    # 逐模型计算数值指标与混淆矩阵（阈值=0.5，可改为代价敏感优化阈值）
    for name, proba in name_to_proba.items():
        auc = roc_auc_score(y_true, proba)
        auprc = average_precision_score(y_true, proba)
        y_pred = (proba >= 0.5).astype(int)
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        brier = brier_score_loss(y_true, proba)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        metrics_rows.append({
            'model': name,
            'AUROC': auc,
            'AUPRC': auprc,
            'Accuracy': acc,
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'Brier': brier,
            'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp
        })

        # 混淆矩阵图
        plt.figure(figsize=(4,4))
        cm = np.array([[tn, fp], [fn, tp]])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'{name} 混淆矩阵 (阈值=0.5)')
        plt.xlabel('预测')
        plt.ylabel('真实')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f'cm_{save_prefix}_{name}.png'), dpi=200)
        plt.close()

    # 对比柱状图
    df_metrics = pd.DataFrame(metrics_rows)
    plt.figure(figsize=(8,5))
    for metric in ['AUROC', 'AUPRC', 'F1', 'Accuracy']:
        plt.clf()
        order = df_metrics.sort_values(metric, ascending=False)['model']
        sns.barplot(x='model', y=metric, data=df_metrics, order=order)
        plt.xticks(rotation=30, ha='right')
        plt.title(f'模型对比 - {metric}')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f'compare_{metric}_{save_prefix}.png'), dpi=200)
    plt.close()

    return pd.DataFrame(metrics_rows)


def calibration_curve_smooth(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """分箱平滑的校准曲线数据（返回每箱的阳性比例与平均预测概率）。"""
    df = pd.DataFrame({'y': y_true, 'p': y_prob})
    df = df.sort_values('p')
    bins = np.array_split(df, n_bins)
    frac_pos = np.array([b['y'].mean() for b in bins])
    mean_pred = np.array([b['p'].mean() for b in bins])
    return frac_pos, mean_pred


# ============ 主流程 ============

def main():
    # 1) 下载/读取数据
    raw_path = os.path.join(OUT_DIR, 'processed.cleveland.data')
    df = download_uci_heart(raw_path)

    # 2) 输出字段字典与示例（便于论文撰写与复现）
    field_desc = {
        'age': '年龄（岁）',
        'sex': '性别（1=男, 0=女）',
        'cp': '胸痛类型（1=典型心绞痛, 2=非典型心绞痛, 3=非心绞痛性疼痛, 4=无症状）',
        'trestbps': '静息血压（mm Hg）',
        'chol': '血清胆固醇（mg/dl）',
        'fbs': '空腹血糖>120mg/dl（1=是, 0=否）',
        'restecg': '静息心电图结果（0/1/2）',
        'thalach': '最大心率（bpm）',
        'exang': '运动诱发心绞痛（1=是, 0=否）',
        'oldpeak': '运动引起的 ST 段压低（mm）',
        'slope': '运动峰值 ST 段的坡度（1/2/3）',
        'ca': '主要血管数量（0~3）通过荧光显影',
        'thal': '地中海贫血（3=正常, 6=固定缺陷, 7=可逆缺陷）',
        'num': '诊断标签（0=无, 1=有心脏病）',
    }
    with open(os.path.join(OUT_DIR, 'field_desc.json'), 'w', encoding='utf-8') as f:
        json.dump(field_desc, f, ensure_ascii=False, indent=2)

    # 3) EDA
    run_eda(df)

    # 4) 划分数据集
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].values
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.2, random_state=42, stratify=y_train_val
    )

    # 5) 预处理器拟合
    preprocessor = build_preprocessor(df)
    preprocessor.fit(X_train, y_train)

    # 变换为矩阵（供 sklearn 模型与 DC-MLP 使用）
    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    if hasattr(X_train_t, 'toarray'):
        X_train_t = X_train_t.toarray()
        X_val_t = X_val_t.toarray()
        X_test_t = X_test_t.toarray()

    # 正负样本权重（供 XGBoost 等使用）
    pos_weight = (len(y_train) - y_train.sum()) / (y_train.sum() + 1e-8)

    # 6) 训练基线模型
    models = build_baseline_models(pos_weight=float(pos_weight))
    name_to_proba_val = {}
    name_to_proba_test = {}

    for name, clf in models.items():
        log(f"开始训练基线模型：{name} ...")
        # 直接在已预处理的特征上训练
        clf.fit(X_train_t, y_train)
        # 验证与测试概率
        name_to_proba_val[name] = clf.predict_proba(X_val_t)[:, 1]
        name_to_proba_test[name] = clf.predict_proba(X_test_t)[:, 1]

    # 7) 训练创新模型 DC-MLP（PyTorch）
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dcmlp = train_dcmlp(
        X_train=X_train_t, y_train=y_train.astype(np.float32),
        X_val=X_val_t, y_val=y_val.astype(np.float32),
        pretrain_epochs=200, finetune_epochs=200,
        batch_size=64, lr=1e-3, weight_decay=1e-4, device=device
    )

    # 推断概率
    dcmlp.eval()
    with torch.no_grad():
        X_val_tensor = torch.tensor(X_val_t, dtype=torch.float32).to(device)
        X_test_tensor = torch.tensor(X_test_t, dtype=torch.float32).to(device)
        proba_val = dcmlp.probability(X_val_tensor).cpu().numpy()
        proba_test = dcmlp.probability(X_test_tensor).cpu().numpy()
    name_to_proba_val['DC-MLP (ours)'] = proba_val
    name_to_proba_test['DC-MLP (ours)'] = proba_test

    # 8) 评估与作图
    df_metrics_val = evaluate_and_plot(name_to_proba_val, y_val, save_prefix='val')
    df_metrics_test = evaluate_and_plot(name_to_proba_test, y_test, save_prefix='test')

    # 9) 保存指标
    df_metrics_val['split'] = 'val'
    df_metrics_test['split'] = 'test'
    df_all = pd.concat([df_metrics_val, df_metrics_test], axis=0, ignore_index=True)
    df_all.to_csv(os.path.join(OUT_DIR, 'metrics.csv'), index=False)

    # 10) 可解释性（XGBoost + SHAP）
    if SHAP_AVAILABLE:
        try:
            log("开始 SHAP 分析（XGBoost）...")
            # 需要重新拟合一个 XGBoost 便于提取 booster
            xgb = models['XGBoost']
            # 此处 xgb 已训练；我们直接构造 explainer
            explainer = shap.TreeExplainer(xgb)
            # 使用部分测试样本以加速
            X_bg = X_train_t[:100]
            X_shap = X_test_t[:200]
            shap_values = explainer.shap_values(X_shap)
            plt.figure(figsize=(8,6))
            shap.summary_plot(shap_values, X_shap, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(FIG_DIR, 'shap_summary_xgb.png'), dpi=200)
            plt.close()
        except Exception as e:
            log(f"SHAP 分析失败：{e}")
    else:
        log("未安装 SHAP 或导入失败，跳过可解释性分析。")

    log("全部流程完成。图表见 figures/，指标见 outputs/metrics.csv。")


if __name__ == '__main__':
    main()