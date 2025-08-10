import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from ..utils.paths import PROCESSED_DIR, FIGS_DIR, TABLES_DIR


def load_arrays():
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_val = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_val = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    return X_train, X_val, X_test, y_train, y_val, y_test


def eval_and_curves(clf, X_te, y_te, name: str):
    proba = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    ap = average_precision_score(y_te, proba)

    fpr, tpr, _ = roc_curve(y_te, proba)
    prec, rec, _ = precision_recall_curve(y_te, proba)

    plt.figure()
    plt.plot(fpr, tpr, label=f"{name} AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, f"roc_{name}.png"))
    plt.close()

    plt.figure()
    plt.plot(rec, prec, label=f"{name} AP={ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, f"pr_{name}.png"))
    plt.close()

    return {"auc": float(auc), "ap": float(ap)}


def train_logreg():
    X_train, X_val, X_test, y_train, y_val, y_test = load_arrays()
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(np.vstack([X_train, X_val]), np.concatenate([y_train, y_val]))
    metrics = eval_and_curves(clf, X_test, y_test, "logreg")
    return "logreg", metrics


def train_rf():
    X_train, X_val, X_test, y_train, y_val, y_test = load_arrays()
    clf = RandomForestClassifier(n_estimators=300, max_depth=None, n_jobs=-1, class_weight="balanced")
    clf.fit(np.vstack([X_train, X_val]), np.concatenate([y_train, y_val]))
    metrics = eval_and_curves(clf, X_test, y_test, "rf")
    return "rf", metrics


def train_xgb():
    X_train, X_val, X_test, y_train, y_val, y_test = load_arrays()
    clf = XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=-1,
        eval_metric="logloss",
        tree_method="hist",
    )
    clf.fit(np.vstack([X_train, X_val]), np.concatenate([y_train, y_val]))
    metrics = eval_and_curves(clf, X_test, y_test, "xgb")
    return "xgb", metrics


def compare_and_save_table(results: dict):
    import json
    path = os.path.join(TABLES_DIR, "baseline_metrics.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    # Also save a summary bar plot
    names = list(results.keys())
    aucs = [results[n]["auc"] for n in names]
    aps = [results[n]["ap"] for n in names]

    plt.figure()
    x = np.arange(len(names))
    width = 0.35
    plt.bar(x - width/2, aucs, width, label="AUC")
    plt.bar(x + width/2, aps, width, label="AP")
    plt.xticks(x, names)
    plt.ylabel("Score")
    plt.title("Baseline performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "baseline_bars.png"))
    plt.close()