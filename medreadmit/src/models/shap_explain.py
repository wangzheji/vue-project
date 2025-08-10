import os
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from ..utils.paths import PROCESSED_DIR, FIGS_DIR


def run_shap_for_xgb(model: XGBClassifier = None):
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_val = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_val = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))

    if model is None:
        model = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=-1,
            eval_metric="logloss",
            tree_method="hist",
        )
        model.fit(np.vstack([X_train, X_val]), np.concatenate([y_train, y_val]))

    explainer = shap.Explainer(model, np.vstack([X_train, X_val]))
    shap_values = explainer(X_test[:200])

    plt.figure()
    shap.plots.beeswarm(shap_values, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "shap_beeswarm.png"))
    plt.close()