import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ..utils.paths import RAW_DIR, FIGS_DIR
from ..data.schema import UciDiabetesSchema


plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 140})


def load_df():
    path = os.path.join(RAW_DIR, "diabetic_data.csv")
    return pd.read_csv(path)


def plot_target_balance(df: pd.DataFrame):
    counts = df[UciDiabetesSchema.target_column()].value_counts()
    ax = counts.plot(kind="bar", color=["#4c72b0", "#55a868", "#c44e52"])
    ax.set_title("Readmitted label distribution")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    plt.tight_layout()
    out = os.path.join(FIGS_DIR, "target_balance.png")
    plt.savefig(out)
    plt.close()


def plot_age_distribution(df: pd.DataFrame):
    ax = df["age"].value_counts().sort_index().plot(kind="bar", color="#4c72b0")
    ax.set_title("Age bin distribution")
    ax.set_xlabel("Age bin")
    ax.set_ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    out = os.path.join(FIGS_DIR, "age_bins.png")
    plt.savefig(out)
    plt.close()


def plot_numeric_correlation(df: pd.DataFrame):
    numeric_cols = [
        "time_in_hospital",
        "num_lab_procedures",
        "num_procedures",
        "num_medications",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "number_diagnoses",
    ]
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", cbar=True)
    plt.title("Numeric features correlation")
    plt.tight_layout()
    out = os.path.join(FIGS_DIR, "numeric_corr.png")
    plt.savefig(out)
    plt.close()


def run_eda_and_save():
    df = load_df()
    plot_target_balance(df)
    plot_age_distribution(df)
    plot_numeric_correlation(df)