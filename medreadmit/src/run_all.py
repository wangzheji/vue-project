import os
import json
from src.utils.paths import RAW_DIR, PROCESSED_DIR, FIGS_DIR, TABLES_DIR
from src.data.download_data import download_uci_diabetes
from src.features.build_features import fit_transform_save
from src.visualization.eda import run_eda_and_save
from src.models.baselines import train_logreg, train_rf, train_xgb, compare_and_save_table
from src.models.innovations import train_dae_tabfusion
from src.models.shap_explain import run_shap_for_xgb


def main():
    print("Downloading data...")
    csv_path = download_uci_diabetes()
    print(f"CSV: {csv_path}")

    print("Running EDA...")
    run_eda_and_save()

    print("Building features...")
    info = fit_transform_save()
    print(f"Shapes: {info['shapes']}")

    print("Training baselines...")
    results = {}
    for name, metrics in [train_logreg(), train_rf(), train_xgb()]:
        results[name] = metrics

    print("Training innovative model DAE-TabFusion...")
    name, metrics = train_dae_tabfusion()
    results[name] = metrics

    print("Saving comparison table and plots...")
    compare_and_save_table(results)

    print("Running SHAP explainability for XGBoost...")
    run_shap_for_xgb()

    with open(os.path.join(TABLES_DIR, "all_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Done. Outputs saved in:")
    print(FIGS_DIR)
    print(TABLES_DIR)


if __name__ == "__main__":
    main()