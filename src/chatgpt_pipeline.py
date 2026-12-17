"""
Diabetes Classification Pipeline 1 (ChatGPT-Assisted Workflow)
Author: Dileep Allamaneni | Student ID: 25055048

Implements:
1. Automated header detection and regex-based parsing of noisy Excel values
   (units, quoted values, comma decimals, word numbers, sentinel values).
2. Exploratory Data Analysis (4 formatted diagnostic plots).
3. Leak-free Median Imputation inside Scikit-Learn Pipelines.
4. Train-test split sensitivity analysis (80/20 and 70/30).
5. Hyperparameter tuning via Stratified 5-Fold GridSearchCV (optimising F1).
6. Confusion matrices, epoch/tree convergence curves, ROC/PR curves, and feature importance.
"""

import json
import os
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Plot styling
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"

STANDARD_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]


def locate_dataset() -> Path:
    """Locate MLNN_assignment_data_2026A.xlsx from common project paths."""
    candidates = [
        Path("data/MLNN_assignment_data_2026A.xlsx"),
        Path("MLNN_assignment_data_2026A.xlsx"),
        Path(__file__).resolve().parent.parent / "data" / "MLNN_assignment_data_2026A.xlsx",
        Path(__file__).resolve().parent.parent / "MLNN_assignment_data_2026A.xlsx",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find 'MLNN_assignment_data_2026A.xlsx'. "
        "Place it in './data/' or the repository root."
    )


def load_raw_excel(filepath: Path) -> pd.DataFrame:
    """Load Excel sheet and dynamically locate the true header row."""
    raw = pd.read_excel(filepath, header=None)
    header_idx = None
    for idx, row in raw.iterrows():
        cells = [str(c).strip().lower() for c in row.tolist()]
        if any("pregnancies" in c for c in cells):
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError("Unable to detect header row in the Excel file.")

    df = raw.iloc[header_idx + 1 :].copy()
    df = df.dropna(how="all").reset_index(drop=True)
    if df.shape[1] != len(STANDARD_COLUMNS):
        raise ValueError(f"Expected {len(STANDARD_COLUMNS)} columns, got {df.shape[1]}.")
    df.columns = STANDARD_COLUMNS
    return df


def parse_numeric_cell(val) -> float:
    """
    Convert messy string representations into float without discarding data:
    - Strips quotes, spaces, units ('mg/dL', 'mmHg', 'kg/m2')
    - Converts European decimal commas ('43,1' -> 43.1)
    - Maps 'zero' -> 0.0
    - Maps missing placeholders ('?', 'missing', 'null', 'N/A', 'None') -> np.nan
    """
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)

    text = str(val).strip().strip('"').strip("'").strip()
    low = text.lower()
    if low in {"", "?", "missing", "null", "n/a", "na", "none", "nan"}:
        return np.nan
    if low == "zero":
        return 0.0

    text = text.replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else np.nan


def parse_target_cell(val) -> float:
    """Standardise heterogeneous binary target strings into 0 or 1."""
    if pd.isna(val):
        return np.nan
    low = str(val).strip().strip('"').strip("'").strip().lower()
    positive_tokens = {"1", "1.0", "positive", "pos", "yes", "true"}
    negative_tokens = {"0", "0.0", "negative", "neg", "no", "false"}
    if low in positive_tokens:
        return 1
    if low in negative_tokens:
        return 0
    return np.nan


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Parse all columns and convert biologically invalid/sentinel values to NaN."""
    df = raw_df.copy()
    feature_cols = [c for c in STANDARD_COLUMNS if c != "Outcome"]

    for col in feature_cols:
        df[col] = df[col].apply(parse_numeric_cell)
    df["Outcome"] = df["Outcome"].apply(parse_target_cell)

    # Drop only if Outcome itself is unrecoverable (0 rows expected here)
    df = df.dropna(subset=["Outcome"]).copy()
    df["Outcome"] = df["Outcome"].astype(int)

    # Record raw missingness before domain invalidation
    raw_missing = df[feature_cols].isna().sum().to_dict()

    # Replace sentinel & biologically impossible values with NaN
    zero_invalid_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_invalid_cols:
        df.loc[df[col] <= 0, col] = np.nan

    # Age domain sanity bounds (handles Age = -25 and Age = 500)
    df.loc[(df["Age"] < 1) | (df["Age"] > 120), "Age"] = np.nan
    df.loc[df["Pregnancies"] < 0, "Pregnancies"] = np.nan

    cleaning_audit = {
        "total_rows_loaded": int(len(raw_df)),
        "rows_after_cleaning": int(len(df)),
        "exact_duplicates_detected": int(df.duplicated().sum()),
        "raw_missing_counts": {k: int(v) for k, v in raw_missing.items()},
        "post_domain_missing_counts": {k: int(v) for k, v in df[feature_cols].isna().sum().items()},
    }
    return df, cleaning_audit


def run_eda(df: pd.DataFrame, plot_dir: Path) -> None:
    """Generate and save 4 formatted EDA figures."""
    feature_cols = [c for c in STANDARD_COLUMNS if c != "Outcome"]

    # Plot 1: Class Imbalance
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df["Outcome"].value_counts().sort_index()
    labels = ["Negative (0)", "Positive (1)"]
    colors = ["#4C72B0", "#DD8452"]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55, edgecolor="black")
    total = counts.sum()
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"{count} ({count / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_title("Target Class Distribution (ChatGPT Pipeline)", fontweight="bold")
    ax.set_ylabel("Number of Patients")
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.savefig(plot_dir / "01_eda_class_balance.png")
    plt.close(fig)

    # Plot 2: Feature Distributions (Histograms + KDE)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for i, col in enumerate(feature_cols):
        sns.histplot(
            data=df,
            x=col,
            hue="Outcome",
            kde=True,
            element="step",
            palette={0: "#4C72B0", 1: "#DD8452"},
            ax=axes[i],
        )
        axes[i].set_title(f"{col} Distribution", fontsize=11, fontweight="bold")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Count")
    fig.suptitle("Input Feature Distributions Stratified by Diabetes Outcome", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plot_dir / "02_eda_feature_distributions.png")
    plt.close(fig)

    # Plot 3: Correlation Matrix Heatmap
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix (Cleaned Features & Outcome)", fontweight="bold")
    fig.savefig(plot_dir / "03_eda_correlation_heatmap.png")
    plt.close(fig)

    # Plot 4: Missingness & Outlier Boxplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    missing_pct = (df[feature_cols].isna().mean() * 100).sort_values(ascending=True)
    missing_pct.plot(kind="barh", color="#55A868", edgecolor="black", ax=axes[0])
    axes[0].set_title("Missing Values After Domain Validation (%)", fontweight="bold")
    axes[0].set_xlabel("Percentage Missing (%)")
    for idx, val in enumerate(missing_pct.values):
        axes[0].text(val + 0.5, idx, f"{val:.1f}%", va="center")

    scaled_df = (df[feature_cols] - df[feature_cols].median()) / (df[feature_cols].std() + 1e-9)
    sns.boxplot(data=scaled_df, orient="h", palette="Set2", ax=axes[1])
    axes[1].set_title("Standardised Feature Spread & Outliers (Z-Score)", fontweight="bold")
    axes[1].set_xlabel("Standard Deviations from Median")
    plt.tight_layout()
    fig.savefig(plot_dir / "04_eda_missing_and_outliers.png")
    plt.close(fig)


def evaluate_metrics(y_true, y_pred, y_prob) -> dict:
    """Compute comprehensive binary classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
    }


def train_and_tune_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict:
    """Tune Random Forest and XGBoost with 5-fold Stratified GridSearchCV."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos = neg_count / max(pos_count, 1)

    # 1. Random Forest Pipeline + GridSearch
    rf_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_grid = {
        "clf__n_estimators": [150, 250],
        "clf__max_depth": [4, 6, 8, None],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 3, 5],
    }
    rf_search = GridSearchCV(
        rf_pipe,
        param_grid=rf_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    rf_pred = rf_best.predict(X_test)
    rf_prob = rf_best.predict_proba(X_test)[:, 1]

    # 2. XGBoost Pipeline + GridSearch
    xgb_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                XGBClassifier(
                    scale_pos_weight=scale_pos,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [3, 4, 5],
        "clf__learning_rate": [0.03, 0.05, 0.1],
        "clf__subsample": [0.8, 1.0],
        "clf__colsample_bytree": [0.8, 1.0],
        "clf__reg_lambda": [1.0, 5.0],
    }
    xgb_search = GridSearchCV(
        xgb_pipe,
        param_grid=xgb_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    xgb_search.fit(X_train, y_train)
    xgb_best = xgb_search.best_estimator_
    xgb_pred = xgb_best.predict(X_test)
    xgb_prob = xgb_best.predict_proba(X_test)[:, 1]

    return {
        "RandomForest": {
            "estimator": rf_best,
            "best_params": rf_search.best_params_,
            "cv_best_f1": float(rf_search.best_score_),
            "test_metrics": evaluate_metrics(y_test, rf_pred, rf_prob),
            "y_pred": rf_pred,
            "y_prob": rf_prob,
        },
        "XGBoost": {
            "estimator": xgb_best,
            "best_params": xgb_search.best_params_,
            "cv_best_f1": float(xgb_search.best_score_),
            "test_metrics": evaluate_metrics(y_test, xgb_pred, xgb_prob),
            "y_pred": xgb_pred,
            "y_prob": xgb_prob,
        },
    }


def generate_evaluation_plots(
    results_80_20: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    plot_dir: Path,
) -> None:
    """Create confusion matrices, epoch/tree convergence curves, ROC/PR, and feature importance."""
    # Plot 5: Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, model_name in zip(axes, ["RandomForest", "XGBoost"]):
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            results_80_20[model_name]["y_pred"],
            display_labels=["No Diabetes (0)", "Diabetes (1)"],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        f1_val = results_80_20[model_name]["test_metrics"]["f1"]
        rec_val = results_80_20[model_name]["test_metrics"]["recall"]
        ax.set_title(f"{model_name} (F1={f1_val:.3f}, Recall={rec_val:.3f})", fontweight="bold")
    fig.suptitle("Test Set Confusion Matrices (80/20 Split - ChatGPT Pipeline)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(plot_dir / "05_confusion_matrices.png")
    plt.close(fig)

    # Plot 6: Metric as a Function of Epoch / Tree Iteration
    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X_train)
    X_te_imp = imputer.transform(X_test)

    # 6a. Random Forest convergence across n_estimators (trees)
    rf_params = {
        k.replace("clf__", ""): v
        for k, v in results_80_20["RandomForest"]["best_params"].items()
        if k != "clf__n_estimators"
    }
    tree_steps = list(range(10, 260, 10))
    rf_tr_loss, rf_te_loss = [], []
    rf_warm = RandomForestClassifier(
        n_estimators=10,
        warm_start=True,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **rf_params,
    )
    for n_t in tree_steps:
        rf_warm.set_params(n_estimators=n_t)
        rf_warm.fit(X_tr_imp, y_train)
        rf_tr_loss.append(log_loss(y_train, rf_warm.predict_proba(X_tr_imp)))
        rf_te_loss.append(log_loss(y_test, rf_warm.predict_proba(X_te_imp)))

    # 6b. XGBoost convergence across boosting epochs
    xgb_params = {
        k.replace("clf__", ""): v
        for k, v in results_80_20["XGBoost"]["best_params"].items()
    }
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    xgb_conv = XGBClassifier(
        scale_pos_weight=neg_count / max(pos_count, 1),
        eval_metric=["logloss", "auc"],
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **xgb_params,
    )
    xgb_conv.fit(
        X_tr_imp,
        y_train,
        eval_set=[(X_tr_imp, y_train), (X_te_imp, y_test)],
        verbose=False,
    )
    evals = xgb_conv.evals_result()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    axes[0].plot(tree_steps, rf_tr_loss, label="Train Log-Loss", marker="o", markersize=3)
    axes[0].plot(tree_steps, rf_te_loss, label="Validation/Test Log-Loss", marker="s", markersize=3)
    axes[0].set_title("Random Forest Convergence vs. Number of Trees", fontweight="bold")
    axes[0].set_xlabel("Number of Trees (n_estimators)")
    axes[0].set_ylabel("Log-Loss")
    axes[0].legend()

    epochs = range(1, len(evals["validation_0"]["logloss"]) + 1)
    axes[1].plot(epochs, evals["validation_0"]["logloss"], label="Train Log-Loss")
    axes[1].plot(epochs, evals["validation_1"]["logloss"], label="Validation/Test Log-Loss")
    axes[1].set_title("XGBoost Convergence vs. Boosting Epochs", fontweight="bold")
    axes[1].set_xlabel("Boosting Epoch (Iteration)")
    axes[1].set_ylabel("Log-Loss")
    axes[1].legend()

    fig.suptitle("Training & Validation Loss Convergence (80/20 Split)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(plot_dir / "06_epoch_convergence_curves.png")
    plt.close(fig)

    # Plot 7: ROC and Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for model_name, color in [("RandomForest", "#4C72B0"), ("XGBoost", "#DD8452")]:
        y_prob = results_80_20[model_name]["y_prob"]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_val = roc_auc_score(y_test, y_prob)
        axes[0].plot(fpr, tpr, label=f"{model_name} (AUC = {roc_val:.3f})", color=color, lw=2)

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_val = average_precision_score(y_test, y_prob)
        axes[1].plot(rec, prec, label=f"{model_name} (AP = {pr_val:.3f})", color=color, lw=2)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6)
    axes[0].set_title("ROC Curve Comparison", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend()

    axes[1].set_title("Precision-Recall Curve Comparison", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(plot_dir / "07_roc_pr_curves.png")
    plt.close(fig)

    # Plot 8: Feature Importance
    feature_names = X_train.columns.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, model_name, color in zip(axes, ["RandomForest", "XGBoost"], ["#4C72B0", "#DD8452"]):
        clf = results_80_20[model_name]["estimator"].named_steps["clf"]
        importances = pd.Series(clf.feature_importances_, index=feature_names).sort_values()
        importances.plot(kind="barh", color=color, edgecolor="black", ax=ax)
        ax.set_title(f"{model_name} Feature Importances", fontweight="bold")
        ax.set_xlabel("Importance Score")
    plt.tight_layout()
    fig.savefig(plot_dir / "08_feature_importance.png")
    plt.close(fig)


def main() -> None:
    out_dir = Path("outputs/chatgpt")
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    data_path = locate_dataset()
    raw_df = load_raw_excel(data_path)
    df, cleaning_audit = clean_dataset(raw_df)

    print("=== ChatGPT Pipeline: Data Cleaning Summary ===")
    print(json.dumps(cleaning_audit, indent=2))

    run_eda(df, plot_dir)

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    split_ratios = {"80_20": 0.20, "70_30": 0.30}
    all_results = {"cleaning_audit": cleaning_audit, "splits": {}}
    saved_80_20 = None

    for split_name, test_size in split_ratios.items():
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
        )
        res = train_and_tune_models(X_tr, X_te, y_tr, y_te)
        all_results["splits"][split_name] = {
            m: {
                "best_params": res[m]["best_params"],
                "cv_best_f1": res[m]["cv_best_f1"],
                "test_metrics": res[m]["test_metrics"],
            }
            for m in ["RandomForest", "XGBoost"]
        }
        if split_name == "80_20":
            saved_80_20 = (res, X_tr, X_te, y_tr, y_te)

        print(f"\n--- Results for {split_name} Split ---")
        for m in ["RandomForest", "XGBoost"]:
            print(f"{m}: {res[m]['test_metrics']}")

    res_80, X_tr_80, X_te_80, y_tr_80, y_te_80 = saved_80_20
    generate_evaluation_plots(res_80, X_tr_80, X_te_80, y_tr_80, y_te_80, plot_dir)

    with open(out_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll outputs saved successfully to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()