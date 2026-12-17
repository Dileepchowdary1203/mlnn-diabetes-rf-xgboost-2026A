"""
Diabetes Classification Pipeline 2 (Claude-Assisted Workflow)
Author: Dileep Allamaneni | Student ID: 25055048

Key methodological enhancements compared with Pipeline 1:
1. Same lossless parsing of formatted strings, units, commas, and sentinels, PLUS
   removal of exact duplicate rows to eliminate train/test data leakage.
2. Clinical domain winsorisation (capping extreme measurement spikes like SkinThickness=99)
   and multivariate MICE (IterativeImputer) inside Scikit-Learn Pipelines.
3. Sensitivity analysis across three train-test split ratios (80/20, 75/25, 70/30).
4. Hyperparameter tuning via Stratified 5-Fold RandomizedSearchCV optimising ROC-AUC.
5. Full diagnostic visualisations including Permutation Feature Importance and Epoch curves.
"""

import json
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
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="ticks", context="notebook", font_scale=1.05)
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
    """Read raw Excel file and auto-detect header row."""
    raw = pd.read_excel(filepath, header=None)
    header_idx = None
    for idx, row in raw.iterrows():
        cells = [str(c).strip().lower() for c in row.tolist()]
        if any("pregnancies" in c for c in cells):
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError("Header row containing 'Pregnancies' not found.")

    df = raw.iloc[header_idx + 1 :].dropna(how="all").reset_index(drop=True)
    df.columns = STANDARD_COLUMNS
    return df


def parse_numeric_value(val) -> float:
    """Extract float from strings containing quotes, units, European commas, or 'zero'."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)

    cleaned = str(val).strip().strip('"').strip("'").strip()
    low = cleaned.lower()
    if low in {"", "?", "missing", "null", "n/a", "na", "none", "nan"}:
        return np.nan
    if low == "zero":
        return 0.0

    cleaned = cleaned.replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    return float(match.group(0)) if match else np.nan


def parse_outcome_value(val) -> float:
    """Map heterogeneous target labels into binary integers {0, 1}."""
    if pd.isna(val):
        return np.nan
    low = str(val).strip().strip('"').strip("'").strip().lower()
    if low in {"1", "1.0", "positive", "pos", "yes", "true"}:
        return 1
    if low in {"0", "0.0", "negative", "neg", "no", "false"}:
        return 0
    return np.nan


def clean_and_deduplicate(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Parse values, convert biologically impossible zeros/sentinels to NaN,
    winsorise extreme physiological spikes, and remove exact duplicate rows.
    """
    df = raw_df.copy()
    feature_cols = [c for c in STANDARD_COLUMNS if c != "Outcome"]

    for col in feature_cols:
        df[col] = df[col].apply(parse_numeric_value)
    df["Outcome"] = df["Outcome"].apply(parse_outcome_value)
    df = df.dropna(subset=["Outcome"]).copy()
    df["Outcome"] = df["Outcome"].astype(int)

    # Biologically impossible zero values -> NaN
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        df.loc[df[col] <= 0, col] = np.nan

    # Age & Pregnancies validity checks (catches Age = -25, Age = 500)
    df.loc[(df["Age"] < 1) | (df["Age"] > 120), "Age"] = np.nan
    df.loc[df["Pregnancies"] < 0, "Pregnancies"] = np.nan

    # Deduplicate exact rows after parsing so identical rows do not leak across splits
    n_before_dedup = len(df)
    n_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Gentle upper winsorisation at 99.5th percentile for extreme sensor spikes (e.g. SkinThickness=99)
    for col in ["SkinThickness", "Insulin"]:
        upper_cap = df[col].quantile(0.995)
        df.loc[df[col] > upper_cap, col] = upper_cap

    audit = {
        "rows_raw": int(len(raw_df)),
        "rows_before_dedup": int(n_before_dedup),
        "exact_duplicates_removed": n_duplicates,
        "rows_final": int(len(df)),
        "missing_counts_final": {k: int(v) for k, v in df[feature_cols].isna().sum().items()},
    }
    return df, audit


def generate_eda_plots(df: pd.DataFrame, plot_dir: Path) -> None:
    """Create 4 EDA plots including imputation impact preview."""
    feature_cols = [c for c in STANDARD_COLUMNS if c != "Outcome"]

    # 1. Class Imbalance
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df["Outcome"].value_counts().sort_index()
    bars = ax.bar(
        ["No Diabetes (0)", "Diabetes (1)"],
        counts.values,
        color=["#2B5B84", "#C44E52"],
        width=0.52,
        edgecolor="black",
    )
    total = counts.sum()
    for b, c in zip(bars, counts.values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 6,
            f"{c} ({c / total * 100:.1f}%)",
            ha="center",
            fontweight="bold",
        )
    ax.set_title("Class Balance After Deduplication (Claude Pipeline)", fontweight="bold")
    ax.set_ylabel("Patient Count")
    ax.set_ylim(0, max(counts.values) * 1.16)
    sns.despine()
    fig.savefig(plot_dir / "01_eda_class_balance.png")
    plt.close(fig)

    # 2. Feature Distributions (Violin + Box overlay)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    axes = axes.flatten()
    for i, col in enumerate(feature_cols):
        sns.violinplot(
            data=df,
            x="Outcome",
            y=col,
            hue="Outcome",
            palette={0: "#2B5B84", 1: "#C44E52"},
            legend=False,
            inner="quartile",
            ax=axes[i],
        )
        axes[i].set_title(col, fontweight="bold")
        axes[i].set_xticklabels(["Negative (0)", "Positive (1)"])
    fig.suptitle("Feature Distributions by Outcome (Violin & Quartile Plots)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plot_dir / "02_eda_feature_distributions.png")
    plt.close(fig)

    # 3. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    corr = df.corr(numeric_only=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature & Target Correlation Matrix", fontweight="bold")
    fig.savefig(plot_dir / "03_eda_correlation_heatmap.png")
    plt.close(fig)

    # 4. Missingness & MICE Imputation Distribution Check (Insulin & SkinThickness)
    mice = IterativeImputer(random_state=RANDOM_STATE, max_iter=15)
    df_imp = pd.DataFrame(mice.fit_transform(df[feature_cols]), columns=feature_cols)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col in zip(axes, ["Insulin", "SkinThickness"]):
        sns.kdeplot(df[col].dropna(), label="Observed (Non-Missing)", lw=2.2, ax=ax)
        sns.kdeplot(df_imp[col], label="After MICE Imputation", lw=2.2, linestyle="--", ax=ax)
        ax.set_title(f"{col}: Observed vs. MICE Imputed Density", fontweight="bold")
        ax.set_xlabel(col)
        ax.legend()
    plt.tight_layout()
    fig.savefig(plot_dir / "04_eda_missing_before_after.png")
    plt.close(fig)


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
    }


def tune_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict:
    """Tune RF and XGBoost with MICE Imputation + RandomizedSearchCV (optimising ROC-AUC)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos = neg_count / max(pos_count, 1)

    # Random Forest Pipeline
    rf_pipe = Pipeline(
        [
            ("imputer", IterativeImputer(random_state=RANDOM_STATE, max_iter=15)),
            (
                "clf",
                RandomForestClassifier(
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_dist = {
        "clf__n_estimators": [150, 200, 300],
        "clf__max_depth": [4, 5, 6, 8, None],
        "clf__min_samples_split": [2, 5, 8, 12],
        "clf__min_samples_leaf": [1, 2, 4, 6],
        "clf__max_features": ["sqrt", "log2", 0.7],
    }
    rf_search = RandomizedSearchCV(
        rf_pipe,
        param_distributions=rf_dist,
        n_iter=25,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    rf_pred = rf_best.predict(X_test)
    rf_prob = rf_best.predict_proba(X_test)[:, 1]

    # XGBoost Pipeline
    xgb_pipe = Pipeline(
        [
            ("imputer", IterativeImputer(random_state=RANDOM_STATE, max_iter=15)),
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
    xgb_dist = {
        "clf__n_estimators": [100, 150, 200, 250],
        "clf__max_depth": [2, 3, 4, 5],
        "clf__learning_rate": [0.02, 0.04, 0.06, 0.1],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
        "clf__min_child_weight": [1, 3, 5],
        "clf__reg_alpha": [0.0, 0.5, 1.0],
        "clf__reg_lambda": [1.0, 3.0, 5.0],
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        param_distributions=xgb_dist,
        n_iter=30,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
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
            "cv_best_roc_auc": float(rf_search.best_score_),
            "test_metrics": compute_metrics(y_test, rf_pred, rf_prob),
            "y_pred": rf_pred,
            "y_prob": rf_prob,
        },
        "XGBoost": {
            "estimator": xgb_best,
            "best_params": xgb_search.best_params_,
            "cv_best_roc_auc": float(xgb_search.best_score_),
            "test_metrics": compute_metrics(y_test, xgb_pred, xgb_prob),
            "y_pred": xgb_pred,
            "y_prob": xgb_prob,
        },
    }


def generate_model_plots(
    results_80_20: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    plot_dir: Path,
) -> None:
    """Plot confusion matrices, epoch/tree convergence, ROC/PR, and permutation importance."""
    # 5. Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, model_name in zip(axes, ["RandomForest", "XGBoost"]):
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            results_80_20[model_name]["y_pred"],
            display_labels=["No Diabetes (0)", "Diabetes (1)"],
            cmap="Greens",
            colorbar=False,
            ax=ax,
        )
        m = results_80_20[model_name]["test_metrics"]
        ax.set_title(
            f"{model_name} (AUC={m['roc_auc']:.3f}, Recall={m['recall']:.3f})",
            fontweight="bold",
        )
    fig.suptitle("Test Set Confusion Matrices (80/20 Split - Claude Pipeline)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(plot_dir / "05_confusion_matrices.png")
    plt.close(fig)

    # 6. Epoch / Iteration Convergence Curves (Log-Loss & ROC-AUC)
    mice = IterativeImputer(random_state=RANDOM_STATE, max_iter=15)
    X_tr_imp = mice.fit_transform(X_train)
    X_te_imp = mice.transform(X_test)

    rf_params = {
        k.replace("clf__", ""): v
        for k, v in results_80_20["RandomForest"]["best_params"].items()
        if k != "clf__n_estimators"
    }
    tree_steps = list(range(10, 310, 10))
    rf_tr_auc, rf_te_auc = [], []
    rf_warm = RandomForestClassifier(
        n_estimators=10,
        warm_start=True,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **rf_params,
    )
    for n_t in tree_steps:
        rf_warm.set_params(n_estimators=n_t)
        rf_warm.fit(X_tr_imp, y_train)
        rf_tr_auc.append(roc_auc_score(y_train, rf_warm.predict_proba(X_tr_imp)[:, 1]))
        rf_te_auc.append(roc_auc_score(y_test, rf_warm.predict_proba(X_te_imp)[:, 1]))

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
    axes[0].plot(tree_steps, rf_tr_auc, label="Train ROC-AUC", marker="o", markersize=3)
    axes[0].plot(tree_steps, rf_te_auc, label="Validation/Test ROC-AUC", marker="s", markersize=3)
    axes[0].set_title("Random Forest ROC-AUC vs. Number of Trees", fontweight="bold")
    axes[0].set_xlabel("Number of Trees")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].legend()

    epochs = range(1, len(evals["validation_0"]["auc"]) + 1)
    axes[1].plot(epochs, evals["validation_0"]["auc"], label="Train ROC-AUC")
    axes[1].plot(epochs, evals["validation_1"]["auc"], label="Validation/Test ROC-AUC")
    axes[1].set_title("XGBoost ROC-AUC vs. Boosting Epochs", fontweight="bold")
    axes[1].set_xlabel("Boosting Epoch")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend()

    fig.suptitle("Model Performance Convergence Across Iterations (80/20 Split)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(plot_dir / "06_epoch_convergence_curves.png")
    plt.close(fig)

    # 7. ROC & PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for model_name, color in [("RandomForest", "#2B5B84"), ("XGBoost", "#C44E52")]:
        y_prob = results_80_20[model_name]["y_prob"]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        axes[0].plot(
            fpr, tpr,
            label=f"{model_name} (AUC = {roc_auc_score(y_test, y_prob):.3f})",
            color=color, lw=2,
        )
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        axes[1].plot(
            rec, prec,
            label=f"{model_name} (AP = {average_precision_score(y_test, y_prob):.3f})",
            color=color, lw=2,
        )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curve Comparison", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].set_title("Precision-Recall Curve Comparison", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(plot_dir / "07_roc_pr_curves.png")
    plt.close(fig)

    # 8. Permutation Feature Importance on Test Set (Model-Agnostic)
    feature_names = X_test.columns.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, model_name, color in zip(axes, ["RandomForest", "XGBoost"], ["#2B5B84", "#C44E52"]):
        perm = permutation_importance(
            results_80_20[model_name]["estimator"],
            X_test,
            y_test,
            n_repeats=15,
            scoring="roc_auc",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        imp_series = pd.Series(perm.importances_mean, index=feature_names).sort_values()
        imp_series.plot(kind="barh", color=color, edgecolor="black", ax=ax)
        ax.set_title(f"{model_name} Permutation Importance (ROC-AUC Drop)", fontweight="bold")
        ax.set_xlabel("Mean Decrease in ROC-AUC")
    plt.tight_layout()
    fig.savefig(plot_dir / "08_feature_importance.png")
    plt.close(fig)


def main() -> None:
    out_dir = Path("outputs/claude")
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    data_path = locate_dataset()
    raw_df = load_raw_excel(data_path)
    df, audit = clean_and_deduplicate(raw_df)

    print("=== Claude Pipeline: Data Cleaning & Deduplication Audit ===")
    print(json.dumps(audit, indent=2))

    generate_eda_plots(df, plot_dir)

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    split_ratios = {"80_20": 0.20, "75_25": 0.25, "70_30": 0.30}
    summary = {"cleaning_audit": audit, "splits": {}}
    saved_80_20 = None

    for split_name, test_size in split_ratios.items():
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
        )
        res = tune_and_evaluate(X_tr, X_te, y_tr, y_te)
        summary["splits"][split_name] = {
            m: {
                "best_params": res[m]["best_params"],
                "cv_best_roc_auc": res[m]["cv_best_roc_auc"],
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
    generate_model_plots(res_80, X_tr_80, X_te_80, y_tr_80, y_te_80, plot_dir)

    with open(out_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll outputs saved successfully to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()