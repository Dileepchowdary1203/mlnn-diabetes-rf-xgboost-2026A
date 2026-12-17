# Diabetes Risk Classification: Random Forest vs. XGBoost (2026A)

**Author:** Dileep Allamaneni  
**Student ID:** 25055048  
**Module:** Machine Learning and Neural Networks (Individual Assignment 2026A)

## Overview
This repository contains two complete, reproducible machine learning pipelines comparing **Random Forest** and **XGBoost** on `MLNN_assignment_data_2026A.xlsx`, structured to evaluate the data preprocessing, model implementation, and performance differences between two GenAI-assisted workflows (ChatGPT vs. Claude).

## Key Design Differences Between Pipelines
1. **`src/chatgpt_pipeline.py`:**
   - Parses all formatted strings (units, European comma decimals, quoted numbers, `"zero"` text) without dropping recoverable rows.
   - Replaces biologically impossible zeros and sentinel values (`-999`, `Age=-25`, `Age=500`) with `NaN` and applies **median imputation** inside scikit-learn `Pipeline`s (preventing data leakage).
   - Evaluates **80/20** and **70/30** train-test splits.
   - Performs **`GridSearchCV`** (5-fold stratified CV) optimising **F1-score** with class-imbalance weighting (`class_weight='balanced'`, `scale_pos_weight`).

2. **`src/claude_pipeline.py`:**
   - Applies the same lossless string/unit parsing, plus **exact duplicate removal** (preventing train-test leakage from repeated records) and **IQR/clinical winsorisation** for extreme sensor outliers.
   - Uses multivariate **MICE (`IterativeImputer`)** inside `Pipeline`s to capture inter-feature relationships (e.g., Glucose–Insulin, BMI–SkinThickness).
   - Evaluates **80/20**, **75/25**, and **70/30** train-test splits.
   - Performs **`RandomizedSearchCV`** (5-fold stratified CV) optimising **Recall / ROC-AUC**, and includes permutation-aware feature importance alongside epoch convergence tracking.

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Ensure MLNN_assignment_data_2026A.xlsx is in ./data/ (or project root)
# 3. Run Pipeline 1 (ChatGPT workflow)
python src/chatgpt_pipeline.py

# 4. Run Pipeline 2 (Claude workflow)
python src/claude_pipeline.py