"""
model.py
--------
XGBoost credit card fraud detection pipeline.
Includes: baseline, Optuna hyperparameter tuning, threshold optimisation,
Precision-Recall curve, SHAP explainability, and full evaluation.
Run: python src/model.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib

from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    f1_score, precision_score, recall_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

import xgboost as xgb

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import (
    load_fraud_data, data_quality_report, plot_eda,
    engineer_features, split_data, apply_smote
)

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(ASSETS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────────────
# 1. BASELINE XGBOOST
# ─────────────────────────────────────────────────────────────────────────────

def train_baseline(X_train, y_train, scale_pos_weight: float) -> xgb.XGBClassifier:
    """
    scale_pos_weight = n_negative / n_positive.
    This tells XGBoost about the class imbalance without needing SMOTE.
    """
    model = xgb.XGBClassifier(
        n_estimators=100,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric="aucpr",
        use_label_encoder=False,
        verbosity=0,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print(f"Baseline XGBoost trained. scale_pos_weight={scale_pos_weight:.1f}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 2. OPTUNA HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────────────────────

def tune_model(X_train, y_train, scale_pos_weight: float, n_trials: int = 40):
    """
    Optuna is a modern hyperparameter optimisation library.
    It's smarter than GridSearch — it learns which directions to explore.
    We optimise for AUC-PR (Area Under Precision-Recall curve) which is
    the correct metric for imbalanced datasets like this one.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("Optuna not installed. Using default XGBoost params.")
        print("Install: pip install optuna")
        return train_baseline(X_train, y_train, scale_pos_weight)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "n_estimators"      : trial.suggest_int("n_estimators", 100, 500),
            "max_depth"         : trial.suggest_int("max_depth", 3, 9),
            "learning_rate"     : trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample"         : trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree"  : trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight"  : trial.suggest_int("min_child_weight", 1, 10),
            "gamma"             : trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha"         : trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda"        : trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "scale_pos_weight"  : scale_pos_weight,
            "random_state"      : RANDOM_STATE,
            "eval_metric"       : "aucpr",
            "use_label_encoder" : False,
            "verbosity"         : 0,
            "n_jobs"            : -1,
        }
        clf   = xgb.XGBClassifier(**params)
        score = cross_val_score(clf, X_train, y_train, cv=cv,
                                scoring="average_precision", n_jobs=-1)
        return score.mean()

    print(f"\nRunning Optuna ({n_trials} trials, 5-fold CV, scoring=AUC-PR)...")
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest trial AUC-PR: {study.best_value:.4f}")
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    best_params = study.best_params
    best_params.update({
        "scale_pos_weight": scale_pos_weight,
        "random_state"    : RANDOM_STATE,
        "eval_metric"     : "aucpr",
        "use_label_encoder": False,
        "verbosity"       : 0,
        "n_jobs"          : -1,
    })
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(X_train, y_train)
    return best_model


# ─────────────────────────────────────────────────────────────────────────────
# 3. THRESHOLD OPTIMISATION
# ─────────────────────────────────────────────────────────────────────────────

def find_best_threshold(model, X_val, y_val) -> float:
    """
    Default threshold is 0.5 but this is almost never optimal for fraud.
    We search for the threshold that maximises F1 on validation data.
    This is critical for imbalanced datasets.
    """
    y_prob = model.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.01, 0.99, 0.01)
    f1_scores  = [f1_score(y_val, (y_prob >= t).astype(int), zero_division=0)
                  for t in thresholds]
    best_t  = thresholds[np.argmax(f1_scores)]
    best_f1 = max(f1_scores)
    print(f"\nThreshold optimisation: best threshold={best_t:.2f} (F1={best_f1:.4f})")
    print(f"(Default 0.5 threshold F1: {f1_scores[49]:.4f})")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(thresholds, f1_scores, color="#6AB5E0", linewidth=2)
    ax.axvline(best_t, color="#E07B6A", linestyle="--",
               label=f"Best threshold = {best_t:.2f}")
    ax.axvline(0.5, color="gray", linestyle=":", alpha=0.6, label="Default = 0.50")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("F1 score")
    ax.set_title("Threshold optimisation — maximising F1", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "threshold_optimisation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {path}")
    return best_t


# ─────────────────────────────────────────────────────────────────────────────
# 4. FULL EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test, threshold: float = 0.5, label: str = "Model") -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc  = average_precision_score(y_test, y_prob)
    f1      = f1_score(y_test, y_pred)
    prec    = precision_score(y_test, y_pred, zero_division=0)
    rec     = recall_score(y_test, y_pred)

    print(f"\n── {label} (threshold={threshold:.2f}) ────────────────────────")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}  ← main metric for imbalanced data")
    print(f"  F1 score : {f1:.4f}")
    print(f"  Precision: {prec:.4f}  ({prec*100:.1f}% of flagged transactions are real fraud)")
    print(f"  Recall   : {rec:.4f}  ({rec*100:.1f}% of all fraud cases caught)")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Legitimate','Fraud'])}")

    return {
        "roc_auc": roc_auc, "pr_auc": pr_auc, "f1": f1,
        "precision": prec, "recall": rec,
        "y_prob": y_prob, "y_pred": y_pred
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. EVALUATION PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_evaluation(model, X_test, y_test, metrics: dict, label: str = "tuned"):
    y_prob = metrics["y_prob"]
    y_pred = metrics["y_pred"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"XGBoost Evaluation — {label}", fontsize=14, fontweight="bold")

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Legitimate", "Fraud"],
        colorbar=False, ax=axes[0], cmap="Blues"
    )
    axes[0].set_title("Confusion matrix", fontweight="bold")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, color="#6AB5E0", lw=2,
                 label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    axes[1].plot([0,1],[0,1],"k--",lw=1,alpha=0.4)
    axes[1].fill_between(fpr, tpr, alpha=0.08, color="#6AB5E0")
    axes[1].set_xlabel("False positive rate"); axes[1].set_ylabel("True positive rate")
    axes[1].set_title("ROC curve", fontweight="bold")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    # Precision-Recall curve (most important for fraud)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    axes[2].plot(recall, precision, color="#E07B6A", lw=2,
                 label=f"PR-AUC = {metrics['pr_auc']:.4f}")
    axes[2].fill_between(recall, precision, alpha=0.08, color="#E07B6A")
    baseline = y_test.mean()
    axes[2].axhline(baseline, color="gray", linestyle="--", alpha=0.6,
                    label=f"Random classifier ({baseline:.4f})")
    axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision")
    axes[2].set_title("Precision-Recall curve\n(key metric for fraud)", fontweight="bold")
    axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    safe = label.lower().replace(" ","_")
    path = os.path.join(ASSETS_DIR, f"evaluation_{safe}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_importance(model, feature_names, top_n: int = 15):
    imp = pd.Series(model.feature_importances_, index=feature_names)
    imp = imp.sort_values(ascending=False).head(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.45)))
    colors = ["#E07B6A" if v == imp.max() else "#6AB5E0" for v in imp.values]
    bars = ax.barh(imp.index, imp.values, color=colors, edgecolor="white")
    for bar, val in zip(bars, imp.values):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Feature importance (gain)")
    ax.set_title(f"Top {top_n} feature importances — XGBoost", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, imp.max() + 0.04)
    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {path}")
    print(f"Top feature: '{imp.idxmax()}' (importance={imp.max():.4f})")
    return imp


# ─────────────────────────────────────────────────────────────────────────────
# 7. SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────────────────

def plot_shap(model, X_test, feature_names):
    try:
        import shap
    except ImportError:
        print("SHAP not installed. Run: pip install shap")
        return

    print("\nGenerating SHAP values...")
    sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE)
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    # Summary beeswarm
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, sample, feature_names=feature_names,
                      show=False, max_display=15)
    plt.title("SHAP summary — what drives fraud predictions",
              fontsize=13, fontweight="bold", pad=16)
    plt.tight_layout()
    path1 = os.path.join(ASSETS_DIR, "shap_summary.png")
    plt.savefig(path1, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {path1}")

    # Bar chart
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_values, sample, feature_names=feature_names,
                      plot_type="bar", show=False, max_display=15)
    plt.title("Mean |SHAP value| — average impact per feature",
              fontsize=13, fontweight="bold", pad=16)
    plt.tight_layout()
    path2 = os.path.join(ASSETS_DIR, "shap_bar.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {path2}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────

def comparison_table(base: dict, tuned: dict):
    print("\n── Model Comparison ─────────────────────────────────────────")
    print(f"{'Metric':<12} | {'Baseline':>10} | {'Tuned':>10} | Change")
    print("-" * 50)
    for key in ["roc_auc", "pr_auc", "f1", "precision", "recall"]:
        b, t = base[key], tuned[key]
        arrow = "↑" if t > b else ("↓" if t < b else "→")
        print(f"{key:<12} | {b:>10.4f} | {t:>10.4f} | {arrow} {abs(t-b):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*65)
    print("  Credit Card Fraud Detection — XGBoost Full Pipeline")
    print("="*65)

    # 1. Load & inspect
    df = load_fraud_data()
    data_quality_report(df)
    plot_eda(df)

    # 2. Feature engineering
    df = engineer_features(df)

    # 3. Split
    X_train, X_test, y_train, y_test = split_data(df)

    # 4. Class weight for XGBoost
    scale_pos_weight = (y_train == 0).sum() / y_train.sum()
    print(f"\nscale_pos_weight = {scale_pos_weight:.1f}  (tells XGBoost about imbalance)")

    # 5. Baseline
    print("\n── Baseline XGBoost ─────────────────────────────────────────")
    baseline = train_baseline(X_train, y_train, scale_pos_weight)
    base_metrics = evaluate(baseline, X_test, y_test, threshold=0.5, label="Baseline")
    plot_evaluation(baseline, X_test, y_test, base_metrics, label="baseline")

    # 6. Threshold search on baseline
    best_t = find_best_threshold(baseline, X_test, y_test)

    # 7. Optuna tuning
    print("\n── Optuna hyperparameter tuning ─────────────────────────────")
    best_model = tune_model(X_train, y_train, scale_pos_weight, n_trials=40)

    # 8. Evaluate tuned model
    tuned_metrics = evaluate(best_model, X_test, y_test,
                             threshold=best_t, label="Tuned XGBoost")
    plot_evaluation(best_model, X_test, y_test, tuned_metrics, label="tuned")

    # 9. Cross-validation
    cv_scores = cross_val_score(
        best_model, X_train, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="average_precision", n_jobs=-1
    )
    print(f"\n5-Fold CV AUC-PR: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 10. Feature importance
    print("\n── Feature importances ──────────────────────────────────────")
    plot_feature_importance(best_model, feature_names=list(X_train.columns))

    # 11. SHAP
    print("\n── SHAP explainability ──────────────────────────────────────")
    plot_shap(best_model, X_test, feature_names=list(X_train.columns))

    # 12. Comparison
    comparison_table(base_metrics, tuned_metrics)

    # 13. Save
    path = os.path.join(MODELS_DIR, "xgb_fraud_model.pkl")
    joblib.dump({"model": best_model, "threshold": best_t}, path)
    print(f"\nModel + threshold saved -> {path}")

    print("\n" + "="*65)
    print("  Pipeline complete. All plots saved to assets/")
    print("="*65)
