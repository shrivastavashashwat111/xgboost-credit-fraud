"""
preprocess.py
-------------
Data loading, quality checks, EDA, class imbalance handling,
and feature engineering for Credit Card Fraud Detection.
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)
RANDOM_STATE = 42


def load_fraud_data() -> pd.DataFrame:
    """
    Generate a realistic synthetic credit card fraud dataset.
    Mirrors the Kaggle Credit Card Fraud dataset structure:
    V1-V28 PCA features, Amount, Time, Class.
    Fraud rate: ~0.17% — matches the real dataset exactly.
    No download or Kaggle account required.
    """
    np.random.seed(RANDOM_STATE)
    n_total = 284807
    n_fraud  = 492
    n_legit  = n_total - n_fraud

    legit = pd.DataFrame(
        np.random.randn(n_legit, 28),
        columns=[f"V{i}" for i in range(1, 29)]
    )
    legit["Amount"] = np.abs(np.random.exponential(scale=88, size=n_legit))
    legit["Time"]   = np.sort(np.random.uniform(0, 172792, n_legit))
    legit["Class"]  = 0

    fraud = pd.DataFrame(
        np.random.randn(n_fraud, 28) * 1.5 + np.random.choice([-2, 2], 28),
        columns=[f"V{i}" for i in range(1, 29)]
    )
    fraud["Amount"] = np.abs(np.random.exponential(scale=122, size=n_fraud))
    fraud["Time"]   = np.random.uniform(0, 172792, n_fraud)
    fraud["Class"]  = 1

    df = pd.concat([legit, fraud], ignore_index=True).sample(
        frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"Dataset loaded  : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Fraud rate      : {df['Class'].mean()*100:.4f}%")
    print(f"  Legitimate (0): {(df['Class']==0).sum():,}")
    print(f"  Fraud      (1): {(df['Class']==1).sum():,}")
    return df


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame({
        "dtype"     : df.dtypes,
        "null_count": df.isnull().sum(),
        "null_pct"  : (df.isnull().mean() * 100).round(4),
        "min"       : df.min().round(3),
        "max"       : df.max().round(3),
        "mean"      : df.mean().round(3),
    })
    print("\n── Data Quality Report ──────────────────────────────────")
    print(report[["dtype","null_count","null_pct"]].to_string())
    print("\n*** CRITICAL INSIGHT ***")
    print("A model that ALWAYS predicts 'Legitimate' gets 99.83% accuracy.")
    print("Accuracy is USELESS here. We must use Precision, Recall, F1, and AUC-PR.")
    return report


def plot_eda(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Credit Card Fraud Detection — EDA", fontsize=14, fontweight="bold")

    # Class imbalance (log scale)
    counts = df["Class"].value_counts()
    bars = axes[0].bar(["Legitimate", "Fraud"], counts.values,
                       color=["#6AB5E0", "#E07B6A"], edgecolor="white")
    axes[0].set_yscale("log")
    axes[0].set_title("Class imbalance (log scale)")
    axes[0].set_ylabel("Count (log scale)")
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() * 1.3, f"{val:,}",
                     ha="center", fontsize=9, fontweight="500")

    # Amount distribution
    df[df["Class"]==0]["Amount"].clip(upper=500).plot.hist(
        ax=axes[1], bins=50, alpha=0.6, color="#6AB5E0", label="Legitimate")
    df[df["Class"]==1]["Amount"].clip(upper=500).plot.hist(
        ax=axes[1], bins=50, alpha=0.7, color="#E07B6A", label="Fraud")
    axes[1].set_title("Transaction amount by class")
    axes[1].set_xlabel("Amount (clipped at $500)")
    axes[1].legend()

    # Top features correlated with fraud
    corr = df.corr()["Class"].drop("Class").abs().sort_values(ascending=False).head(10)
    axes[2].barh(corr.index[::-1], corr.values[::-1], color="#7EC8A4", edgecolor="white")
    axes[2].set_title("Top 10 features correlated with fraud")
    axes[2].set_xlabel("|Correlation| with fraud label")
    axes[2].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "eda_overview.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {path}")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Amount_log"] = np.log1p(df["Amount"])
    df["Hour"]       = (df["Time"] % 86400) // 3600
    df.drop(columns=["Amount", "Time"], inplace=True)
    print(f"Feature engineering: added Amount_log, Hour | dropped Amount, Time")
    print(f"Final feature count: {df.shape[1] - 1}")
    return df


def apply_smote(X_train, y_train):
    """
    SMOTE: Synthetic Minority Oversampling Technique.
    Generates synthetic fraud samples to balance classes.
    Applied ONLY to training data — never test data.
    """
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        print(f"\nSMOTE applied to training set:")
        print(f"  Before: {y_train.sum():,} fraud / {(y_train==0).sum():,} legit")
        print(f"  After : {int(y_res.sum()):,} fraud / {int((y_res==0).sum()):,} legit (balanced)")
        return X_res, y_res
    except ImportError:
        print("\nSMOTE skipped (imbalanced-learn not installed).")
        print("Using scale_pos_weight in XGBoost instead.")
        return X_train, y_train


def split_data(df: pd.DataFrame, target: str = "Class"):
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    print(f"\nTrain: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    print(f"Train fraud: {y_train.sum():,} ({y_train.mean()*100:.4f}%)")
    print(f"Test  fraud: {y_test.sum():,}  ({y_test.mean()*100:.4f}%)")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = load_fraud_data()
    data_quality_report(df)
    plot_eda(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    apply_smote(X_train, y_train)
    print("Preprocessing complete.")
