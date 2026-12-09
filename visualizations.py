
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

# Create results folder
os.makedirs("results", exist_ok=True)


# ==========================================
# 1. OUTCOME DISTRIBUTION
# ==========================================

def plot_outcome_distribution(data):

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=data,
        x="Outcome"
    )

    plt.title("Diabetes Outcome Distribution")
    plt.xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
    plt.ylabel("Number of Individuals")

    plt.tight_layout()
    plt.savefig("results/outcome_distribution.png")
    plt.show()


# ==========================================
# 2. CORRELATION HEATMAP
# ==========================================

def plot_correlation(data):

    plt.figure(figsize=(10, 8))

    correlation = data.corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()
    plt.savefig("results/correlation_heatmap.png")
    plt.show()


# ==========================================
# 3. MODEL COMPARISON
# ==========================================

def plot_model_comparison(results):

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=results,
        x="Model",
        y="F1-score",
        hue="Experiment"
    )

    plt.title("Machine Learning Model Comparison")
    plt.xlabel("Machine Learning Model")
    plt.ylabel("F1-score")
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.savefig("results/model_comparison.png")
    plt.show()


# ==========================================
# 4. CONFUSION MATRIX
# ==========================================

def plot_confusion_matrix(y_test, predictions, model_name):

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        cmap="Blues",
        colorbar=False,
        ax=ax,
        display_labels=["No Diabetes", "Diabetes"]
    )

    ax.set_title(f"Confusion Matrix - {model_name}")

    fig.tight_layout()

    fig.savefig(
        f"results/confusion_matrix_{model_name.replace(' ', '_')}.png"
    )

    plt.show()
    plt.close(fig)

# ==========================================
# 5. FEATURE IMPORTANCE
# ==========================================

def plot_feature_importance(importance_df):

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Health Measurements")

    plt.tight_layout()
    plt.savefig("results/feature_importance.png")
    plt.show()


# ==========================================
# 6. ROC CURVES
# ==========================================

def plot_roc_curves(curve_data):

    from sklearn.metrics import roc_curve, auc
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 7))

    for model_name, (y_test, probabilities) in curve_data.items():

        fpr, tpr, thresholds = roc_curve(y_test, probabilities)
        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC = {roc_auc:.2f})"
        )

    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.grid()

    plt.savefig("results/roc_curves.png")
    plt.show()

# ==========================================
# 7. PRECISION-RECALL CURVES
# ==========================================

def plot_precision_recall(curve_data):

    from sklearn.metrics import precision_recall_curve, average_precision_score
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 7))

    for model_name, (y_test, probabilities) in curve_data.items():

        precision, recall, thresholds = precision_recall_curve(
            y_test,
            probabilities
        )

        average_precision = average_precision_score(
            y_test,
            probabilities
        )

        plt.plot(
            recall,
            precision,
            label=f"{model_name} (AP = {average_precision:.2f})"
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison")
    plt.legend()
    plt.grid()

    plt.savefig("results/precision_recall_curves.png")
    plt.show()

