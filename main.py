
import os
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from models import get_models

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# ==========================================
# 1. LOAD DATASET
# ==========================================

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

if not os.path.exists("diabetes.csv"):
    urllib.request.urlretrieve(url, "diabetes.csv")

data = pd.read_csv("diabetes.csv", header=None)
data.columns = columns

print("Dataset loaded successfully!")
print(data.head())

print("\nDataset information:")
print(data.info())

print("\nDataset shape:")
print(data.shape)

# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# ==========================================
# 3. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 4. DATA PREPROCESSING
# ==========================================

invalid_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

X_clean = X.copy()

# Replace invalid zero values with missing values
for column in invalid_columns:
    X_clean[column] = X_clean[column].replace(0, np.nan)

X_clean_train = X_clean.loc[X_train.index]
X_clean_test = X_clean.loc[X_test.index]

# ==========================================
# 5. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced"
    )
}

# ==========================================
# 6. CREATE MODEL PIPELINES
# ==========================================

def create_pipeline(model, approach):

    steps = []

    # Handle missing values
    steps.append((
        "imputer",
        SimpleImputer(strategy="median")
    ))

    # Apply scaling
    if approach != "original":
        steps.append((
            "scaler",
            StandardScaler()
        ))

    # Feature selection
    if approach == "selected":
        steps.append((
            "feature_selection",
            SelectKBest(score_func=f_classif, k=5)
        ))

    steps.append(("classifier", model))

    return Pipeline(steps)


# ==========================================
# 7. EXPERIMENTS
# ==========================================

experiments = {
    "Original data": "original",
    "Cleaned and scaled": "cleaned",
    "Feature selection": "selected"
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1"
]

cv_results = []
test_results = []

# ==========================================
# 8. TRAIN AND EVALUATE MODELS
# ==========================================

for experiment_name, approach in experiments.items():

    print("\n================================")
    print(experiment_name)
    print("================================")

    for model_name, model in models.items():

        pipeline = create_pipeline(model, approach)

        if approach == "original":
            train_features = X_train
            test_features = X_test
        else:
            train_features = X_clean_train
            test_features = X_clean_test

        # Stratified 5-fold cross-validation
        scores = cross_validate(
            pipeline,
            train_features,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        cv_results.append({
            "Experiment": experiment_name,
            "Model": model_name,
            "Accuracy": scores["test_accuracy"].mean(),
            "Precision": scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1-score": scores["test_f1"].mean()
        })

        # Train final model
        pipeline.fit(train_features, y_train)

        # Predict test data
        predictions = pipeline.predict(test_features)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        test_results.append({
            "Experiment": experiment_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1
        })

        print("\nModel:", model_name)
        print("Accuracy:", round(accuracy, 3))
        print("Precision:", round(precision, 3))
        print("Recall:", round(recall, 3))
        print("F1-score:", round(f1, 3))

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

# ==========================================
# 9. SAVE RESULTS
# ==========================================

cv_df = pd.DataFrame(cv_results)
test_df = pd.DataFrame(test_results)

os.makedirs("results", exist_ok=True)

cv_df.to_csv(
    "results/cross_validation_results.csv",
    index=False
)

test_df.to_csv(
    "results/test_results.csv",
    index=False
)

print("\nCROSS-VALIDATION RESULTS")
print(cv_df.round(3))

print("\nTEST RESULTS")
print(test_df.round(3))

# ==========================================
# 10. MODEL COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(12, 6))

sns.barplot(
    data=cv_df,
    x="Model",
    y="F1-score",
    hue="Experiment"
)

plt.title("Comparison of Machine Learning Models")
plt.ylabel("Cross-validation F1-score")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig("results/model_comparison.png")
plt.show()

# ==========================================
# 11. CONFUSION MATRICES
# ==========================================

fig, axes = plt.subplots(3, 3, figsize=(12, 11))

plot_index = 0

for experiment_name, approach in experiments.items():

    if approach == "original":
        train_features = X_train
        test_features = X_test
    else:
        train_features = X_clean_train
        test_features = X_clean_test

    for model_name, model in models.items():

        pipeline = create_pipeline(model, approach)

        pipeline.fit(train_features, y_train)

        predictions = pipeline.predict(test_features)

        ax = axes.flat[plot_index]

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            ax=ax,
            colorbar=False
        )

        ax.set_title(
            model_name + "\n" + experiment_name
        )

        plot_index += 1

plt.tight_layout()
plt.savefig("results/confusion_matrices.png")
plt.show()

# ==========================================
# 12. FEATURE SELECTION
# ==========================================

feature_pipeline = create_pipeline(
    LogisticRegression(max_iter=2000),
    "selected"
)

feature_pipeline.fit(X_clean_train, y_train)

selector = feature_pipeline.named_steps[
    "feature_selection"
]

selected_features = X.columns[
    selector.get_support()
]

print("\nSelected Features:")
print(list(selected_features))

print("\nProject completed successfully!")


# ==========================================
# 13. EXPLORATORY DATA ANALYSIS
# ==========================================

print("\nEXPLORATORY DATA ANALYSIS")

# Dataset statistics
print("\nStatistical Summary:")
print(data.describe())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Check diabetes outcome distribution
print("\nDiabetes Outcome Distribution:")
print(data["Outcome"].value_counts())

# Plot diabetes outcome distribution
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
# 14. CORRELATION HEATMAP
# ==========================================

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
# 15. FEATURE IMPORTANCE
# ==========================================

# Prepare cleaned training data
imputer = SimpleImputer(strategy="median")

X_train_imputed = pd.DataFrame(
    imputer.fit_transform(X_clean_train),
    columns=X.columns,
    index=X_clean_train.index
)

# Train Random Forest
rf_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

rf_model.fit(X_train_imputed, y_train)

# Get feature importance
importance = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df)

# Plot feature importance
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

importance_df.to_csv(
    "results/feature_importance.csv",
    index=False
)


# ==========================================
# 16. ROC CURVES
# ==========================================

from sklearn.metrics import roc_curve, roc_auc_score

plt.figure(figsize=(9, 7))

for model_name, model in models.items():

    pipeline = create_pipeline(model, "cleaned")

    pipeline.fit(X_clean_train, y_train)

    probabilities = pipeline.predict_proba(
        X_clean_test
    )[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc_score = roc_auc_score(
        y_test,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc_score:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.tight_layout()

plt.savefig("results/roc_curves.png")
plt.show()


# ==========================================
# 17. PRECISION-RECALL CURVES
# ==========================================

from sklearn.metrics import precision_recall_curve, average_precision_score

plt.figure(figsize=(9, 7))

for model_name, model in models.items():

    pipeline = create_pipeline(model, "cleaned")

    pipeline.fit(X_clean_train, y_train)

    probabilities = pipeline.predict_proba(
        X_clean_test
    )[:, 1]

    precision_values, recall_values, thresholds = (
        precision_recall_curve(
            y_test,
            probabilities
        )
    )

    ap_score = average_precision_score(
        y_test,
        probabilities
    )

    plt.plot(
        recall_values,
        precision_values,
        label=f"{model_name} (AP = {ap_score:.3f})"
    )

plt.title("Precision-Recall Curve Comparison")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()
plt.tight_layout()

plt.savefig("results/precision_recall_curves.png")
plt.show()


# ==========================================
# 18. BEST MODEL IDENTIFICATION
# ==========================================

print("\nBEST MODEL COMPARISON")

best_models = cv_df.loc[
    cv_df.groupby("Experiment")["F1-score"].idxmax()
]

print("\nBest model for each experiment:")
print(
    best_models[
        ["Experiment", "Model", "Accuracy", "Precision",
         "Recall", "F1-score"]
    ].round(3)
)

# Overall best model and experiment
best_row = cv_df.loc[cv_df["F1-score"].idxmax()]

print("\nOverall Best Model:")
print("Experiment:", best_row["Experiment"])
print("Model:", best_row["Model"])
print("F1-score:", round(best_row["F1-score"], 3))

best_models.to_csv(
    "results/best_models.csv",
    index=False
)
