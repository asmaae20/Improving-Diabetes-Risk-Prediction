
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

