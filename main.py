
import os
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from models import get_models
from preprocessing import clean_data
from evaluation import evaluate_model
from visualizations import (
    plot_outcome_distribution,
    plot_correlation,
    plot_model_comparison,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_precision_recall
)


# --------------------------------------------------
# 1. Load the dataset
# --------------------------------------------------

def load_data():
    url = (
        "https://raw.githubusercontent.com/"
        "jbrownlee/Datasets/master/"
        "pima-indians-diabetes.data.csv"
    )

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

    data = pd.read_csv(url, names=columns)

    print("\nDataset loaded successfully!")
    print("Dataset shape:", data.shape)
    print(data.head())

    return data


# --------------------------------------------------
# 2. Create preprocessing pipeline
# --------------------------------------------------

def create_pipeline(model, experiment):

    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if experiment in ["Cleaned + Scaled", "Cleaned + Scaled + Feature Selection"]:
        steps.append(("scaler", StandardScaler()))

    if experiment == "Cleaned + Scaled + Feature Selection":
        steps.append(
            ("feature_selection", SelectKBest(score_func=f_classif, k=5))
        )

    steps.append(("classifier", model))

    return Pipeline(steps)


# --------------------------------------------------
# 3. Main program
# --------------------------------------------------

def main():

    os.makedirs("results", exist_ok=True)

    # Load data
    data = load_data()

    # Explore the dataset
    print("\nMissing values:")
    print(data.isnull().sum())

    # Visualizations
    plot_outcome_distribution(data)
    plot_correlation(data)

    # Separate features and target
    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    # Clean invalid zero values
    X_cleaned = clean_data(X)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Use the same split for cleaned data
    X_train_cleaned = X_cleaned.loc[X_train.index]
    X_test_cleaned = X_cleaned.loc[X_test.index]

    # Define experiments
    experiments = {
        "Original Data": (X_train, X_test),
        "Cleaned + Scaled": (X_train_cleaned, X_test_cleaned),
        "Cleaned + Scaled + Feature Selection": (
            X_train_cleaned,
            X_test_cleaned
        )
    }

    models = get_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_results = []
    test_results = []
    curve_data = {}
    confusion_data = {}

    # --------------------------------------------------
    # 4. Train and evaluate models
    # --------------------------------------------------

    for experiment_name, (X_train_exp, X_test_exp) in experiments.items():

        print("\n" + "=" * 60)
        print("EXPERIMENT:", experiment_name)
        print("=" * 60)

        for model_name, model in models.items():

            print("\nModel:", model_name)

            pipeline = create_pipeline(model, experiment_name)

            # Cross-validation on training data
            scores = cross_validate(
                pipeline,
                X_train_exp,
                y_train,
                cv=cv,
                scoring={
                    "accuracy": "accuracy",
                    "precision": "precision",
                    "recall": "recall",
                    "f1": "f1"
                },
                n_jobs=-1
            )

            cv_result = {
                "Experiment": experiment_name,
                "Model": model_name,
                "Accuracy": scores["test_accuracy"].mean(),
                "Precision": scores["test_precision"].mean(),
                "Recall": scores["test_recall"].mean(),
                "F1-score": scores["test_f1"].mean()
            }

            cv_results.append(cv_result)

            print("\nCross-validation results:")
            print(pd.Series(cv_result).to_string())

            # Fit on the full training split
            pipeline.fit(X_train_exp, y_train)

            # Evaluate on the held-out test set
            test_metrics = evaluate_model(
                pipeline,
                X_test_exp,
                y_test
            )

            test_metrics["Experiment"] = experiment_name
            test_metrics["Model"] = model_name
            test_results.append(test_metrics)

            # Predictions for visualizations
            predictions = pipeline.predict(X_test_exp)

            confusion_data[
                f"{experiment_name} - {model_name}"
            ] = (y_test, predictions)

            # Probability scores for ROC and precision-recall curves
            if hasattr(pipeline, "predict_proba"):
                probabilities = pipeline.predict_proba(X_test_exp)[:, 1]

                curve_data[
                    f"{experiment_name} - {model_name}"
                ] = (y_test, probabilities)

    # --------------------------------------------------
    # 5. Save results
    # --------------------------------------------------

    cv_df = pd.DataFrame(cv_results)
    test_df = pd.DataFrame(test_results)

    cv_df.to_csv("results/cross_validation_results.csv", index=False)
    test_df.to_csv("results/test_results.csv", index=False)

    print("\n\nCROSS-VALIDATION COMPARISON")
    print(cv_df.round(3).to_string(index=False))

    print("\n\nTEST SET COMPARISON")
    print(test_df.round(3).to_string(index=False))

    # --------------------------------------------------
    # 6. Create comparison visualizations
    # --------------------------------------------------

    plot_model_comparison(cv_df)

    for name, (actual, predicted) in confusion_data.items():
        plot_confusion_matrix(actual, predicted, name)

    plot_roc_curves(curve_data)
    plot_precision_recall(curve_data)

    if curve_data:
        plot_roc_curves(curve_data)
        plot_precision_recall(curve_data)


    # Save the full results
    print("\nAll results have been saved in the results folder.")
    print("Project completed successfully!")


# --------------------------------------------------
# 7. Run the program
# --------------------------------------------------

if __name__ == "__main__":
    main()
