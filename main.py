# python main.py

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from models import get_models
from preprocessing import clean_data
from evaluation import evaluate_model
from sklearn.base import clone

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

    return data


# --------------------------------------------------
# 2. Create the machine learning pipeline
# --------------------------------------------------

def create_pipeline(model, experiment):

    steps = []

    steps.append(
        ("imputer", SimpleImputer(strategy="median"))
    )

    if experiment in [
        "Cleaned + Scaled",
        "Cleaned + Scaled + Feature Selection"
    ]:

        steps.append(
            ("scaler", StandardScaler())
        )

    if experiment == "Cleaned + Scaled + Feature Selection":

        steps.append(
            ("feature_selection", SelectKBest(score_func=f_classif, k=5))
        )

    steps.append(("classifier", clone(model)))

    return Pipeline(steps)


# --------------------------------------------------
# 3. Main program
# --------------------------------------------------

def main():

    os.makedirs("results", exist_ok=True)

    data = load_data()

    print("\nDataset loaded successfully!")
    print("Dataset shape:", data.shape)

    print("\nFirst five rows:")
    print(data.head())

    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    plot_outcome_distribution(data)
    plot_correlation(data)

    X_cleaned = clean_data(X)

    X_train_original, X_test_original, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train_cleaned = X_cleaned.loc[X_train_original.index]
    X_test_cleaned = X_cleaned.loc[X_test_original.index]

    experiments = {
        "Original Data": (
            X_train_original,
            X_test_original
        ),

        "Cleaned + Scaled": (
            X_train_cleaned,
            X_test_cleaned
        ),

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

    scoring = [
        "accuracy",
        "precision",
        "recall",
        "f1"
    ]

    cv_results = []
    test_results = []
    curve_data = []
    confusion_data = []

    best_model = None
    best_f1 = -1
    best_experiment = None
    best_model_name = None

    # --------------------------------------------------
    # 4. Train and evaluate all models
    # --------------------------------------------------

    for experiment_name, (X_train_exp, X_test_exp) in experiments.items():

        print("\n======================================")
        print("Experiment:", experiment_name)
        print("======================================")

        for model_name, model in models.items():

            print("\nTraining:", model_name)

            pipeline = create_pipeline(model, experiment_name)

            scores = cross_validate(
                pipeline,
                X_train_exp,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1
            )

            cv_result = {
                "Model": model_name,
                "Experiment": experiment_name,
                "Accuracy": scores["test_accuracy"].mean(),
                "Precision": scores["test_precision"].mean(),
                "Recall": scores["test_recall"].mean(),
                "F1-score": scores["test_f1"].mean()
            }

            cv_results.append(cv_result)

            print("\nCross-validation results:")
            print(pd.Series(cv_result).to_string())

            pipeline.fit(X_train_exp, y_train)

            test_result = evaluate_model(
                pipeline,
                X_test_exp,
                y_test
            )

            test_result["Model"] = model_name
            test_result["Experiment"] = experiment_name

            test_results.append(test_result)

            predictions = pipeline.predict(X_test_exp)

            probabilities = pipeline.predict_proba(X_test_exp)[:, 1]

            display_name = f"{experiment_name} - {model_name}"

            curve_data.append(
                (display_name, (y_test, probabilities))
            )

            confusion_data.append(
                (display_name, y_test, predictions)
            )

            current_f1 = cv_result["F1-score"]

            if current_f1 > best_f1:

                best_f1 = current_f1

                best_model = pipeline

                best_experiment = experiment_name
                best_model_name = model_name

    # --------------------------------------------------
    # 5. Save the best complete pipeline
    # --------------------------------------------------

    model_bundle = {
        "model": best_model,
        "experiment": best_experiment,
        "model_name": best_model_name,
        "feature_names": list(X.columns)
    }

    model_path = "results/best_diabetes_model.joblib"

    joblib.dump(model_bundle, model_path)

    print("\n======================================")
    print("BEST MODEL")
    print("======================================")

    print("Model:", best_model_name)
    print("Experiment:", best_experiment)
    print("Cross-validation F1-score:", round(best_f1, 4))

    saved_bundle = joblib.load(model_path)
    saved_model = saved_bundle["model"]

    print("\nSaved pipeline steps:")
    print(list(saved_model.named_steps.keys()))

    print(
        "\nNumber of features expected by classifier:",
        saved_model.named_steps["classifier"].n_features_in_
    )

    if "feature_selection" in saved_model.named_steps:

        selector = saved_model.named_steps["feature_selection"]

        print(
            "Number of features selected:",
            selector.get_support().sum()
        )

    else:

        print("Feature selection was not used in the best model.")

    print("\nSaved model to:", model_path)

    # --------------------------------------------------
    # 6. Save results as CSV files
    # --------------------------------------------------

    cv_results_df = pd.DataFrame(cv_results)
    test_results_df = pd.DataFrame(test_results)

    cv_results_df.to_csv(
        "results/cross_validation_results.csv",
        index=False
    )

    test_results_df.to_csv(
        "results/test_results.csv",
        index=False
    )

    print("\nCross-validation results:")
    print(cv_results_df.round(3))

    print("\nTest results:")
    print(test_results_df.round(3))

    # --------------------------------------------------
    # 7. Generate visualizations
    # --------------------------------------------------

    plot_model_comparison(test_results_df)

    for name, actual, predicted in confusion_data:

        plot_confusion_matrix(
            actual,
            predicted,
            name
        )

    plot_roc_curves(dict(curve_data))

    plot_precision_recall(dict(curve_data))

    print("\n======================================")
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("======================================")


if __name__ == "__main__":
    main()

