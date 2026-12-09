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

    # Handle missing values
    steps.append(
        ("imputer", SimpleImputer(strategy="median"))
    )

    # Apply scaling for experiments 2 and 3
    if experiment in [
        "Cleaned + Scaled",
        "Cleaned + Scaled + Feature Selection"
    ]:

        steps.append(
            ("scaler", StandardScaler())
        )

    # Apply feature selection ONLY for experiment 3
    if experiment == "Cleaned + Scaled + Feature Selection":

        steps.append(
            ("feature_selection", SelectKBest(score_func=f_classif, k=5))
        )

    # Add classifier LAST
    steps.append(("classifier", clone(model)))

    return Pipeline(steps)


# --------------------------------------------------
# 3. Main program
# --------------------------------------------------

def main():

    os.makedirs("results", exist_ok=True)

    # Load dataset
    data = load_data()

    print("\nDataset loaded successfully!")
    print("Dataset shape:", data.shape)

    print("\nFirst five rows:")
    print(data.head())

    # Separate input features and target
    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    # Visualize dataset
    plot_outcome_distribution(data)
    plot_correlation(data)

    # Clean invalid zero values for experiments 2 and 3
    X_cleaned = clean_data(X)

    # Create one shared train/test split for all experiments
    X_train_original, X_test_original, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Use the same row indices for cleaned data
    X_train_cleaned = X_cleaned.loc[X_train_original.index]
    X_test_cleaned = X_cleaned.loc[X_test_original.index]

    # Define the three experiments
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

    # Get the three machine learning models
    models = get_models()

    # Cross-validation setup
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

    # Store results
    cv_results = []
    test_results = []
    curve_data = []
    confusion_data = []

    # Track the best model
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

            # Create the complete pipeline
            pipeline = create_pipeline(model, experiment_name)

            # Cross-validation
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

            # Fit the complete pipeline
            pipeline.fit(X_train_exp, y_train)

            # Evaluate on test data
            test_result = evaluate_model(
                pipeline,
                X_test_exp,
                y_test
            )

            test_result["Model"] = model_name
            test_result["Experiment"] = experiment_name

            test_results.append(test_result)

            # Save predictions and probabilities for plots
            predictions = pipeline.predict(X_test_exp)

            probabilities = pipeline.predict_proba(X_test_exp)[:, 1]

            display_name = f"{experiment_name} - {model_name}"

            curve_data.append(
                (display_name, (y_test, probabilities))
            )

            confusion_data.append(
                (display_name, y_test, predictions)
            )

            # Select best model using mean CV F1-score
            current_f1 = cv_result["F1-score"]

            if current_f1 > best_f1:

                best_f1 = current_f1

                # Save the COMPLETE fitted pipeline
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

    # Verify the saved model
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

