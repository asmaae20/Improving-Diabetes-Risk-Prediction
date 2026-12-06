
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# Columns where zero represents an invalid measurement
INVALID_ZERO_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]


def clean_data(data):

    data = data.copy()

    # Replace invalid zero values with missing values
    for column in INVALID_ZERO_COLUMNS:
        data[column] = data[column].replace(0, np.nan)

    return data


def split_data(data):

    # Separate features and target
    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def create_preprocessor(scale=True):

    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        steps.append(("scaler", StandardScaler()))

    from sklearn.pipeline import Pipeline

    return Pipeline(steps)

