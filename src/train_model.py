
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "raw" / "california_housing.csv"
FIGURE_DIR = BASE_DIR / "outputs" / "figures"
REPORT_DIR = BASE_DIR / "outputs" / "reports"
MODEL_DIR = BASE_DIR / "outputs" / "models"

TARGET = "MedHouseVal"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def load_data():
    """Load and validate the dataset."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    if df.isnull().values.any():
        raise ValueError("Dataset contains missing values.")

    return df


def evaluate_model(model_name, y_test, predictions):
    """Calculate regression evaluation metrics."""

    return {
        "Model": model_name,
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2 Score": r2_score(y_test, predictions)
    }


def save_regression_plot(X_test, y_test, predictions, model_name):
    """Save actual-versus-predicted visualization."""

    plt.figure(figsize=(8, 6))

    plt.scatter(y_test, predictions, alpha=0.4)

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        label="Perfect prediction"
    )

    plt.xlabel("Actual House Value")
    plt.ylabel("Predicted House Value")
    plt.title(f"{model_name}: Actual vs Predicted")
    plt.legend()
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    plt.savefig(FIGURE_DIR / f"{filename}_actual_vs_predicted.png", dpi=300)
    plt.close()


def save_simple_regression_plot(X_test, y_test, model):
    """Plot observations and the fitted simple regression line."""

    feature = "MedInc"

    sorted_indices = X_test[feature].argsort()
    sorted_X = X_test.iloc[sorted_indices]

    predictions = model.predict(sorted_X)

    plt.figure(figsize=(9, 6))

    plt.scatter(
        X_test[feature],
        y_test,
        alpha=0.3,
        label="Actual observations"
    )

    plt.plot(
        sorted_X[feature],
        predictions,
        linewidth=2,
        label="Regression line"
    )

    plt.xlabel("Median Income")
    plt.ylabel("Median House Value")
    plt.title("Simple Linear Regression: Income vs House Value")
    plt.legend()
    plt.tight_layout()

    plt.savefig(FIGURE_DIR / "simple_regression_line.png", dpi=300)
    plt.close()


def main():
    print("Starting Linear Regression Model Training...\n")

    # Create output directories
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    # Define target
    y = df[TARGET]

    # Define two feature sets
    experiments = {
        "Simple Regression": ["MedInc"],
        "Multiple Regression": [
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude"
        ]
    }

    results = []
    coefficient_reports = []

    for model_name, features in experiments.items():

        print(f"\nTraining {model_name}...")

        X = df[features]

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE
        )

        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Generate predictions
        predictions = model.predict(X_test)

        # Evaluate model
        metrics = evaluate_model(
            model_name,
            y_test,
            predictions
        )

        results.append(metrics)

        # Save model
        model_filename = model_name.lower().replace(" ", "_")
        joblib.dump(model, MODEL_DIR / f"{model_filename}.pkl")

        # Save coefficients
        coefficient_reports.append({
            "Model": model_name,
            "Feature": "Intercept",
            "Coefficient": model.intercept_
        })

        for feature, coefficient in zip(features, model.coef_):
            coefficient_reports.append({
                "Model": model_name,
                "Feature": feature,
                "Coefficient": coefficient
            })

        # Save prediction visualizations
        save_regression_plot(
            X_test,
            y_test,
            predictions,
            model_name
        )

        if model_name == "Simple Regression":
            save_simple_regression_plot(X_test, y_test, model)

        print(f"MAE: {metrics['MAE']:.4f}")
        print(f"MSE: {metrics['MSE']:.4f}")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"R2 Score: {metrics['R2 Score']:.4f}")

    # Save evaluation results
    results_df = pd.DataFrame(results)
    results_df.to_csv(REPORT_DIR / "model_evaluation.csv", index=False)

    # Save coefficients
    coefficients_df = pd.DataFrame(coefficient_reports)
    coefficients_df.to_csv(
        REPORT_DIR / "model_coefficients.csv",
        index=False
    )

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    print("\nModel training completed successfully.")
    print(f"Evaluation report: {REPORT_DIR / 'model_evaluation.csv'}")
    print(f"Coefficient report: {REPORT_DIR / 'model_coefficients.csv'}")
    print(f"Saved models in: {MODEL_DIR}")


if __name__ == "__main__":
    main()
