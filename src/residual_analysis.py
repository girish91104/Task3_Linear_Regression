
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "raw" / "california_housing.csv"
MODEL_FILE = BASE_DIR / "outputs" / "models" / "multiple_regression.pkl"
FIGURE_DIR = BASE_DIR / "outputs" / "figures"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

TARGET = "MedHouseVal"

FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]


def load_data():
    """Load dataset and saved regression model."""

    if not DATA_FILE.exists():
        raise FileNotFoundError("Housing dataset not found.")

    if not MODEL_FILE.exists():
        raise FileNotFoundError("Trained multiple regression model not found.")

    df = pd.read_csv(DATA_FILE)
    model = joblib.load(MODEL_FILE)

    return df, model


def calculate_residuals(df, model):
    """Recreate the test split and calculate prediction residuals."""

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    predictions = model.predict(X_test)
    residuals = y_test - predictions

    return y_test, predictions, residuals


def create_residual_plots(y_test, predictions, residuals):
    """Generate residual diagnostic visualizations."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # Residuals vs predicted values
    plt.figure(figsize=(9, 6))
    sns.scatterplot(x=predictions, y=residuals, alpha=0.4)
    plt.axhline(y=0, linestyle="--")
    plt.xlabel("Predicted House Value")
    plt.ylabel("Residual")
    plt.title("Residuals vs Predicted Values")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "residuals_vs_predicted.png", dpi=300)
    plt.close()

    # Residual distribution
    plt.figure(figsize=(9, 6))
    sns.histplot(residuals, bins=40, kde=True)
    plt.xlabel("Residual")
    plt.title("Distribution of Regression Residuals")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "residual_distribution.png", dpi=300)
    plt.close()

    # Actual vs predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.4)

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("Actual House Value")
    plt.ylabel("Predicted House Value")
    plt.title("Multiple Regression: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "multiple_regression_diagnostic.png", dpi=300)
    plt.close()

    print("Residual plots saved successfully.")


def calculate_vif(df):
    """Calculate Variance Inflation Factor for each feature."""

    X = df[FEATURES]

    # Add intercept for VIF calculation
    X_with_constant = sm.add_constant(X)

    vif_data = pd.DataFrame({
        "Feature": X_with_constant.columns,
        "VIF": [
            variance_inflation_factor(
                X_with_constant.values,
                index
            )
            for index in range(X_with_constant.shape[1])
        ]
    })

    # Intercept VIF is not used for interpretation
    vif_data = vif_data[vif_data["Feature"] != "const"]

    vif_data.to_csv(
        REPORT_DIR / "multicollinearity_vif.csv",
        index=False
    )

    return vif_data


def save_residual_report(residuals, vif_data):
    """Save residual statistics and VIF interpretation."""

    report_file = REPORT_DIR / "residual_analysis.txt"

    with open(report_file, "w", encoding="utf-8") as report:

        report.write("RESIDUAL ANALYSIS REPORT\n")
        report.write("=" * 45 + "\n\n")

        report.write("RESIDUAL STATISTICS\n")
        report.write(str(residuals.describe()) + "\n\n")

        report.write("MEAN RESIDUAL\n")
        report.write(f"{residuals.mean():.6f}\n\n")

        report.write("MULTICOLLINEARITY - VIF\n")
        report.write(vif_data.to_string(index=False) + "\n\n")

        report.write("VIF INTERPRETATION\n")
        report.write(
            "VIF values near 1 generally indicate low "
            "multicollinearity. Higher values indicate "
            "stronger relationships with other predictors. "
            "A VIF above 5 is often used as a warning threshold, "
            "not an absolute rule.\n"
        )

    print(f"Analysis report saved: {report_file}")


def main():
    print("Starting residual and multicollinearity analysis...\n")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df, model = load_data()

    y_test, predictions, residuals = calculate_residuals(df, model)

    create_residual_plots(y_test, predictions, residuals)

    vif_data = calculate_vif(df)

    save_residual_report(residuals, vif_data)

    print("\nVIF results:")
    print(vif_data.to_string(index=False))

    print("\nResidual analysis completed successfully.")


if __name__ == "__main__":
    main()
