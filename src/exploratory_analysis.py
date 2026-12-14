
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "raw" / "california_housing.csv"
FIGURE_DIR = BASE_DIR / "outputs" / "figures"
REPORT_DIR = BASE_DIR / "outputs" / "reports"


def load_data():
    """Load and validate the housing dataset."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    if df.empty:
        raise ValueError("The dataset is empty.")

    if df.isnull().values.any():
        raise ValueError("Missing values detected. Review the dataset.")

    return df


def generate_eda_report(df):
    """Generate descriptive statistics and correlation analysis."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "eda_report.txt"

    with open(report_path, "w", encoding="utf-8") as report:
        report.write("EXPLORATORY DATA ANALYSIS REPORT\n")
        report.write("=" * 50 + "\n\n")

        report.write(f"Dataset shape: {df.shape}\n")
        report.write(f"Duplicate rows: {df.duplicated().sum()}\n\n")

        report.write("DESCRIPTIVE STATISTICS\n")
        report.write(str(df.describe()) + "\n\n")

        report.write("CORRELATION WITH TARGET (MedHouseVal)\n")
        report.write(
            str(df.corr(numeric_only=True)["MedHouseVal"].sort_values(
                ascending=False
            ))
        )

    print(f"EDA report saved: {report_path}")


def generate_visualizations(df):
    """Create and save professional EDA visualizations."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # 1. Target distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(df["MedHouseVal"], bins=40, kde=True)
    plt.title("Distribution of Median House Values")
    plt.xlabel("Median House Value (units of $100,000)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "target_distribution.png", dpi=300)
    plt.close()

    # 2. Income vs house value
    plt.figure(figsize=(9, 5))
    sns.scatterplot(
        data=df.sample(min(3000, len(df)), random_state=42),
        x="MedInc",
        y="MedHouseVal",
        alpha=0.5
    )
    plt.title("Median Income vs Median House Value")
    plt.xlabel("Median Income")
    plt.ylabel("Median House Value")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "income_vs_house_value.png", dpi=300)
    plt.close()

    # 3. Correlation heatmap
    plt.figure(figsize=(11, 8))
    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()

    # 4. Geographic distribution
    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        df["Longitude"],
        df["Latitude"],
        c=df["MedHouseVal"],
        s=8,
        alpha=0.5,
        cmap="viridis"
    )
    plt.colorbar(scatter, label="Median House Value")
    plt.title("Geographic Distribution of House Values")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "geographic_distribution.png", dpi=300)
    plt.close()

    print("All EDA visualizations saved successfully.")


def main():
    print("Starting Exploratory Data Analysis...\n")

    df = load_data()

    print("Dataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")

    generate_eda_report(df)
    generate_visualizations(df)

    print("\nExploratory Data Analysis completed.")


if __name__ == "__main__":
    main()
