from pathlib import Path

from sklearn.datasets import fetch_california_housing


# Project directories
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

DATA_FILE = RAW_DATA_DIR / "california_housing.csv"
PROFILE_FILE = REPORT_DIR / "dataset_profile.txt"


def download_dataset():
    """Download and save the California Housing dataset."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading California Housing dataset...")

    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame

    # Validate expected columns
    expected_columns = {
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude",
        "MedHouseVal"
    }

    if set(df.columns) != expected_columns:
        raise ValueError("Dataset columns do not match expectations.")

    # Save dataset
    df.to_csv(DATA_FILE, index=False)

    # Generate dataset profile
    with open(PROFILE_FILE, "w", encoding="utf-8") as report:
        report.write("CALIFORNIA HOUSING DATASET PROFILE\n")
        report.write("=" * 45 + "\n\n")
        report.write(f"Rows: {df.shape[0]}\n")
        report.write(f"Columns: {df.shape[1]}\n\n")
        report.write("DATA TYPES:\n")
        report.write(str(df.dtypes) + "\n\n")
        report.write("MISSING VALUES:\n")
        report.write(str(df.isnull().sum()) + "\n\n")
        report.write(f"Duplicate rows: {df.duplicated().sum()}\n\n")
        report.write("SUMMARY STATISTICS:\n")
        report.write(str(df.describe()))

    print("\nDataset downloaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"CSV saved to: {DATA_FILE}")
    print(f"Profile saved to: {PROFILE_FILE}")

    print("\nFirst five rows:")
    print(df.head())


if __name__ == "__main__":
    download_dataset()