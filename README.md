# California Housing Price Prediction using Linear Regression

## Project Overview

This project implements Simple Linear Regression and Multiple Linear Regression using the California Housing dataset.

The objective is to understand how regression models work, train and evaluate them, interpret their coefficients, and examine model assumptions through residual analysis and multicollinearity checks.

## Objectives

- Explore and understand a real-world housing dataset.
- Perform exploratory data analysis (EDA).
- Build a Simple Linear Regression model.
- Build a Multiple Linear Regression model.
- Evaluate models using MAE, MSE, RMSE, and R².
- Interpret regression coefficients.
- Analyze residuals and multicollinearity using VIF.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Statsmodels

## Dataset

**Dataset:** California Housing Dataset  
**Source:** Scikit-learn's built-in California Housing dataset  
**Records:** 20,640  
**Columns:** 9 (8 features and 1 target)

### Features

| Feature | Description |
|---|---|
| MedInc | Median income |
| HouseAge | Median house age |
| AveRooms | Average rooms |
| AveBedrms | Average bedrooms |
| Population | Population |
| AveOccup | Average household occupancy |
| Latitude | Geographic latitude |
| Longitude | Geographic longitude |

**Target:** `MedHouseVal` — median house value, expressed in units of $100,000.

Note: The dataset represents California census block groups based on 1990 census data. It does not represent individual house listings. Target values are capped in the original dataset.

## Project Structure

```text
Task3_Linear_Regression/
│
├── data/
│   └── raw/
│       └── california_housing.csv
│
├── outputs/
│   ├── figures/
│   ├── models/
│   └── reports/
│
├── src/
│   ├── exploratory_analysis.py
│   ├── train_model.py
│   └── residual_analysis.py
│
├── download_dataset.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Project Workflow

### 1. Dataset Collection

Downloaded the California Housing dataset and saved it as a CSV file.

### 2. Exploratory Data Analysis

- Checked dataset dimensions and duplicate records.
- Generated descriptive statistics.
- Examined correlations between features and the target.
- Created visualizations to understand distributions and relationships.

### 3. Model Development

Two regression models were implemented:

**Simple Linear Regression**
- Uses `MedInc` as the only predictor.
- Examines the relationship between median income and median house value.

**Multiple Linear Regression**
- Uses all eight available features.
- Examines how multiple predictors contribute to house-value predictions.

The dataset was split into 80% training data and 20% testing data using `random_state=42`.

### 4. Model Evaluation

Models were evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### 5. Residual and Multicollinearity Analysis

- Generated residual diagnostic plots.
- Examined residual statistics.
- Calculated Variance Inflation Factor (VIF) to identify potential multicollinearity among predictors.

## Model Results

| Metric | Simple Regression | Multiple Regression |
|---|---:|---:|
| MAE | 0.6299 | 0.5332 |
| MSE | 0.7091 | 0.5559 |
| RMSE | 0.8421 | 0.7456 |
| R² Score | 0.4589 | 0.5758 |

### Result Interpretation

Multiple Linear Regression performed better than Simple Linear Regression on the selected test split.

The Multiple Regression model achieved an R² score of approximately 0.5758, meaning it explains about 57.58% of the variation in the test-set target values.

Its MAE of 0.5332 corresponds to approximately $53,320 in the dataset's target units.

These results describe performance on this particular test split and should not be interpreted as a guarantee of real-world prediction accuracy.

## Multicollinearity Findings

The VIF analysis identified elevated values for some predictors:

| Feature | VIF |
|---|---:|
| AveRooms | 8.34 |
| AveBedrms | 6.99 |
| Latitude | 9.30 |
| Longitude | 8.96 |

These values suggest potential multicollinearity. This can make individual regression coefficients less stable and more difficult to interpret.

VIF thresholds are guidelines rather than absolute rules.

## Visualizations

The project generates visualizations covering:

- Target variable distribution
- Income versus house value
- Feature correlation heatmap
- Geographic distribution
- Actual versus predicted values
- Simple regression line
- Residual distribution
- Residuals versus predicted values

All generated figures are stored in `outputs/figures/`.

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Task3_Linear_Regression
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

```bash
python download_dataset.py
```

### 5. Perform exploratory data analysis

```bash
python src/exploratory_analysis.py
```

### 6. Train and evaluate regression models

```bash
python src/train_model.py
```

### 7. Perform residual and VIF analysis

```bash
python src/residual_analysis.py
```

## Key Learnings

- Understanding the fundamentals of linear regression.
- Difference between simple and multiple linear regression.
- Preparing datasets for machine learning.
- Splitting data into training and testing sets.
- Evaluating regression models using multiple metrics.
- Interpreting model coefficients.
- Understanding residual analysis.
- Identifying potential multicollinearity using VIF.
- Saving trained machine learning models and reports.

## Limitations

- Linear Regression assumes a linear relationship between predictors and the target.
- Some predictors show potential multicollinearity.
- Residuals include large errors for some observations.
- The dataset represents historical census data and has a capped target value.
- The model is an educational baseline and is not intended for real-estate valuation.

## Conclusion

This project demonstrates the complete workflow of a regression-based machine learning task, from dataset collection and exploratory analysis to model development, evaluation, and diagnostic analysis.

The comparison shows that Multiple Linear Regression performed better than Simple Linear Regression on the selected test set.

The project also highlights the importance of examining residuals and multicollinearity when evaluating regression models.