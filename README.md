# California Housing Price Classification — Decision Tree (Gini vs Entropy)

A machine learning project that classifies California housing districts into **Low**, **Medium**, and **High** price categories using a Decision Tree Classifier, and compares the `gini` and `entropy` split criteria across multiple K-Fold cross-validation setups.

## Overview

This project uses the built-in **California Housing dataset** (from `sklearn.datasets`) to explore how well a Decision Tree can classify median house values once they're binned into three price classes. It systematically evaluates model performance using K-Fold cross-validation at `k = 3, 5, 8`, comparing the `gini` and `entropy` splitting criteria at each fold count.

## Dataset

- **Source:** `sklearn.datasets.fetch_california_housing`
- **Shape:** 20,640 rows × 9 columns
- **Features:** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
- **Target:** `MedHouseVal` (median house value), binned into three quantile-based classes: `Low`, `Medium`, `High`

## Methodology

1. **Load** the California Housing dataset into a pandas DataFrame.
2. **Bin** the continuous target `MedHouseVal` into three classes (`Low`, `Medium`, `High`) using `pd.qcut`, since a classifier requires categorical labels.
3. **Scale** features using `StandardScaler`.
4. **Cross-validate** with `KFold` (shuffled, `random_state=42`) for `k = 3, 5, 8`.
5. **Train & compare** a `DecisionTreeClassifier` with both `gini` and `entropy` criteria at each `k`.
6. **Report** fold-wise accuracy, mean accuracy, and standard deviation for each criterion.
7. **Visualize** results with line plots (accuracy per fold) and bar charts (mean accuracy comparison).

## Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
```

Install with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Usage

Open and run the notebook:

```bash
jupyter notebook pixel_project.ipynb
```

Or run it directly in [Google Colab]/https://colab.research.google.com/github/rishabhbe25al101-ui/rishabhsinghportfolio1/blob/main/Untitled12.ipynb

The notebook will:
- Print the dataset shape and a preview of the data
- Print class distribution for the binned price categories
- Run cross-validation for each value of `k`
- Display fold-wise and summary accuracy tables
- Plot accuracy comparisons between `gini` and `entropy`

## Results

For each `k` value (3, 5, 8), the notebook outputs:
- A fold-wise accuracy comparison table (Gini vs Entropy)
- A summary table with mean accuracy and standard deviation per criterion
- A line chart showing accuracy across folds
- A bar chart comparing mean accuracy between criteria

## Project Structure

```
.
├── pixel_project.ipynb   # Main analysis notebook
└── README.md             # Project documentation

```
##Team Member

1.Rishabh Singh (Team leader)
2.Rishabh Srivastava
3.Ritesh Yadav
4.Ojas Tiwari
5.Priyanshu Singh

## License

This project is open source and available under the [MIT License](LICENSE).
