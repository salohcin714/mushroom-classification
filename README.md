# Mushroom Classification Project

## Overview

This project processes the Mushroom dataset to predict whether a mushroom is poisonous or edible. It demonstrates a refactored, modular approach to Machine Learning workflows, moving logic from a monolithic Jupyter Notebook into a structured Python package.

## Project Structure

```
mushroom-classification/
├── data/
│   └── mushroom.csv          # Raw Dataset
├── notebooks/
│   └── analysis.ipynb        # Main analysis and workflow execution
├── helpers/                  # Source code package
│   ├── __init__.py
│   ├── data.py               # Data loading logic
│   ├── features.py           # Feature engineering & preprocessing
│   ├── models.py             # Model definitions & training
│   └── visualization.py      # Plotting & EDA
└── README.md
```

## Setup & Installation

**Prerequisites**: Python 3.13+ and [uv](https://docs.astral.sh/uv/)

1. **Install Dependencies**
   This project uses `uv` for dependency management. From the project root:

   ```bash
   uv sync
   ```

   This will create a virtual environment and install all dependencies defined in `pyproject.toml`.

   To make the `helpers` package importable from any working directory (including inside `notebooks/`), install the project in editable mode:

   ```bash
   uv pip install -e .
   ```

2. **Environment**
   The project assumes you are running commands from the root. The helpers package lives at the repository root and is importable without manual `sys.path` tweaks.

## Usage

### Running the Analysis

1. Open the `notebooks/analysis.ipynb` file in Jupyter Notebook, JupyterLab, or VS Code.
2. Run the cells strictly in order.
   - **Data Loading**: Loads `mushroom.csv` from the data folder.
   - **Feature Engineering**: Applies imputation, One-Hot Encoding, and SMOTE balancing.
   - **EDA**: Generates Correlation Heatmaps, PCA, and t-SNE visualization plots.
   - **Modeling**: Trains and evaluates multiple classifiers (Logistic Regression, Random Forest, XGBoost, etc.) and outputs a performance summary table.

## Modules

### `helpers.data`

Handles ingestion of raw CSV data and initial target variable transformation (converting 'class' column to binary `is_poisonous`).

### `helpers.features`

Encapsulates all data transformation steps:

- `impute_missing_values`: Fills missing data with the most frequent value.
- `encode_features`: Applies One-Hot Encoding to categorical features.
- `apply_smote`: Handles class imbalance in the training set using SMOTE.

### `helpers.visualization`

Contains reusable plotting functions to keep the notebook clean:

- Class distribution charts.
- Dimensionality reduction plots (PCA, t-SNE).
- Model performance plots (Confusion Matrix, ROC Curve).

### `helpers.models`

Defines the machine learning pipeline:

- Returns a dictionary of configured models (SVC, KNN, Decision Tree, etc.).
- Provides standardized training and evaluation functions to consistently measure Accuracy, Precision, Recall, and F1-Score across all models.

## Results

The project compares several algorithms. Typically, tree-based models like Random Forest and XGBoost obtain near-perfect accuracy on this dataset given the distinct categorical features of the mushrooms.

## Dataset Details

**Source**: UCI - 1981  
**Author**: Jeff Schlimmer  
**Citation**: The Audubon Society Field Guide to North American Mushrooms (1981). G. H. Lincoff (Pres.), New York: Alfred A. Knopf

### Description

This dataset describes mushrooms in terms of their physical characteristics. They are classified into: poisonous or edible.

### Origin & Donor

- **Origin**: Mushroom records are drawn from The Audubon Society Field Guide to North American Mushrooms (1981). G. H. Lincoff (Pres.), New York: Alfred A. Knopf
- **Donor**: Jeff Schlimmer (Jeffrey.Schlimmer '@' a.gp.cs.cmu.edu)

### Dataset Description

This dataset includes descriptions of hypothetical samples corresponding to 23 species of gilled mushrooms in the Agaricus and Lepiota Family. Each species is identified as definitely edible, definitely poisonous, or of unknown edibility and not recommended. This latter class was combined with the poisonous one. The Guide clearly states that there is no simple rule for determining the edibility of a mushroom; no rule like ``leaflets three, let it be'' for Poisonous Oak and Ivy.

### Attributes Information

1. **cap-shape**: bell=b, conical=c, convex=x, flat=f, knobbed=k, sunken=s
2. **cap-surface**: fibrous=f, grooves=g, scaly=y, smooth=s
3. **cap-color**: brown=n, buff=b, cinnamon=c, gray=g, green=r, pink=p, purple=u, red=e, white=w, yellow=y
4. **bruises?**: bruises=t, no=f
5. **odor**: almond=a, anise=l, creosote=c, fishy=y, foul=f, musty=m, none=n, pungent=p, spicy=s
6. **gill-attachment**: attached=a, descending=d, free=f, notched=n
7. **gill-spacing**: close=c, crowded=w, distant=d
8. **gill-size**: broad=b, narrow=n
9. **gill-color**: black=k, brown=n, buff=b, chocolate=h, gray=g, green=r, orange=o, pink=p, purple=u, red=e, white=w, yellow=y
10. **stalk-shape**: enlarging=e, tapering=t
11. **stalk-root**: bulbous=b, club=c, cup=u, equal=e, rhizomorphs=z, rooted=r, missing=?
12. **stalk-surface-above-ring**: fibrous=f, scaly=y, silky=k, smooth=s
13. **stalk-surface-below-ring**: fibrous=f, scaly=y, silky=k, smooth=s
14. **stalk-color-above-ring**: brown=n, buff=b, cinnamon=c, gray=g, orange=o, pink=p, red=e, white=w, yellow=y
15. **stalk-color-below-ring**: brown=n, buff=b, cinnamon=c, gray=g, orange=o, pink=p, red=e, white=w, yellow=y
16. **veil-type**: partial=p, universal=u
17. **veil-color**: brown=n, orange=o, white=w, yellow=y
18. **ring-number**: none=n, one=o, two=t
19. **ring-type**: cobwebby=c, evanescent=e, flaring=f, large=l, none=n, pendant=p, sheathing=s, zone=z
20. **spore-print-color**: black=k, brown=n, buff=b, chocolate=h, green=r, orange=o, purple=u, white=w, yellow=y
21. **population**: abundant=a, clustered=c, numerous=n, scattered=s, several=v, solitary=y
22. **habitat**: grasses=g, leaves=l, meadows=m, paths=p, urban=u, waste=w, woods=d

### Relevant Papers

- Schlimmer,J.S. (1987). Concept Acquisition Through Representational Adjustment (Technical Report 87-19). Doctoral disseration, Department of Information and Computer Science, University of California, Irvine.
- Iba,W., Wogulis,J., & Langley,P. (1988). Trading off Simplicity and Coverage in Incremental Concept Learning. In Proceedings of the 5th International Conference on Machine Learning, 73-79. Ann Arbor, Michigan: Morgan Kaufmann.
- Duch W, Adamczak R, Grabczewski K (1996) Extraction of logical rules from training data using backpropagation networks, in: Proc. of the The 1st Online Workshop on Soft Computing, 19-30.Aug.1996, pp. 25-30, [Web Link]
- Duch W, Adamczak R, Grabczewski K, Ishikawa M, Ueda H, Extraction of crisp logical rules using constrained backpropagation networks - comparison of two new approaches, in: Proc. of the European Symposium on Artificial Neural Networks (ESANN'97), Bruge, Belgium 16-18.4.1997.
