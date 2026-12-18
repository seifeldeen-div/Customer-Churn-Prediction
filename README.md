# Customer Churn Prediction (Telco) - Machine Learning Assignment

Models: Logistic Regression, SVM, Decision Tree  |  Dataset: Telco Customer Churn (`data/Telco-Customer-Churn.csv`)

## How to run
```
pip install -r requirements.txt
jupyter notebook
```
Open the notebooks **in order (01 -> 08)**. Each notebook saves files in `outputs/` that the next one reads.
(Notebook 07 takes about 2 minutes because of the SVM grid search.)

## Notebooks
| # | Notebook | Task | What it does |
|---|---|---|---|
| 01 | `01_data_inspection.ipynb` | Task 1 | Load data, fix TotalCharges, missing values, duplicates, Churn distribution |
| 02 | `02_eda_visualization.ipynb` | Task 1 | Charts, correlation heatmap, "No internet/phone service" check |
| 03 | `03_split_and_outliers.ipynb` | Task 2 | Remove customerID, encode Churn, 80/20 split, outliers (train only) |
| 04 | `04_preprocessing_pipeline.ipynb` | Task 3 | ColumnTransformer + Pipeline, no data leakage |
| 05 | `05_baseline_and_logistic_regression.ipynb` | Task 4 | Dummy baseline, Logistic Regression default vs balanced |
| 06 | `06_cross_validation_and_lr_tuning.ipynb` | Task 5 | 5-fold CV, GridSearchCV for Logistic Regression, threshold tuning |
| 07 | `07_svm_and_decision_tree.ipynb` | Task 6 | SVM and Decision Tree: CV, tuning, tree plot, top-10 features |
| 08 | `08_final_evaluation.ipynb` | Task 7 | One-time test evaluation, curves, comparison table, recommendation |

`utils.py` holds a few small helper functions (pipeline builder, metrics, CV folds) shared by all notebooks.

## Rule followed
The test set is used **only** in notebook 08. Preprocessing, tuning, model selection and threshold choice use training data only.
