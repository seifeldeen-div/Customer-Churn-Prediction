"""
utils.py  -  small helper functions used by all notebooks.
Keeping them here means the notebooks stay short and easy to read.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (make_scorer, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score,
                             average_precision_score)

RANDOM_STATE = 42                      # same seed everywhere -> same results
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


# ---------------------------------------------------------------- data ----
def load_split():
    """Load the train/test files that notebook 03 saved."""
    X_train = pd.read_csv("outputs/X_train.csv")
    X_test = pd.read_csv("outputs/X_test.csv")
    y_train = pd.read_csv("outputs/y_train.csv")["Churn"]
    y_test = pd.read_csv("outputs/y_test.csv")["Churn"]
    return X_train, X_test, y_train, y_test


# ------------------------------------------------------- preprocessing ----
def make_preprocessor(X):
    """Numbers: median fill + scale.  Text columns: most-frequent fill + one-hot."""
    categorical_cols = [c for c in X.columns if c not in NUMERIC_COLS]

    number_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    text_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", number_steps, NUMERIC_COLS),
        ("cat", text_steps, categorical_cols),
    ])


def make_pipeline(classifier, X):
    """Preprocessing + model in ONE object (so nothing leaks from the test set)."""
    return Pipeline([
        ("preprocess", make_preprocessor(X)),
        ("model", classifier),
    ])


def get_feature_names(fitted_pipeline):
    """Readable feature names after one-hot encoding."""
    names = fitted_pipeline.named_steps["preprocess"].get_feature_names_out()
    return [n.replace("num__", "").replace("cat__", "") for n in names]


# ------------------------------------------------------------- metrics ----
def get_scores(model, X):
    """Churn 'score' for every customer (probability, or SVM distance)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate(model, X, y, threshold=None):
    """Return all metrics for the positive class (Churn = 1)."""
    scores = get_scores(model, X)
    if threshold is None:
        y_pred = model.predict(X)
    else:
        y_pred = (scores >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred),
        "F1": f1_score(y, y_pred),
        "ROC-AUC": roc_auc_score(y, scores),
        "PR-AUC": average_precision_score(y, scores),
    }


# ---------------------------------------------------- cross-validation ----
def get_cv():
    """The SAME 5 folds are used for every model, so comparisons are fair."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def run_cv(models, X, y):
    """Cross-validate every model in the dict. Returns mean and std per metric."""
    rows = {}
    for name, model in models.items():
        result = cross_validate(model, X, y, cv=get_cv(), scoring=SCORING)
        row = {}
        for metric in SCORING:
            row[metric + "_mean"] = result["test_" + metric].mean()
            row[metric + "_std"] = result["test_" + metric].std()
        rows[name] = row
    return pd.DataFrame(rows).T


def format_cv(cv_table):
    """Show 'mean ± std' text, easier to read."""
    nice = pd.DataFrame(index=cv_table.index)
    for metric in SCORING:
        nice[metric] = (cv_table[metric + "_mean"].map("{:.3f}".format) + " ± "
                        + cv_table[metric + "_std"].map("{:.3f}".format))
    return nice
