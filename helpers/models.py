from typing import Dict, Any, Tuple
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def get_models() -> Dict[str, Any]:
    """
    Returns a dictionary of initialized sklearn-compatible ML models.
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=42, early_stopping=True
        ),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(random_state=42),
        "LightGBM": LGBMClassifier(random_state=42, verbose=-1),
        "CatBoost": CatBoostClassifier(random_state=42, verbose=0),
        "ExtraTrees": ExtraTreesClassifier(random_state=42, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=500,
            random_state=42,
            early_stopping=True,
        ),
    }


def train_model(model: Any, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
    """
    Trains the given model on the training data.
    """
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series
) -> Tuple[Dict[str, float], Any, Any]:
    """
    Evaluates the model and returns metrics, predictions, and probabilities.

    Returns:
        metrics (dict): Dictionary of evaluation metrics
        y_pred (array): Predicted labels
        y_proba (array): Predicted probabilities (for positive class)
    """
    y_pred = model.predict(X_test)

    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba) if y_proba is not None else None,
    }

    return metrics, y_pred, y_proba


def optimize_threshold(model: Any, X_val: pd.DataFrame, y_val: pd.Series) -> float:
    """
    Finds the optimal decision threshold that maximizes the F1-score.

    Args:
        model: Trained model
        X_val: Validation features
        y_val: Validation labels

    Returns:
        float: Optimal threshold
    """
    if not hasattr(model, "predict_proba"):
        return 0.5

    y_proba = model.predict_proba(X_val)[:, 1]
    thresholds = [i / 100 for i in range(10, 91)]  # 0.1 to 0.9
    best_threshold = 0.5
    best_f1 = 0.0

    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        score = f1_score(y_val, y_pred)
        if score > best_f1:
            best_f1 = score
            best_threshold = thresh

    return best_threshold
