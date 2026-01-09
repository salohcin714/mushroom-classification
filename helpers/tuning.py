"""
Hyperparameter Tuning Module with Optuna.

Provides unified Optuna-based hyperparameter tuning for all models including
sklearn classifiers, XGBoost, LightGBM, and PyTorch MLP.
"""

from typing import Dict, Any, Tuple, Optional, Callable
import pandas as pd
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# Suppress Optuna logging for cleaner output
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest_logistic_regression(trial: optuna.Trial) -> LogisticRegression:
    """Suggest hyperparameters for Logistic Regression."""
    solver = trial.suggest_categorical("solver", ["lbfgs", "liblinear", "saga"])

    l1_ratio = 0.0
    if solver == "liblinear":
        if trial.suggest_categorical("use_l1", [True, False]):
            l1_ratio = 1.0

    C = trial.suggest_float("C", 1e-4, 10.0, log=True)

    return LogisticRegression(
        C=C, l1_ratio=l1_ratio, solver=solver, max_iter=1000, random_state=42
    )


def _suggest_decision_tree(trial: optuna.Trial) -> DecisionTreeClassifier:
    """Suggest hyperparameters for Decision Tree."""
    return DecisionTreeClassifier(
        max_depth=trial.suggest_int("max_depth", 2, 32),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
        random_state=42,
    )


def _suggest_random_forest(trial: optuna.Trial) -> RandomForestClassifier:
    """Suggest hyperparameters for Random Forest."""
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
        max_depth=trial.suggest_int("max_depth", 5, 30),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        random_state=42,
        n_jobs=-1,
    )


def _suggest_gradient_boosting(trial: optuna.Trial) -> GradientBoostingClassifier:
    """Suggest hyperparameters for Gradient Boosting."""
    return GradientBoostingClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 10),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        random_state=42,
    )


def _suggest_knn(trial: optuna.Trial) -> KNeighborsClassifier:
    """Suggest hyperparameters for KNN."""
    return KNeighborsClassifier(
        n_neighbors=trial.suggest_int("n_neighbors", 3, 25, step=2),
        weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
        metric=trial.suggest_categorical(
            "metric", ["euclidean", "manhattan", "minkowski"]
        ),
        n_jobs=-1,
    )


def _suggest_xgboost(trial: optuna.Trial) -> XGBClassifier:
    """Suggest hyperparameters for XGBoost."""
    return XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
        max_depth=trial.suggest_int("max_depth", 3, 12),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        random_state=42,
        n_jobs=-1,
    )


def _suggest_lightgbm(trial: optuna.Trial) -> LGBMClassifier:
    """Suggest hyperparameters for LightGBM."""
    return LGBMClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
        num_leaves=trial.suggest_int("num_leaves", 20, 150),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        subsample_freq=trial.suggest_int("subsample_freq", 1, 7),
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )


def _suggest_hist_gradient_boosting(
    trial: optuna.Trial,
) -> HistGradientBoostingClassifier:
    """Suggest hyperparameters for HistGradientBoosting."""
    return HistGradientBoostingClassifier(
        max_iter=trial.suggest_int("max_iter", 50, 500),
        max_depth=trial.suggest_int("max_depth", 3, 30),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 50),
        max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 10, 200),
        l2_regularization=trial.suggest_float(
            "l2_regularization", 1e-6, 10.0, log=True
        ),
        random_state=42,
        early_stopping=True,
    )


def _suggest_extra_trees(trial: optuna.Trial) -> ExtraTreesClassifier:
    """Suggest hyperparameters for ExtraTrees."""
    return ExtraTreesClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
        max_depth=trial.suggest_int("max_depth", 5, 30),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
        random_state=42,
        n_jobs=-1,
    )


def _suggest_adaboost(trial: optuna.Trial) -> AdaBoostClassifier:
    """Suggest hyperparameters for AdaBoost."""
    return AdaBoostClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 500, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 2.0, log=True),
        random_state=42,
    )


def _suggest_mlp(trial: optuna.Trial) -> MLPClassifier:
    """Suggest hyperparameters for sklearn MLP."""
    return MLPClassifier(
        hidden_layer_sizes=(
            trial.suggest_int("layer1_units", 32, 256, step=32),
            trial.suggest_int("layer2_units", 16, 128, step=16),
        ),
        activation=trial.suggest_categorical("activation", ["relu", "tanh"]),
        alpha=trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
        learning_rate_init=trial.suggest_float(
            "learning_rate_init", 1e-4, 1e-2, log=True
        ),
        batch_size=trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        max_iter=500,
        early_stopping=True,
        random_state=42,
    )


# Model name to suggestion function mapping
MODEL_SUGGESTORS: Dict[str, Callable[[optuna.Trial], Any]] = {
    "Logistic Regression": _suggest_logistic_regression,
    "Decision Tree": _suggest_decision_tree,
    "Random Forest": _suggest_random_forest,
    "Gradient Boosting": _suggest_gradient_boosting,
    "HistGradientBoosting": _suggest_hist_gradient_boosting,
    "KNN": _suggest_knn,
    "XGBoost": _suggest_xgboost,
    "LightGBM": _suggest_lightgbm,
    "ExtraTrees": _suggest_extra_trees,
    "AdaBoost": _suggest_adaboost,
    "MLP": _suggest_mlp,
}


def tune_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    n_trials: int = 20,
    timeout: Optional[int] = None,
    cv_folds: int = 3,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], Any]:
    """
    Tune a single model using Optuna.

    Args:
        model_name: Name of the model (must be in MODEL_SUGGESTORS)
        X_train: Training features
        y_train: Training labels
        X_val: Validation features (optional, uses CV if not provided)
        y_val: Validation labels (optional)
        n_trials: Number of Optuna trials
        timeout: Maximum time in seconds (None for no limit)
        cv_folds: Number of CV folds if validation set not provided
        verbose: Whether to print progress

    Returns:
        Tuple of (best_params dict, trained model with best params)
    """
    if model_name not in MODEL_SUGGESTORS:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {list(MODEL_SUGGESTORS.keys())}"
        )

    suggestor = MODEL_SUGGESTORS[model_name]
    use_cv = X_val is None or y_val is None

    def objective(trial: optuna.Trial) -> float:
        model = suggestor(trial)

        if use_cv:
            # Use cross-validation
            scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring="f1")
            return scores.mean()
        else:
            # Use validation set
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            return f1_score(y_val, y_pred)

    # Create and run study
    study = optuna.create_study(direction="maximize")
    study.optimize(
        objective, n_trials=n_trials, timeout=timeout, show_progress_bar=verbose
    )

    if verbose:
        print(f"\n{model_name} - Best F1: {study.best_trial.value:.4f}")
        print(f"Best params: {study.best_params}")

    # Train final model with best params
    best_model = suggestor(study.best_trial)

    # Fit on full training data (including validation if provided)
    if X_val is not None and y_val is not None:
        X_full = pd.concat([X_train, X_val], ignore_index=True)
        y_full = pd.concat([y_train, y_val], ignore_index=True)
        best_model.fit(X_full, y_full)
    else:
        best_model.fit(X_train, y_train)

    return study.best_params, best_model


def tune_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    n_trials: int = 20,
    timeout_per_model: Optional[int] = None,
    cv_folds: int = 3,
    models_to_tune: Optional[list] = None,
    verbose: bool = True,
) -> Dict[str, Tuple[Dict[str, Any], Any]]:
    """
    Tune all models using Optuna.

    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features (optional)
        y_val: Validation labels (optional)
        n_trials: Number of Optuna trials per model
        timeout_per_model: Max time per model in seconds
        cv_folds: Number of CV folds if validation set not provided
        models_to_tune: List of model names to tune (None = all)
        verbose: Whether to print progress

    Returns:
        Dict mapping model name to (best_params, trained_model)
    """
    models = models_to_tune or list(MODEL_SUGGESTORS.keys())
    results = {}

    for i, model_name in enumerate(models):
        if verbose:
            print(f"\n[{i+1}/{len(models)}] Tuning {model_name}...")

        try:
            best_params, best_model = tune_model(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                n_trials=n_trials,
                timeout=timeout_per_model,
                cv_folds=cv_folds,
                verbose=verbose,
            )
            results[model_name] = (best_params, best_model)
        except Exception as e:
            if verbose:
                print(f"  Error tuning {model_name}: {e}")
            continue

    return results
