"""
Hyperparameter Tuning Module with Scikit-Optimize (skopt).

Provides Bayesian Optimization for all models including sklearn classifiers, 
XGBoost, LightGBM, and PyTorch MLP.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, make_scorer
from tqdm.auto import tqdm

# Import all models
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


def get_search_spaces() -> Dict[str, Dict[str, Any]]:
    """
    Returns search spaces for all models compatible with skopt/BayesSearchCV.
    Maximally expanded for thorough hyperparameter exploration.
    """
    return {
        "Logistic Regression": {
            "C": Real(1e-8, 1e4, prior="log-uniform"),
            "solver": Categorical(
                ["lbfgs", "saga", "newton-cg", "newton-cholesky", "sag"]
            ),
            "max_iter": Integer(500, 10000),
            "tol": Real(1e-8, 1e-1, prior="log-uniform"),
            "fit_intercept": Categorical([True, False]),
            "class_weight": Categorical(["balanced", None]),
        },
        "Decision Tree": {
            "max_depth": Integer(1, 150),
            "min_samples_split": Integer(2, 200),
            "min_samples_leaf": Integer(1, 100),
            "criterion": Categorical(["gini", "entropy", "log_loss"]),
            "max_features": Categorical(["sqrt", "log2", None, 0.5, 0.7, 0.9]),
            "splitter": Categorical(["best", "random"]),
            "min_weight_fraction_leaf": Real(0.0, 0.5),
            "max_leaf_nodes": Integer(2, 2000),
            "min_impurity_decrease": Real(0.0, 1.0),
            "class_weight": Categorical(["balanced", None]),
            "ccp_alpha": Real(0.0, 0.1),
        },
        "Random Forest": {
            "n_estimators": Integer(10, 2000),
            "max_depth": Integer(1, 150),
            "min_samples_split": Integer(2, 100),
            "min_samples_leaf": Integer(1, 50),
            "max_features": Categorical(["sqrt", "log2", None, 0.3, 0.5, 0.7, 0.9]),
            "bootstrap": Categorical([True]),
            "criterion": Categorical(["gini", "entropy", "log_loss"]),
            "min_weight_fraction_leaf": Real(0.0, 0.5),
            "max_leaf_nodes": Integer(2, 1000),
            "min_impurity_decrease": Real(0.0, 0.5),
            "class_weight": Categorical(["balanced", "balanced_subsample", None]),
            "max_samples": Real(0.5, 1.0),
            "ccp_alpha": Real(0.0, 0.1),
        },
        "Gradient Boosting": {
            "n_estimators": Integer(10, 2000),
            "learning_rate": Real(1e-5, 1.0, prior="log-uniform"),
            "max_depth": Integer(1, 50),
            "subsample": Real(0.1, 1.0),
            "min_samples_split": Integer(2, 100),
            "min_samples_leaf": Integer(1, 50),
            "max_features": Categorical(["sqrt", "log2", None, 0.3, 0.5, 0.7, 0.9]),
            "min_weight_fraction_leaf": Real(0.0, 0.5),
            "max_leaf_nodes": Integer(2, 1000),
            "min_impurity_decrease": Real(0.0, 0.5),
            "validation_fraction": Real(0.05, 0.4),
            "n_iter_no_change": Integer(3, 100),
            "tol": Real(1e-8, 1e-1, prior="log-uniform"),
            "ccp_alpha": Real(0.0, 0.1),
            "warm_start": Categorical([True, False]),
        },
        "HistGradientBoosting": {
            "max_iter": Integer(10, 3000),
            "max_depth": Integer(1, 150),
            "learning_rate": Real(1e-5, 1.0, prior="log-uniform"),
            "min_samples_leaf": Integer(1, 300),
            "max_leaf_nodes": Integer(2, 1000),
            "l2_regularization": Real(1e-10, 1000.0, prior="log-uniform"),
            "max_bins": Integer(2, 255),
            "validation_fraction": Real(0.01, 0.4),
            "n_iter_no_change": Integer(1, 100),
            "tol": Real(1e-10, 1e-1, prior="log-uniform"),
            "class_weight": Categorical(["balanced", None]),
            "warm_start": Categorical([True, False]),
            "scoring": Categorical(["loss", "f1"]),
            "interaction_cst": Categorical(["pairwise", "no_interactions", None]),
        },
        "KNN": {
            "n_neighbors": Integer(1, 200),
            "weights": Categorical(["uniform", "distance"]),
            "metric": Categorical(["euclidean", "manhattan", "chebyshev", "minkowski"]),
            "p": Integer(1, 20),
            "leaf_size": Integer(1, 500),
            "algorithm": Categorical(["auto", "ball_tree", "kd_tree", "brute"]),
        },
        "XGBoost": {
            "n_estimators": Integer(10, 3000),
            "max_depth": Integer(1, 50),
            "learning_rate": Real(1e-5, 1.0, prior="log-uniform"),
            "subsample": Real(0.1, 1.0),
            "colsample_bytree": Real(0.1, 1.0),
            "colsample_bylevel": Real(0.1, 1.0),
            "colsample_bynode": Real(0.1, 1.0),
            "min_child_weight": Integer(1, 200),
            "gamma": Real(0, 100),
            "reg_alpha": Real(1e-10, 1000.0, prior="log-uniform"),
            "reg_lambda": Real(1e-10, 1000.0, prior="log-uniform"),
            "scale_pos_weight": Real(0.01, 100.0, prior="log-uniform"),
            "max_delta_step": Integer(0, 20),
            "grow_policy": Categorical(["depthwise", "lossguide"]),
            "booster": Categorical(["gbtree", "dart"]),
            "tree_method": Categorical(["auto", "approx", "hist"]),
        },
        "LightGBM": {
            "n_estimators": Integer(10, 3000),
            "num_leaves": Integer(2, 1000),
            "learning_rate": Real(1e-5, 1.0, prior="log-uniform"),
            "colsample_bytree": Real(0.1, 1.0),
            "subsample": Real(0.5, 1.0),
            "subsample_freq": Integer(1, 50),
            "min_child_samples": Integer(1, 500),
            "reg_alpha": Real(1e-10, 1000.0, prior="log-uniform"),
            "reg_lambda": Real(1e-10, 1000.0, prior="log-uniform"),
            "max_depth": Integer(-1, 150),
            "min_split_gain": Real(0.0, 50.0),
            "min_child_weight": Real(1e-8, 1000.0, prior="log-uniform"),
            "path_smooth": Real(0.0, 100.0),
            "class_weight": Categorical(["balanced", None]),
            "boosting_type": Categorical(["gbdt", "dart"]),
            "extra_trees": Categorical([True, False]),
            "max_bin": Integer(10, 512),
            "feature_fraction_bynode": Real(0.1, 1.0),
        },
        "MLP": {
            "activation": Categorical(["relu", "tanh", "logistic"]),
            "alpha": Real(1e-6, 1.0, prior="log-uniform"),
            "learning_rate_init": Real(1e-5, 0.1, prior="log-uniform"),
            "learning_rate": Categorical(["constant", "invscaling", "adaptive"]),
            "batch_size": Integer(16, 512),
            "beta_1": Real(0.8, 0.999),
            "beta_2": Real(0.9, 0.9999),
            "epsilon": Real(1e-9, 1e-6, prior="log-uniform"),
            "max_iter": Integer(200, 3000),
            "tol": Real(1e-6, 1e-2, prior="log-uniform"),
            "momentum": Real(0.5, 0.99),
            "power_t": Real(0.1, 0.9),
            "validation_fraction": Real(0.05, 0.3),
            "n_iter_no_change": Integer(5, 50),
            "shuffle": Categorical([True, False]),
            "solver": Categorical(["adam", "sgd"]),
            "nesterovs_momentum": Categorical([True, False]),
        },
        "ExtraTrees": {
            "n_estimators": Integer(10, 2000),
            "max_depth": Integer(1, 150),
            "min_samples_split": Integer(2, 100),
            "min_samples_leaf": Integer(1, 50),
            "max_features": Categorical(["sqrt", "log2", None, 0.3, 0.5, 0.7, 0.9]),
            "bootstrap": Categorical([True]),
            "criterion": Categorical(["gini", "entropy", "log_loss"]),
            "min_weight_fraction_leaf": Real(0.0, 0.5),
            "max_leaf_nodes": Integer(2, 1000),
            "min_impurity_decrease": Real(0.0, 0.5),
            "class_weight": Categorical(["balanced", "balanced_subsample", None]),
            "max_samples": Real(0.5, 1.0),
            "ccp_alpha": Real(0.0, 0.1),
        },
        "AdaBoost": {
            "n_estimators": Integer(10, 2000),
            "learning_rate": Real(1e-5, 10.0, prior="log-uniform"),
        },
    }


def get_base_models() -> Dict[str, BaseEstimator]:
    """Returns base model instances for tuning."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=42, early_stopping=True
        ),
        "KNN": KNeighborsClassifier(n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=42, n_jobs=-1),
        "LightGBM": LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(random_state=42, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=500,
            random_state=42,
            early_stopping=True,
        ),
    }


def tune_model_skopt(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 20,
    cv_folds: int = 3,
    n_jobs: int = -1,
    verbose: int = 1,
) -> Tuple[Dict[str, Any], Any]:
    """
    Tune a single model using skopt.BayesSearchCV.

    Args:
        model_name: Name of the model
        X_train: Training features
        y_train: Training labels
        n_iter: Number of optimization iterations
        cv_folds: Number of CV folds
        n_jobs: Number of parallel jobs (-1 for all cores)
        verbose: Verbosity level

    Returns:
        Tuple of (best_params dict, trained model with best params)
    """
    base_models = get_base_models()
    search_spaces = get_search_spaces()

    if model_name not in base_models:
        raise ValueError(f"Unknown model: {model_name}")

    estimator = base_models[model_name]
    search_space = search_spaces[model_name]

    # Use F1-score as optimization metric
    scorer = make_scorer(f1_score)

    # Configure BayesSearchCV
    opt = BayesSearchCV(
        estimator=estimator,
        search_spaces=search_space,
        n_iter=n_iter,
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
        scoring=scorer,
        n_jobs=n_jobs,
        verbose=verbose,
        random_state=42,
    )

    # Fit optimization
    if verbose > 0:
        print(f"Tuning {model_name} with {n_iter} iterations...")

    # Handle PyTorch special case for input dimension if needed,
    # but the fit method handles numpy conversion automatically.
    opt.fit(X_train, y_train)

    if verbose > 0:
        print(f"  Best F1: {opt.best_score_:.4f}")
        print(f"  Best params: {opt.best_params_}")

    return dict(opt.best_params_), opt.best_estimator_, opt.best_score_


def tune_all_models_skopt(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 15,
    cv_folds: int = 3,
    n_jobs: int = -1,
    models_to_tune: Optional[List[str]] = None,
    verbose: int = 1,
) -> Dict[str, Tuple[Dict[str, Any], Any]]:
    """
    Tune all specified models using skopt.

    Args:
        X_train: Training features
        y_train: Training labels
        n_iter: Number of optimization iterations per model
        cv_folds: Number of CV folds
        n_jobs: Number of parallel jobs (-1 for all cores)
        models_to_tune: List of model names to tune (None for all)
        verbose: Verbosity level (0=progress bar only, 1=details, 2=full)
    """
    if models_to_tune is None:
        models_to_tune = list(get_base_models().keys())

    results = {}
    model_times = {}
    total_start = time.time()

    # Always show progress bar
    pbar = tqdm(models_to_tune, desc="Tuning models", unit="model")

    for model_name in pbar:
        pbar.set_postfix_str(f"{model_name}")
        model_start = time.time()

        try:
            # Use verbose=0 for BayesSearchCV to reduce noise, show our own progress
            best_params, best_model, best_score = tune_model_skopt(
                model_name,
                X_train,
                y_train,
                n_iter=n_iter,
                cv_folds=cv_folds,
                n_jobs=n_jobs,
                verbose=max(0, verbose - 1),
            )
            results[model_name] = (best_params, best_model)

            elapsed = time.time() - model_start
            model_times[model_name] = elapsed

            if verbose >= 1:
                tqdm.write(f"  ✓ {model_name}: F1={best_score:.4f} ({elapsed:.1f}s)")

        except Exception as e:
            elapsed = time.time() - model_start
            tqdm.write(f"  ✗ {model_name} failed: {e}")
            # Fallback to base model training if tuning fails
            try:
                model = get_base_models()[model_name]
                model.fit(X_train, y_train)
                results[model_name] = ({}, model)
                tqdm.write(f"    → Fallback: trained with defaults ({elapsed:.1f}s)")
            except Exception:
                tqdm.write("    → Fallback also failed")

    total_elapsed = time.time() - total_start
    print(
        f"\nTuning complete: {len(results)}/{len(models_to_tune)} models in {total_elapsed:.1f}s"
    )

    if model_times:
        avg_time = sum(model_times.values()) / len(model_times)
        slowest = max(model_times, key=model_times.get)
        print(
            f"  Avg time/model: {avg_time:.1f}s | Slowest: {slowest} ({model_times[slowest]:.1f}s)"
        )

    return results
