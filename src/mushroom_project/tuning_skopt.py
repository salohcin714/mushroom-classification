
"""
Hyperparameter Tuning Module with Scikit-Optimize (skopt).

Provides Bayesian Optimization for all models including sklearn classifiers, 
XGBoost, LightGBM, and PyTorch MLP.
"""

from typing import Dict, Any, Tuple, Optional, Callable, List
import pandas as pd
import numpy as np
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, make_scorer

# Import all models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from mushroom_project.pytorch_model import PyTorchMLPClassifier, get_device


def get_search_spaces() -> Dict[str, Dict[str, Any]]:
    """
    Returns search spaces for all models compatible with skopt/BayesSearchCV.
    """
    return {
        "Logistic Regression": {
            "C": Real(1e-4, 10.0, prior="log-uniform"),
            "l1_ratio": Categorical([0.0]), # lbfgs supports l2 (l1_ratio=0)
            "solver": Categorical(["lbfgs", "liblinear"])
        },
        "Decision Tree": {
            "max_depth": Integer(2, 32),
            "min_samples_split": Integer(2, 20),
            "min_samples_leaf": Integer(1, 10),
            "criterion": Categorical(["gini", "entropy"])
        },
        "Random Forest": {
            "n_estimators": Integer(50, 200),
            "max_depth": Integer(5, 20),
            "min_samples_split": Integer(2, 10),
            "min_samples_leaf": Integer(1, 5)
        },
        "Gradient Boosting": {
            "n_estimators": Integer(50, 200),
            "learning_rate": Real(0.01, 0.2, prior="log-uniform"),
            "max_depth": Integer(3, 8),
            "subsample": Real(0.6, 1.0)
        },
        "SVC": {
            "C": Real(1e-2, 100.0, prior="log-uniform"),
            "gamma": Categorical(["scale", "auto"]),
            "kernel": Categorical(["rbf", "poly", "sigmoid"])
        },
        "KNN": {
            "n_neighbors": Integer(3, 20),
            "weights": Categorical(["uniform", "distance"]),
            "metric": Categorical(["euclidean", "manhattan"])
        },
        "XGBoost": {
            "n_estimators": Integer(50, 200),
            "max_depth": Integer(3, 10),
            "learning_rate": Real(0.01, 0.2, prior="log-uniform"),
            "subsample": Real(0.6, 1.0),
            "colsample_bytree": Real(0.6, 1.0)
        },
        "LightGBM": {
            "n_estimators": Integer(50, 200),
            "num_leaves": Integer(20, 100),
            "learning_rate": Real(0.01, 0.2, prior="log-uniform"),
            "colsample_bytree": Real(0.6, 1.0),
            "subsample": Real(0.6, 1.0),
            "subsample_freq": Integer(1, 7)
        },
        "PyTorch MLP": {
            "n_layers": Integer(1, 2), # Constrained for speed
            "hidden_units": Integer(32, 128), # Constrained for speed
            "dropout": Real(0.1, 0.5),
            "learning_rate": Real(1e-4, 1e-2, prior="log-uniform"),
            "batch_size": Categorical([64, 128, 256]) # Larger batches for speed
        }
    }


def get_base_models() -> Dict[str, BaseEstimator]:
    """Returns base model instances for tuning."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "SVC": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=42, n_jobs=-1),
        "LightGBM": LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1),
        "PyTorch MLP": PyTorchMLPClassifier(
            verbose=False, 
            epochs=50, # Reduced epochs
            early_stopping_patience=5 # Stricter patience
        )
    }


def tune_model_skopt(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 20,
    cv_folds: int = 3,
    verbose: int = 1
) -> Tuple[Dict[str, Any], Any]:
    """
    Tune a single model using skopt.BayesSearchCV.
    
    Args:
        model_name: Name of the model
        X_train: Training features
        y_train: Training labels
        n_iter: Number of optimization iterations
        cv_folds: Number of CV folds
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
        n_jobs=1, # Sequential to avoid conflicts with model-internal parallelism
        verbose=verbose,
        random_state=42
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
        
    return dict(opt.best_params_), opt.best_estimator_


def tune_all_models_skopt(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 15,
    cv_folds: int = 3,
    models_to_tune: Optional[List[str]] = None,
    verbose: int = 1
) -> Dict[str, Tuple[Dict[str, Any], Any]]:
    """
    Tune all specified models using skopt.
    """
    if models_to_tune is None:
        models_to_tune = list(get_base_models().keys())
        
    results = {}
    
    for i, model_name in enumerate(models_to_tune):
        if verbose > 0:
            print(f"\n[{i+1}/{len(models_to_tune)}] Starting {model_name}...")
            
        try:
            best_params, best_model = tune_model_skopt(
                model_name, X_train, y_train, 
                n_iter=n_iter, cv_folds=cv_folds, verbose=verbose
            )
            results[model_name] = (best_params, best_model)
        except Exception as e:
            print(f"Failed to tune {model_name}: {e}")
            # Fallback to base model training if tuning fails
            try:
                model = get_base_models()[model_name]
                model.fit(X_train, y_train)
                results[model_name] = ({}, model)
                print(f"  Fallback: Trained usage base parameters.")
            except:
                print(f"  Fallback failed.")
    
    return results
