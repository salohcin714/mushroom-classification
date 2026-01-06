"""
PyTorch MLP Classifier with Optuna Hyperparameter Tuning.

This module provides a configurable MLP neural network for binary classification
with support for hyperparameter optimization using Optuna.
"""

from typing import Optional, Dict, Any, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import optuna
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split


def get_device() -> torch.device:
    """
    Detects and returns the best available device.
    Priority: CUDA -> MPS -> CPU
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MLP(nn.Module):
    """
    Configurable Multi-Layer Perceptron for binary classification.
    
    Args:
        input_dim: Number of input features
        n_layers: Number of hidden layers (1-4)
        hidden_units: Number of units per hidden layer
        dropout: Dropout rate between layers
    """
    
    def __init__(
        self,
        input_dim: int,
        n_layers: int = 2,
        hidden_units: int = 128,
        dropout: float = 0.3
    ):
        super().__init__()
        
        layers = []
        in_features = input_dim
        
        for _ in range(n_layers):
            layers.extend([
                nn.Linear(in_features, hidden_units),
                nn.BatchNorm1d(hidden_units),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_features = hidden_units
        
        layers.append(nn.Linear(in_features, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """
    Sklearn-compatible wrapper for the PyTorch MLP classifier.
    
    This wrapper allows the MLP to be used with sklearn's train_model()
    and evaluate_model() functions seamlessly.
    
    Args:
        n_layers: Number of hidden layers
        hidden_units: Number of units per hidden layer
        dropout: Dropout rate
        learning_rate: Learning rate for optimizer
        batch_size: Training batch size
        epochs: Maximum number of training epochs
        optimizer_name: Optimizer to use ('Adam', 'AdamW', 'SGD')
        early_stopping_patience: Epochs to wait before early stopping
        device: Device to train on (auto-detected if None)
        verbose: Whether to print training progress
    """
    
    def __init__(
        self,
        n_layers: int = 2,
        hidden_units: int = 128,
        dropout: float = 0.3,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        epochs: int = 50,
        optimizer_name: str = "Adam",
        early_stopping_patience: int = 5,
        device: Optional[torch.device] = None,
        verbose: bool = False
    ):
        self.n_layers = n_layers
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.optimizer_name = optimizer_name
        self.early_stopping_patience = early_stopping_patience
        self.device = device or get_device()
        self.verbose = verbose
        
        self.model_: Optional[MLP] = None
        self.classes_ = np.array([0, 1])
    
    def _get_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Returns the configured optimizer."""
        optimizers = {
            "Adam": torch.optim.Adam,
            "AdamW": torch.optim.AdamW,
            "SGD": lambda params, lr: torch.optim.SGD(params, lr, momentum=0.9)
        }
        return optimizers[self.optimizer_name](model.parameters(), lr=self.learning_rate)
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PyTorchMLPClassifier":
        """
        Trains the MLP on the provided data.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            self
        """
        # Convert to numpy if needed
        X_arr = X.values if hasattr(X, 'values') else X
        y_arr = y.values if hasattr(y, 'values') else y
        
        # Create validation split for early stopping
        X_train, X_val, y_train, y_val = train_test_split(
            X_arr, y_arr, test_size=0.1, random_state=42, stratify=y_arr
        )
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train).to(self.device)
        y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)
        X_val_t = torch.FloatTensor(X_val).to(self.device)
        y_val_t = torch.FloatTensor(y_val).unsqueeze(1).to(self.device)
        
        # Create DataLoader
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        # Initialize model
        self.model_ = MLP(
            input_dim=X_arr.shape[1],
            n_layers=self.n_layers,
            hidden_units=self.hidden_units,
            dropout=self.dropout
        ).to(self.device)
        
        optimizer = self._get_optimizer(self.model_)
        criterion = nn.BCELoss()
        
        # Training loop with early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        for epoch in range(self.epochs):
            self.model_.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model_(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            # Validation
            self.model_.eval()
            with torch.no_grad():
                val_outputs = self.model_(X_val_t)
                val_loss = criterion(val_outputs, y_val_t).item()
            
            if self.verbose:
                if epoch == 0:
                    print(f"Training on {self.device}. Epoch 1/{self.epochs} - Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {val_loss:.4f}")
                elif (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}/{self.epochs} - Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {val_loss:.4f}")
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = self.model_.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    if self.verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                        print(f"Final - Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {val_loss:.4f}")
                    break
        
        # Restore best model
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        
        return self
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Returns probability estimates for samples.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Array of shape (n_samples, 2) with probabilities for each class
        """
        if self.model_ is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        X_arr = X.values if hasattr(X, 'values') else X
        X_t = torch.FloatTensor(X_arr).to(self.device)
        
        self.model_.eval()
        with torch.no_grad():
            proba_pos = self.model_(X_t).cpu().numpy().flatten()
        
        proba_neg = 1 - proba_pos
        return np.column_stack([proba_neg, proba_pos])
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predicts class labels for samples.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Array of predicted class labels
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)


def tune_pytorch_mlp(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 50,
    timeout: Optional[int] = None,
    verbose: bool = True
) -> Tuple[Dict[str, Any], PyTorchMLPClassifier]:
    """
    Performs hyperparameter tuning using Optuna.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        n_trials: Number of Optuna trials
        timeout: Maximum time in seconds (None for no limit)
        verbose: Whether to print progress
        
    Returns:
        Tuple of (best_params dict, trained PyTorchMLPClassifier with best params)
    """
    device = get_device()
    if verbose:
        print(f"Using device: {device}")
    
    def objective(trial: optuna.Trial) -> float:
        # Architecture hyperparameters
        n_layers = trial.suggest_int("n_layers", 1, 4)
        hidden_units = trial.suggest_int("hidden_units", 32, 512, step=32)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        
        # Training hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
        optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "AdamW", "SGD"])
        
        # Create and train model
        model = PyTorchMLPClassifier(
            n_layers=n_layers,
            hidden_units=hidden_units,
            dropout=dropout,
            learning_rate=learning_rate,
            batch_size=batch_size,
            optimizer_name=optimizer_name,
            epochs=100,
            early_stopping_patience=10,
            device=device,
            verbose=False
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate on validation set
        from sklearn.metrics import f1_score
        y_pred = model.predict(X_val)
        return f1_score(y_val, y_pred)
    
    # Create and run study
    study = optuna.create_study(direction="maximize")
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=verbose
    )
    
    if verbose:
        print(f"\nBest trial F1 score: {study.best_trial.value:.4f}")
        print(f"Best parameters: {study.best_params}")
    
    # Train final model with best params
    best_model = PyTorchMLPClassifier(
        n_layers=study.best_params["n_layers"],
        hidden_units=study.best_params["hidden_units"],
        dropout=study.best_params["dropout"],
        learning_rate=study.best_params["learning_rate"],
        batch_size=study.best_params["batch_size"],
        optimizer_name=study.best_params["optimizer"],
        epochs=100,
        early_stopping_patience=10,
        device=device,
        verbose=verbose
    )
    
    # Fit on full training data
    X_full = pd.concat([X_train, X_val], ignore_index=True)
    y_full = pd.concat([y_train, y_val], ignore_index=True)
    best_model.fit(X_full, y_full)
    
    return study.best_params, best_model
