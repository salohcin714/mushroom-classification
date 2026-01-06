import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from imblearn.over_sampling import SMOTE
from typing import Tuple

def impute_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """
    Imputes missing values in the dataset using the most frequent value.
    
    Args:
        data: Input DataFrame
        
    Returns:
        pd.DataFrame: DataFrame with missing values imputed
    """
    imputer = SimpleImputer(strategy='most_frequent')
    data_imputed = pd.DataFrame(imputer.fit_transform(data), columns=data.columns)
    return data_imputed

def split_features_target(data: pd.DataFrame, target_col: str = 'is_poisonous') -> Tuple[pd.DataFrame, pd.Series]:
    """
    Splits the dataframe into features (X) and target (y).
    
    Args:
        data: Input DataFrame containing features and target
        target_col: Name of the target column
        
    Returns:
        Tuple[pd.DataFrame, pd.Series]: Features (X) and Target (y)
    """
    X = data.drop(target_col, axis=1)
    y = data[target_col].astype(int)
    return X, y

def encode_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Performs One-Hot Encoding on categorical features.
    
    Args:
        X: Feature DataFrame
        
    Returns:
        pd.DataFrame: Encoded Feature DataFrame
    """
    one_hot_encoder = OneHotEncoder(sparse_output=False, drop='first')
    X_encoded = pd.DataFrame(one_hot_encoder.fit_transform(X), 
                             columns=one_hot_encoder.get_feature_names_out(X.columns))
    return X_encoded

def apply_smote(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Applies SMOTE (Synthetic Minority Over-sampling Technique) to handle class imbalance.
    
    Args:
        X: Features
        y: Target
        random_state: Random state for reproducibility
        
    Returns:
        Tuple[pd.DataFrame, pd.Series]: Resampled X and y
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    return X_resampled, y_resampled
