import pandas as pd
from pathlib import Path
from typing import Union

def load_data(filepath: Union[str, Path]) -> pd.DataFrame:
    """
    Loads the mushroom dataset and performs initial preprocessing.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        pd.DataFrame: The loaded dataset with 'class' column converted to 'is_poisonous'
    """
    # Load dataset
    data = pd.read_csv(filepath)
    
    # Convert 'class' column to 'is_poisonous'
    # 'p' -> 1 (poisonous), 'e' -> 0 (edible)
    if 'class' in data.columns:
        data['is_poisonous'] = data['class'].apply(lambda x: 1 if x == 'p' else 0)
        data.drop('class', axis=1, inplace=True)
        
    return data
