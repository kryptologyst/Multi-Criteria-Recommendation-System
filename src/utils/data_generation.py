"""Utility functions for multi-criteria recommendation system."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import random
from datetime import datetime, timedelta

from src.data import MultiCriteriaDataset


def set_random_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def generate_synthetic_data(
    n_users: int = 1000,
    n_items: int = 500,
    n_interactions: int = 10000,
    criteria: List[str] = None,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic multi-criteria recommendation data.
    
    Args:
        n_users: Number of users to generate
        n_items: Number of items to generate
        n_interactions: Number of user-item interactions
        criteria: List of criteria names
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (items_df, interactions_df, users_df)
    """
    set_random_seeds(seed)
    
    if criteria is None:
        criteria = ['price', 'quality', 'brand', 'convenience']
    
    # Generate items with multi-criteria features
    items_data = []
    for i in range(n_items):
        item_id = f"item_{i:04d}"
        item_features = {'item_id': item_id}
        
        # Generate realistic feature values
        for criterion in criteria:
            if criterion == 'price':
                # Price: log-normal distribution (cheaper items more common)
                value = np.random.lognormal(mean=3, sigma=1)
            elif criterion == 'quality':
                # Quality: normal distribution centered at 3.5
                value = max(1, min(5, np.random.normal(3.5, 1)))
            elif criterion == 'brand':
                # Brand: discrete values 1-5
                value = np.random.randint(1, 6)
            elif criterion == 'convenience':
                # Convenience: uniform distribution
                value = np.random.uniform(1, 5)
            else:
                # Default: uniform distribution
                value = np.random.uniform(1, 5)
            
            item_features[criterion] = round(value, 2)
        
        items_data.append(item_features)
    
    items_df = pd.DataFrame(items_data)
    
    # Generate user interactions
    interactions_data = []
    user_ids = [f"user_{i:04d}" for i in range(n_users)]
    item_ids = items_df['item_id'].tolist()
    
    for _ in range(n_interactions):
        user_id = np.random.choice(user_ids)
        item_id = np.random.choice(item_ids)
        
        # Generate rating based on item features and user preferences
        item_features = items_df[items_df['item_id'] == item_id].iloc[0]
        
        # Simulate user preference (some users prefer different criteria)
        user_preference = np.random.choice(criteria)
        base_rating = item_features[user_preference]
        
        # Add some noise
        rating = max(1, min(5, base_rating + np.random.normal(0, 0.5)))
        
        # Generate timestamp (last 6 months)
        start_date = datetime.now() - timedelta(days=180)
        random_days = np.random.randint(0, 180)
        timestamp = start_date + timedelta(days=random_days)
        
        interactions_data.append({
            'user_id': user_id,
            'item_id': item_id,
            'rating': round(rating, 2),
            'timestamp': timestamp
        })
    
    interactions_df = pd.DataFrame(interactions_data)
    
    # Generate user preference weights
    users_data = []
    for i in range(n_users):
        user_id = f"user_{i:04d}"
        user_weights = {}
        
        # Generate random weights for each criterion
        weights = np.random.dirichlet(np.ones(len(criteria)))
        for j, criterion in enumerate(criteria):
            user_weights[criterion] = round(weights[j], 3)
        
        user_data = {'user_id': user_id, **user_weights}
        users_data.append(user_data)
    
    users_df = pd.DataFrame(users_data)
    
    return items_df, interactions_df, users_df


def load_dataset_from_csv(
    items_path: str,
    interactions_path: str,
    users_path: Optional[str] = None
) -> MultiCriteriaDataset:
    """
    Load dataset from CSV files.
    
    Args:
        items_path: Path to items CSV file
        interactions_path: Path to interactions CSV file
        users_path: Optional path to users CSV file
        
    Returns:
        MultiCriteriaDataset object
    """
    items_df = pd.read_csv(items_path)
    interactions_df = pd.read_csv(interactions_path)
    users_df = pd.read_csv(users_path) if users_path else None
    
    return MultiCriteriaDataset(items_df, interactions_df, users_df)


def save_dataset_to_csv(
    dataset: MultiCriteriaDataset,
    items_path: str,
    interactions_path: str,
    users_path: Optional[str] = None
) -> None:
    """
    Save dataset to CSV files.
    
    Args:
        dataset: MultiCriteriaDataset to save
        items_path: Path to save items CSV
        interactions_path: Path to save interactions CSV
        users_path: Optional path to save users CSV
    """
    dataset.items_df.to_csv(items_path, index=False)
    dataset.interactions_df.to_csv(interactions_path, index=False)
    if users_path and dataset.users_df is not None:
        dataset.users_df.to_csv(users_path, index=False)


def normalize_criteria_values(
    dataset: MultiCriteriaDataset,
    method: str = 'minmax'
) -> MultiCriteriaDataset:
    """
    Normalize criteria values in the dataset.
    
    Args:
        dataset: Dataset to normalize
        method: Normalization method ('minmax', 'zscore', 'robust')
        
    Returns:
        New dataset with normalized values
    """
    items_df = dataset.items_df.copy()
    criteria_names = dataset.get_criteria_names()
    
    for criterion in criteria_names:
        values = items_df[criterion].values
        
        if method == 'minmax':
            min_val, max_val = values.min(), values.max()
            if max_val != min_val:
                items_df[criterion] = (values - min_val) / (max_val - min_val)
        elif method == 'zscore':
            mean_val, std_val = values.mean(), values.std()
            if std_val > 0:
                items_df[criterion] = (values - mean_val) / std_val
        elif method == 'robust':
            median_val = np.median(values)
            mad = np.median(np.abs(values - median_val))
            if mad > 0:
                items_df[criterion] = (values - median_val) / mad
    
    return MultiCriteriaDataset(items_df, dataset.interactions_df, dataset.users_df)


def create_user_profile(
    user_id: str,
    interactions: pd.DataFrame,
    items_df: pd.DataFrame,
    criteria_names: List[str]
) -> Dict[str, float]:
    """
    Create user profile based on interaction history.
    
    Args:
        user_id: User ID
        interactions: User's interaction history
        items_df: Items dataframe
        criteria_names: List of criteria names
        
    Returns:
        Dictionary with user's average preference for each criterion
    """
    user_interactions = interactions[interactions['user_id'] == user_id]
    
    if user_interactions.empty:
        return {criterion: 0.0 for criterion in criteria_names}
    
    # Get items interacted by user
    user_items = user_interactions['item_id'].tolist()
    user_ratings = user_interactions['rating'].tolist()
    
    # Calculate weighted average for each criterion
    user_profile = {}
    for criterion in criteria_names:
        weighted_sum = 0.0
        total_weight = 0.0
        
        for item_id, rating in zip(user_items, user_ratings):
            item_features = items_df[items_df['item_id'] == item_id]
            if not item_features.empty:
                criterion_value = item_features[criterion].iloc[0]
                weighted_sum += criterion_value * rating
                total_weight += rating
        
        user_profile[criterion] = weighted_sum / total_weight if total_weight > 0 else 0.0
    
    return user_profile


def calculate_criteria_correlation(
    dataset: MultiCriteriaDataset
) -> pd.DataFrame:
    """
    Calculate correlation matrix between criteria.
    
    Args:
        dataset: MultiCriteriaDataset
        
    Returns:
        Correlation matrix as DataFrame
    """
    criteria_names = dataset.get_criteria_names()
    correlation_matrix = dataset.items_df[criteria_names].corr()
    return correlation_matrix


def analyze_dataset_statistics(dataset: MultiCriteriaDataset) -> Dict:
    """
    Analyze basic statistics of the dataset.
    
    Args:
        dataset: MultiCriteriaDataset to analyze
        
    Returns:
        Dictionary with statistics
    """
    stats = {
        'n_users': dataset.interactions_df['user_id'].nunique(),
        'n_items': dataset.items_df['item_id'].nunique(),
        'n_interactions': len(dataset.interactions_df),
        'sparsity': 1 - (len(dataset.interactions_df) / 
                        (dataset.interactions_df['user_id'].nunique() * 
                         dataset.items_df['item_id'].nunique())),
        'avg_interactions_per_user': len(dataset.interactions_df) / 
                                   dataset.interactions_df['user_id'].nunique(),
        'avg_interactions_per_item': len(dataset.interactions_df) / 
                                   dataset.items_df['item_id'].nunique(),
        'criteria_names': dataset.get_criteria_names()
    }
    
    # Add criteria statistics
    criteria_stats = {}
    for criterion in dataset.get_criteria_names():
        values = dataset.items_df[criterion]
        criteria_stats[criterion] = {
            'min': values.min(),
            'max': values.max(),
            'mean': values.mean(),
            'std': values.std(),
            'median': values.median()
        }
    
    stats['criteria_statistics'] = criteria_stats
    
    return stats
