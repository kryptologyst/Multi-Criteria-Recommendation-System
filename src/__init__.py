"""Core data structures and types for multi-criteria recommendation system."""

from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Item:
    """Represents an item with multi-criteria features."""
    
    item_id: str
    features: Dict[str, float]
    metadata: Optional[Dict[str, str]] = None
    
    def __post_init__(self) -> None:
        """Validate item data after initialization."""
        if not self.item_id:
            raise ValueError("Item ID cannot be empty")
        if not self.features:
            raise ValueError("Item must have at least one feature")


@dataclass
class User:
    """Represents a user with preference weights for different criteria."""
    
    user_id: str
    criteria_weights: Dict[str, float]
    preferences: Optional[Dict[str, float]] = None
    
    def __post_init__(self) -> None:
        """Validate user data after initialization."""
        if not self.user_id:
            raise ValueError("User ID cannot be empty")
        if not self.criteria_weights:
            raise ValueError("User must have criteria weights")
        
        # Normalize weights to sum to 1
        total_weight = sum(self.criteria_weights.values())
        if total_weight > 0:
            self.criteria_weights = {
                criterion: weight / total_weight 
                for criterion, weight in self.criteria_weights.items()
            }


@dataclass
class Recommendation:
    """Represents a recommendation result."""
    
    item_id: str
    score: float
    explanation: Optional[str] = None
    criteria_scores: Optional[Dict[str, float]] = None


@dataclass
class EvaluationResult:
    """Represents evaluation metrics for a model."""
    
    model_name: str
    precision_at_k: Dict[int, float]
    recall_at_k: Dict[int, float]
    ndcg_at_k: Dict[int, float]
    coverage: float
    diversity: float
    novelty: float


class MultiCriteriaDataset:
    """Dataset class for multi-criteria recommendation data."""
    
    def __init__(
        self,
        items_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
        users_df: Optional[pd.DataFrame] = None
    ) -> None:
        """
        Initialize dataset.
        
        Args:
            items_df: DataFrame with columns ['item_id', 'feature1', 'feature2', ...]
            interactions_df: DataFrame with columns ['user_id', 'item_id', 'rating', 'timestamp']
            users_df: Optional DataFrame with columns ['user_id', 'weight1', 'weight2', ...]
        """
        self.items_df = items_df
        self.interactions_df = interactions_df
        self.users_df = users_df
        
        self._validate_data()
    
    def _validate_data(self) -> None:
        """Validate dataset structure."""
        required_item_cols = ['item_id']
        required_interaction_cols = ['user_id', 'item_id']
        
        if not all(col in self.items_df.columns for col in required_item_cols):
            raise ValueError(f"Items DataFrame must contain columns: {required_item_cols}")
        
        if not all(col in self.interactions_df.columns for col in required_interaction_cols):
            raise ValueError(f"Interactions DataFrame must contain columns: {required_interaction_cols}")
    
    def get_item_features(self, item_id: str) -> Dict[str, float]:
        """Get features for a specific item."""
        item_row = self.items_df[self.items_df['item_id'] == item_id]
        if item_row.empty:
            raise ValueError(f"Item {item_id} not found")
        
        features = item_row.iloc[0].to_dict()
        features.pop('item_id', None)
        return {k: float(v) for k, v in features.items()}
    
    def get_user_interactions(self, user_id: str) -> pd.DataFrame:
        """Get all interactions for a specific user."""
        return self.interactions_df[self.interactions_df['user_id'] == user_id]
    
    def get_user_weights(self, user_id: str) -> Optional[Dict[str, float]]:
        """Get criteria weights for a specific user."""
        if self.users_df is None:
            return None
        
        user_row = self.users_df[self.users_df['user_id'] == user_id]
        if user_row.empty:
            return None
        
        weights = user_row.iloc[0].to_dict()
        weights.pop('user_id', None)
        return {k: float(v) for k, v in weights.items()}
    
    def get_criteria_names(self) -> List[str]:
        """Get list of criteria names from items."""
        return [col for col in self.items_df.columns if col != 'item_id']
    
    def train_test_split(
        self, 
        test_size: float = 0.2, 
        random_state: int = 42
    ) -> Tuple['MultiCriteriaDataset', 'MultiCriteriaDataset']:
        """Split interactions into train and test sets."""
        np.random.seed(random_state)
        
        # Sort by timestamp if available
        if 'timestamp' in self.interactions_df.columns:
            interactions_sorted = self.interactions_df.sort_values('timestamp')
        else:
            interactions_sorted = self.interactions_df.sample(frac=1, random_state=random_state)
        
        # Split by users to avoid data leakage
        unique_users = interactions_sorted['user_id'].unique()
        test_users = np.random.choice(
            unique_users, 
            size=int(len(unique_users) * test_size), 
            replace=False
        )
        
        train_interactions = interactions_sorted[
            ~interactions_sorted['user_id'].isin(test_users)
        ]
        test_interactions = interactions_sorted[
            interactions_sorted['user_id'].isin(test_users)
        ]
        
        train_dataset = MultiCriteriaDataset(
            self.items_df, train_interactions, self.users_df
        )
        test_dataset = MultiCriteriaDataset(
            self.items_df, test_interactions, self.users_df
        )
        
        return train_dataset, test_dataset
