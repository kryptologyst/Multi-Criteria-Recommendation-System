"""Multi-criteria recommendation models."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from pymcdm.methods import TOPSIS, VIKOR, COPRAS
from pymcdm.weights import entropy_weights

from src.data import MultiCriteriaDataset, Recommendation, User, Item


class BaseMultiCriteriaRecommender(ABC):
    """Abstract base class for multi-criteria recommenders."""
    
    def __init__(self, name: str) -> None:
        """Initialize the recommender."""
        self.name = name
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, dataset: MultiCriteriaDataset) -> None:
        """Fit the model to the dataset."""
        pass
    
    @abstractmethod
    def recommend(
        self, 
        user_id: str, 
        dataset: MultiCriteriaDataset, 
        top_k: int = 10,
        exclude_seen: bool = True
    ) -> List[Recommendation]:
        """Generate recommendations for a user."""
        pass
    
    def _get_candidate_items(
        self, 
        user_id: str, 
        dataset: MultiCriteriaDataset, 
        exclude_seen: bool = True
    ) -> List[str]:
        """Get candidate items for recommendation."""
        all_items = dataset.items_df['item_id'].tolist()
        
        if exclude_seen:
            seen_items = dataset.get_user_interactions(user_id)['item_id'].tolist()
            return [item for item in all_items if item not in seen_items]
        
        return all_items


class WeightedSumRecommender(BaseMultiCriteriaRecommender):
    """Weighted sum multi-criteria recommender."""
    
    def __init__(self, name: str = "WeightedSum") -> None:
        """Initialize the weighted sum recommender."""
        super().__init__(name)
        self.criteria_names: List[str] = []
    
    def fit(self, dataset: MultiCriteriaDataset) -> None:
        """Fit the model to the dataset."""
        self.criteria_names = dataset.get_criteria_names()
        self.is_fitted = True
    
    def recommend(
        self, 
        user_id: str, 
        dataset: MultiCriteriaDataset, 
        top_k: int = 10,
        exclude_seen: bool = True
    ) -> List[Recommendation]:
        """Generate recommendations using weighted sum."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making recommendations")
        
        # Get user weights
        user_weights = dataset.get_user_weights(user_id)
        if user_weights is None:
            # Use equal weights if user weights not available
            user_weights = {criterion: 1.0 / len(self.criteria_names) 
                           for criterion in self.criteria_names}
        
        # Get candidate items
        candidate_items = self._get_candidate_items(user_id, dataset, exclude_seen)
        
        recommendations = []
        for item_id in candidate_items:
            item_features = dataset.get_item_features(item_id)
            
            # Calculate weighted score
            score = sum(
                item_features.get(criterion, 0) * user_weights.get(criterion, 0)
                for criterion in self.criteria_names
            )
            
            # Calculate individual criterion scores for explanation
            criteria_scores = {
                criterion: item_features.get(criterion, 0) * user_weights.get(criterion, 0)
                for criterion in self.criteria_names
            }
            
            recommendations.append(Recommendation(
                item_id=item_id,
                score=score,
                criteria_scores=criteria_scores,
                explanation=f"Weighted sum score: {score:.3f}"
            ))
        
        # Sort by score and return top-k
        recommendations.sort(key=lambda x: x.score, reverse=True)
        return recommendations[:top_k]


class TOPSISRecommender(BaseMultiCriteriaRecommender):
    """TOPSIS (Technique for Order Preference by Similarity to Ideal Solution) recommender."""
    
    def __init__(self, name: str = "TOPSIS") -> None:
        """Initialize the TOPSIS recommender."""
        super().__init__(name)
        self.criteria_names: List[str] = []
        self.topsis: Optional[TOPSIS] = None
    
    def fit(self, dataset: MultiCriteriaDataset) -> None:
        """Fit the model to the dataset."""
        self.criteria_names = dataset.get_criteria_names()
        
        # Initialize TOPSIS with equal weights (will be updated per user)
        weights = np.ones(len(self.criteria_names)) / len(self.criteria_names)
        self.topsis = TOPSIS()
        
        self.is_fitted = True
    
    def recommend(
        self, 
        user_id: str, 
        dataset: MultiCriteriaDataset, 
        top_k: int = 10,
        exclude_seen: bool = True
    ) -> List[Recommendation]:
        """Generate recommendations using TOPSIS."""
        if not self.is_fitted or self.topsis is None:
            raise ValueError("Model must be fitted before making recommendations")
        
        # Get user weights
        user_weights = dataset.get_user_weights(user_id)
        if user_weights is None:
            weights = np.ones(len(self.criteria_names)) / len(self.criteria_names)
        else:
            weights = np.array([user_weights.get(criterion, 0) 
                              for criterion in self.criteria_names])
            weights = weights / weights.sum()  # Normalize
        
        # Get candidate items
        candidate_items = self._get_candidate_items(user_id, dataset, exclude_seen)
        
        if not candidate_items:
            return []
        
        # Prepare decision matrix
        decision_matrix = []
        for item_id in candidate_items:
            item_features = dataset.get_item_features(item_id)
            row = [item_features.get(criterion, 0) for criterion in self.criteria_names]
            decision_matrix.append(row)
        
        decision_matrix = np.array(decision_matrix)
        
        # All criteria are benefit criteria (higher is better)
        criteria_types = np.ones(len(self.criteria_names))
        
        # Calculate TOPSIS scores
        scores = self.topsis(decision_matrix, weights, criteria_types)
        
        # Create recommendations
        recommendations = []
        for i, item_id in enumerate(candidate_items):
            recommendations.append(Recommendation(
                item_id=item_id,
                score=scores[i],
                explanation=f"TOPSIS score: {scores[i]:.3f}"
            ))
        
        # Sort by score and return top-k
        recommendations.sort(key=lambda x: x.score, reverse=True)
        return recommendations[:top_k]


class VIKORRecommender(BaseMultiCriteriaRecommender):
    """VIKOR (VlseKriterijumska Optimizacija I Kompromisno Resenje) recommender."""
    
    def __init__(self, name: str = "VIKOR") -> None:
        """Initialize the VIKOR recommender."""
        super().__init__(name)
        self.criteria_names: List[str] = []
        self.vikor: Optional[VIKOR] = None
    
    def fit(self, dataset: MultiCriteriaDataset) -> None:
        """Fit the model to the dataset."""
        self.criteria_names = dataset.get_criteria_names()
        
        # Initialize VIKOR
        self.vikor = VIKOR()
        
        self.is_fitted = True
    
    def recommend(
        self, 
        user_id: str, 
        dataset: MultiCriteriaDataset, 
        top_k: int = 10,
        exclude_seen: bool = True
    ) -> List[Recommendation]:
        """Generate recommendations using VIKOR."""
        if not self.is_fitted or self.vikor is None:
            raise ValueError("Model must be fitted before making recommendations")
        
        # Get user weights
        user_weights = dataset.get_user_weights(user_id)
        if user_weights is None:
            weights = np.ones(len(self.criteria_names)) / len(self.criteria_names)
        else:
            weights = np.array([user_weights.get(criterion, 0) 
                              for criterion in self.criteria_names])
            weights = weights / weights.sum()  # Normalize
        
        # Get candidate items
        candidate_items = self._get_candidate_items(user_id, dataset, exclude_seen)
        
        if not candidate_items:
            return []
        
        # Prepare decision matrix
        decision_matrix = []
        for item_id in candidate_items:
            item_features = dataset.get_item_features(item_id)
            row = [item_features.get(criterion, 0) for criterion in self.criteria_names]
            decision_matrix.append(row)
        
        decision_matrix = np.array(decision_matrix)
        
        # All criteria are benefit criteria (higher is better)
        criteria_types = np.ones(len(self.criteria_names))
        
        # Calculate VIKOR scores
        scores = self.vikor(decision_matrix, weights, criteria_types)
        
        # Create recommendations
        recommendations = []
        for i, item_id in enumerate(candidate_items):
            recommendations.append(Recommendation(
                item_id=item_id,
                score=scores[i],
                explanation=f"VIKOR score: {scores[i]:.3f}"
            ))
        
        # Sort by score and return top-k
        recommendations.sort(key=lambda x: x.score, reverse=True)
        return recommendations[:top_k]


class UtilityBasedRecommender(BaseMultiCriteriaRecommender):
    """Utility-based multi-criteria recommender with customizable utility functions."""
    
    def __init__(
        self, 
        name: str = "UtilityBased",
        utility_functions: Optional[Dict[str, str]] = None
    ) -> None:
        """
        Initialize the utility-based recommender.
        
        Args:
            name: Model name
            utility_functions: Dict mapping criterion names to utility function types
                              ('linear', 'exponential', 'logarithmic')
        """
        super().__init__(name)
        self.criteria_names: List[str] = []
        self.utility_functions = utility_functions or {}
    
    def fit(self, dataset: MultiCriteriaDataset) -> None:
        """Fit the model to the dataset."""
        self.criteria_names = dataset.get_criteria_names()
        
        # Set default utility functions if not provided
        for criterion in self.criteria_names:
            if criterion not in self.utility_functions:
                self.utility_functions[criterion] = 'linear'
        
        self.is_fitted = True
    
    def _apply_utility_function(
        self, 
        value: float, 
        criterion: str, 
        min_val: float, 
        max_val: float
    ) -> float:
        """Apply utility function to normalize criterion value."""
        if max_val == min_val:
            return 1.0
        
        # Normalize to [0, 1]
        normalized = (value - min_val) / (max_val - min_val)
        
        utility_type = self.utility_functions.get(criterion, 'linear')
        
        if utility_type == 'linear':
            return normalized
        elif utility_type == 'exponential':
            return np.exp(normalized) / np.e
        elif utility_type == 'logarithmic':
            return np.log(1 + normalized) / np.log(2)
        else:
            return normalized
    
    def recommend(
        self, 
        user_id: str, 
        dataset: MultiCriteriaDataset, 
        top_k: int = 10,
        exclude_seen: bool = True
    ) -> List[Recommendation]:
        """Generate recommendations using utility functions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making recommendations")
        
        # Get user weights
        user_weights = dataset.get_user_weights(user_id)
        if user_weights is None:
            user_weights = {criterion: 1.0 / len(self.criteria_names) 
                           for criterion in self.criteria_names}
        
        # Get candidate items
        candidate_items = self._get_candidate_items(user_id, dataset, exclude_seen)
        
        if not candidate_items:
            return []
        
        # Calculate min/max values for each criterion
        criterion_ranges = {}
        for criterion in self.criteria_names:
            values = [dataset.get_item_features(item_id).get(criterion, 0) 
                     for item_id in candidate_items]
            criterion_ranges[criterion] = (min(values), max(values))
        
        recommendations = []
        for item_id in candidate_items:
            item_features = dataset.get_item_features(item_id)
            
            # Calculate utility score
            total_score = 0
            criteria_scores = {}
            
            for criterion in self.criteria_names:
                value = item_features.get(criterion, 0)
                min_val, max_val = criterion_ranges[criterion]
                utility = self._apply_utility_function(value, criterion, min_val, max_val)
                weighted_utility = utility * user_weights.get(criterion, 0)
                
                total_score += weighted_utility
                criteria_scores[criterion] = weighted_utility
            
            recommendations.append(Recommendation(
                item_id=item_id,
                score=total_score,
                criteria_scores=criteria_scores,
                explanation=f"Utility-based score: {total_score:.3f}"
            ))
        
        # Sort by score and return top-k
        recommendations.sort(key=lambda x: x.score, reverse=True)
        return recommendations[:top_k]
