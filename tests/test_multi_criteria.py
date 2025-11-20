"""Unit tests for multi-criteria recommendation system."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch

from src.data import MultiCriteriaDataset, Item, User, Recommendation
from src.models.multi_criteria import (
    WeightedSumRecommender,
    TOPSISRecommender,
    VIKORRecommender,
    UtilityBasedRecommender
)
from src.evaluation.metrics import MultiCriteriaEvaluator
from src.utils.data_generation import generate_synthetic_data


class TestDataStructures:
    """Test data structures."""
    
    def test_item_creation(self):
        """Test Item creation and validation."""
        item = Item(
            item_id="test_item",
            features={"price": 100, "quality": 4},
            metadata={"category": "electronics"}
        )
        
        assert item.item_id == "test_item"
        assert item.features["price"] == 100
        assert item.features["quality"] == 4
        assert item.metadata["category"] == "electronics"
    
    def test_item_validation(self):
        """Test Item validation."""
        with pytest.raises(ValueError):
            Item(item_id="", features={"price": 100})
        
        with pytest.raises(ValueError):
            Item(item_id="test", features={})
    
    def test_user_creation(self):
        """Test User creation and weight normalization."""
        user = User(
            user_id="test_user",
            criteria_weights={"price": 0.3, "quality": 0.7}
        )
        
        assert user.user_id == "test_user"
        assert user.criteria_weights["price"] == 0.3
        assert user.criteria_weights["quality"] == 0.7
    
    def test_user_weight_normalization(self):
        """Test User weight normalization."""
        user = User(
            user_id="test_user",
            criteria_weights={"price": 3, "quality": 7}
        )
        
        # Weights should be normalized to sum to 1
        assert abs(sum(user.criteria_weights.values()) - 1.0) < 1e-6
        assert user.criteria_weights["price"] == 0.3
        assert user.criteria_weights["quality"] == 0.7


class TestMultiCriteriaDataset:
    """Test MultiCriteriaDataset class."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        items_df = pd.DataFrame({
            'item_id': ['item1', 'item2', 'item3'],
            'price': [100, 200, 150],
            'quality': [4, 5, 3]
        })
        
        interactions_df = pd.DataFrame({
            'user_id': ['user1', 'user1', 'user2'],
            'item_id': ['item1', 'item2', 'item1'],
            'rating': [4.5, 3.0, 5.0]
        })
        
        users_df = pd.DataFrame({
            'user_id': ['user1', 'user2'],
            'price': [0.3, 0.7],
            'quality': [0.7, 0.3]
        })
        
        return MultiCriteriaDataset(items_df, interactions_df, users_df)
    
    def test_dataset_creation(self, sample_dataset):
        """Test dataset creation."""
        assert len(sample_dataset.items_df) == 3
        assert len(sample_dataset.interactions_df) == 3
        assert len(sample_dataset.users_df) == 2
    
    def test_get_item_features(self, sample_dataset):
        """Test getting item features."""
        features = sample_dataset.get_item_features('item1')
        assert features['price'] == 100
        assert features['quality'] == 4
    
    def test_get_user_interactions(self, sample_dataset):
        """Test getting user interactions."""
        interactions = sample_dataset.get_user_interactions('user1')
        assert len(interactions) == 2
        assert interactions['item_id'].tolist() == ['item1', 'item2']
    
    def test_get_user_weights(self, sample_dataset):
        """Test getting user weights."""
        weights = sample_dataset.get_user_weights('user1')
        assert weights['price'] == 0.3
        assert weights['quality'] == 0.7
    
    def test_get_criteria_names(self, sample_dataset):
        """Test getting criteria names."""
        criteria = sample_dataset.get_criteria_names()
        assert set(criteria) == {'price', 'quality'}
    
    def test_train_test_split(self, sample_dataset):
        """Test train-test split."""
        train_dataset, test_dataset = sample_dataset.train_test_split(test_size=0.5)
        
        # Check that all users are in either train or test
        train_users = set(train_dataset.interactions_df['user_id'].unique())
        test_users = set(test_dataset.interactions_df['user_id'].unique())
        all_users = set(sample_dataset.interactions_df['user_id'].unique())
        
        assert train_users | test_users == all_users
        assert len(train_users & test_users) == 0  # No overlap


class TestRecommendationModels:
    """Test recommendation models."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        items_df = pd.DataFrame({
            'item_id': ['item1', 'item2', 'item3'],
            'price': [100, 200, 150],
            'quality': [4, 5, 3]
        })
        
        interactions_df = pd.DataFrame({
            'user_id': ['user1', 'user1'],
            'item_id': ['item1', 'item2'],
            'rating': [4.5, 3.0]
        })
        
        users_df = pd.DataFrame({
            'user_id': ['user1'],
            'price': [0.3],
            'quality': [0.7]
        })
        
        return MultiCriteriaDataset(items_df, interactions_df, users_df)
    
    def test_weighted_sum_recommender(self, sample_dataset):
        """Test WeightedSumRecommender."""
        model = WeightedSumRecommender()
        model.fit(sample_dataset)
        
        recommendations = model.recommend('user1', sample_dataset, top_k=2)
        
        assert len(recommendations) <= 2
        assert all(isinstance(rec, Recommendation) for rec in recommendations)
        assert all(rec.item_id != 'item1' for rec in recommendations)  # Exclude seen items
    
    def test_topsis_recommender(self, sample_dataset):
        """Test TOPSISRecommender."""
        model = TOPSISRecommender()
        model.fit(sample_dataset)
        
        recommendations = model.recommend('user1', sample_dataset, top_k=2)
        
        assert len(recommendations) <= 2
        assert all(isinstance(rec, Recommendation) for rec in recommendations)
    
    def test_vikor_recommender(self, sample_dataset):
        """Test VIKORRecommender."""
        model = VIKORRecommender()
        model.fit(sample_dataset)
        
        recommendations = model.recommend('user1', sample_dataset, top_k=2)
        
        assert len(recommendations) <= 2
        assert all(isinstance(rec, Recommendation) for rec in recommendations)
    
    def test_utility_based_recommender(self, sample_dataset):
        """Test UtilityBasedRecommender."""
        model = UtilityBasedRecommender()
        model.fit(sample_dataset)
        
        recommendations = model.recommend('user1', sample_dataset, top_k=2)
        
        assert len(recommendations) <= 2
        assert all(isinstance(rec, Recommendation) for rec in recommendations)
    
    def test_model_not_fitted_error(self, sample_dataset):
        """Test that unfitted models raise errors."""
        model = WeightedSumRecommender()
        
        with pytest.raises(ValueError):
            model.recommend('user1', sample_dataset)


class TestEvaluationMetrics:
    """Test evaluation metrics."""
    
    @pytest.fixture
    def sample_recommendations(self):
        """Create sample recommendations for testing."""
        recommendations = {
            'user1': [
                Recommendation(item_id='item1', score=0.9),
                Recommendation(item_id='item2', score=0.8),
                Recommendation(item_id='item3', score=0.7)
            ],
            'user2': [
                Recommendation(item_id='item2', score=0.9),
                Recommendation(item_id='item1', score=0.8)
            ]
        }
        return recommendations
    
    @pytest.fixture
    def sample_test_dataset(self):
        """Create sample test dataset."""
        items_df = pd.DataFrame({
            'item_id': ['item1', 'item2', 'item3'],
            'price': [100, 200, 150],
            'quality': [4, 5, 3]
        })
        
        interactions_df = pd.DataFrame({
            'user_id': ['user1', 'user1', 'user2'],
            'item_id': ['item1', 'item3', 'item2'],
            'rating': [4.5, 3.0, 5.0]
        })
        
        return MultiCriteriaDataset(items_df, interactions_df)
    
    def test_evaluator_creation(self):
        """Test evaluator creation."""
        evaluator = MultiCriteriaEvaluator(k_values=[5, 10])
        assert evaluator.k_values == [5, 10]
    
    def test_precision_calculation(self, sample_recommendations, sample_test_dataset):
        """Test precision calculation."""
        evaluator = MultiCriteriaEvaluator(k_values=[2])
        
        precision = evaluator._calculate_precision_at_k(sample_recommendations, sample_test_dataset)
        
        # user1: recommended [item1, item2], relevant [item1, item3], precision@2 = 1/2 = 0.5
        # user2: recommended [item2, item1], relevant [item2], precision@2 = 1/2 = 0.5
        # Average precision = 0.5
        assert precision[2] == 0.5
    
    def test_recall_calculation(self, sample_recommendations, sample_test_dataset):
        """Test recall calculation."""
        evaluator = MultiCriteriaEvaluator(k_values=[2])
        
        recall = evaluator._calculate_recall_at_k(sample_recommendations, sample_test_dataset)
        
        # user1: recommended [item1, item2], relevant [item1, item3], recall@2 = 1/2 = 0.5
        # user2: recommended [item2, item1], relevant [item2], recall@2 = 1/1 = 1.0
        # Average recall = 0.75
        assert recall[2] == 0.75


class TestDataGeneration:
    """Test data generation utilities."""
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        items_df, interactions_df, users_df = generate_synthetic_data(
            n_users=10, n_items=5, n_interactions=20, seed=42
        )
        
        assert len(items_df) == 5
        assert len(interactions_df) == 20
        assert len(users_df) == 10
        
        # Check required columns
        assert 'item_id' in items_df.columns
        assert 'user_id' in interactions_df.columns
        assert 'item_id' in interactions_df.columns
        assert 'user_id' in users_df.columns
    
    def test_data_generation_reproducibility(self):
        """Test that data generation is reproducible with same seed."""
        data1 = generate_synthetic_data(n_users=5, n_items=3, n_interactions=10, seed=42)
        data2 = generate_synthetic_data(n_users=5, n_items=3, n_interactions=10, seed=42)
        
        # Should be identical with same seed
        pd.testing.assert_frame_equal(data1[0], data2[0])
        pd.testing.assert_frame_equal(data1[1], data2[1])
        pd.testing.assert_frame_equal(data1[2], data2[2])


if __name__ == "__main__":
    pytest.main([__file__])
