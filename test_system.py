#!/usr/bin/env python3
"""
Simple test script to verify the multi-criteria recommendation system works end-to-end.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from src.data import MultiCriteriaDataset, Item, User, Recommendation
        print("✓ Data modules imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import data modules: {e}")
        return False
    
    try:
        from src.models.multi_criteria import (
            WeightedSumRecommender, TOPSISRecommender, 
            VIKORRecommender, UtilityBasedRecommender
        )
        print("✓ Model modules imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import model modules: {e}")
        return False
    
    try:
        from src.evaluation.metrics import MultiCriteriaEvaluator
        print("✓ Evaluation modules imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import evaluation modules: {e}")
        return False
    
    try:
        from src.utils.data_generation import generate_synthetic_data
        print("✓ Utility modules imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import utility modules: {e}")
        return False
    
    return True


def test_data_generation():
    """Test data generation."""
    print("\nTesting data generation...")
    
    try:
        from src.utils.data_generation import generate_synthetic_data
        from src.data import MultiCriteriaDataset
        
        # Generate small dataset
        items_df, interactions_df, users_df = generate_synthetic_data(
            n_users=10, n_items=5, n_interactions=20, seed=42
        )
        
        dataset = MultiCriteriaDataset(items_df, interactions_df, users_df)
        
        print(f"✓ Generated dataset: {len(items_df)} items, {len(users_df)} users, {len(interactions_df)} interactions")
        
        # Test basic operations
        criteria = dataset.get_criteria_names()
        print(f"✓ Criteria: {criteria}")
        
        item_features = dataset.get_item_features(items_df['item_id'].iloc[0])
        print(f"✓ Item features: {item_features}")
        
        return True
        
    except Exception as e:
        print(f"✗ Data generation failed: {e}")
        return False


def test_model_training():
    """Test model training and recommendations."""
    print("\nTesting model training...")
    
    try:
        from src.utils.data_generation import generate_synthetic_data
        from src.data import MultiCriteriaDataset
        from src.models.multi_criteria import WeightedSumRecommender
        
        # Generate data
        items_df, interactions_df, users_df = generate_synthetic_data(
            n_users=20, n_items=10, n_interactions=50, seed=42
        )
        dataset = MultiCriteriaDataset(items_df, interactions_df, users_df)
        
        # Train model
        model = WeightedSumRecommender()
        model.fit(dataset)
        print("✓ Model trained successfully")
        
        # Generate recommendations
        user_id = users_df['user_id'].iloc[0]
        recommendations = model.recommend(user_id, dataset, top_k=3)
        
        print(f"✓ Generated {len(recommendations)} recommendations for user {user_id}")
        
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec.item_id}: {rec.score:.3f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model training failed: {e}")
        return False


def test_evaluation():
    """Test evaluation metrics."""
    print("\nTesting evaluation...")
    
    try:
        from src.utils.data_generation import generate_synthetic_data
        from src.data import MultiCriteriaDataset
        from src.models.multi_criteria import WeightedSumRecommender
        from src.evaluation.metrics import MultiCriteriaEvaluator
        
        # Generate data
        items_df, interactions_df, users_df = generate_synthetic_data(
            n_users=20, n_items=10, n_interactions=50, seed=42
        )
        dataset = MultiCriteriaDataset(items_df, interactions_df, users_df)
        
        # Split data
        train_dataset, test_dataset = dataset.train_test_split(test_size=0.3, random_state=42)
        
        # Train model
        model = WeightedSumRecommender()
        model.fit(train_dataset)
        
        # Generate recommendations for test users
        recommendations = {}
        test_users = test_dataset.interactions_df['user_id'].unique()[:3]  # Test with 3 users
        
        for user_id in test_users:
            recs = model.recommend(user_id, train_dataset, top_k=5)
            recommendations[user_id] = recs
        
        # Evaluate
        evaluator = MultiCriteriaEvaluator(k_values=[5])
        result = evaluator.evaluate(
            model_name="TestModel",
            recommendations=recommendations,
            test_dataset=test_dataset,
            train_dataset=train_dataset
        )
        
        print(f"✓ Evaluation completed:")
        print(f"  Precision@5: {result.precision_at_k.get(5, 0.0):.3f}")
        print(f"  Recall@5: {result.recall_at_k.get(5, 0.0):.3f}")
        print(f"  NDCG@5: {result.ndcg_at_k.get(5, 0.0):.3f}")
        print(f"  Coverage: {result.coverage:.3f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Evaluation failed: {e}")
        return False


def main():
    """Run all tests."""
    print("Multi-Criteria Recommendation System - End-to-End Test")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_data_generation,
        test_model_training,
        test_evaluation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 60)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is working correctly.")
        return True
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
