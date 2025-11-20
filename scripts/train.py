#!/usr/bin/env python3
"""
Main training and evaluation script for multi-criteria recommendation system.

This script demonstrates how to:
1. Generate or load synthetic data
2. Train multiple multi-criteria recommendation models
3. Evaluate models using comprehensive metrics
4. Create a model comparison leaderboard
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data import MultiCriteriaDataset
from src.models.multi_criteria import (
    WeightedSumRecommender,
    TOPSISRecommender,
    VIKORRecommender,
    UtilityBasedRecommender
)
from src.evaluation.metrics import MultiCriteriaEvaluator
from src.utils.data_generation import (
    generate_synthetic_data,
    save_dataset_to_csv,
    analyze_dataset_statistics
)


def setup_directories() -> None:
    """Create necessary directories."""
    directories = ['data', 'models/saved', 'logs', 'assets']
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def generate_and_save_data(
    n_users: int = 1000,
    n_items: int = 500,
    n_interactions: int = 10000,
    criteria: List[str] = None,
    seed: int = 42
) -> MultiCriteriaDataset:
    """Generate synthetic data and save to CSV files."""
    print("Generating synthetic multi-criteria recommendation data...")
    
    if criteria is None:
        criteria = ['price', 'quality', 'brand', 'convenience']
    
    items_df, interactions_df, users_df = generate_synthetic_data(
        n_users=n_users,
        n_items=n_items,
        n_interactions=n_interactions,
        criteria=criteria,
        seed=seed
    )
    
    # Save to CSV files
    items_path = "data/items.csv"
    interactions_path = "data/interactions.csv"
    users_path = "data/users.csv"
    
    save_dataset_to_csv(
        MultiCriteriaDataset(items_df, interactions_df, users_df),
        items_path, interactions_path, users_path
    )
    
    print(f"Data saved to:")
    print(f"  - Items: {items_path}")
    print(f"  - Interactions: {interactions_path}")
    print(f"  - Users: {users_path}")
    
    # Analyze dataset statistics
    dataset = MultiCriteriaDataset(items_df, interactions_df, users_df)
    stats = analyze_dataset_statistics(dataset)
    
    print("\nDataset Statistics:")
    print(f"  - Users: {stats['n_users']}")
    print(f"  - Items: {stats['n_items']}")
    print(f"  - Interactions: {stats['n_interactions']}")
    print(f"  - Sparsity: {stats['sparsity']:.3f}")
    print(f"  - Criteria: {', '.join(stats['criteria_names'])}")
    
    return dataset


def train_and_evaluate_models(
    train_dataset: MultiCriteriaDataset,
    test_dataset: MultiCriteriaDataset,
    top_k: int = 10
) -> List[Dict]:
    """Train and evaluate multiple multi-criteria recommendation models."""
    
    # Initialize models
    models = [
        WeightedSumRecommender("WeightedSum"),
        TOPSISRecommender("TOPSIS"),
        VIKORRecommender("VIKOR"),
        UtilityBasedRecommender("UtilityBased"),
        UtilityBasedRecommender(
            "UtilityBased-Exp", 
            utility_functions={'price': 'exponential', 'quality': 'linear'}
        )
    ]
    
    evaluator = MultiCriteriaEvaluator(k_values=[5, 10, 20])
    results = []
    
    print(f"\nTraining and evaluating {len(models)} models...")
    
    for model in tqdm(models, desc="Models"):
        print(f"\nTraining {model.name}...")
        
        # Fit model
        model.fit(train_dataset)
        
        # Generate recommendations for all test users
        test_users = test_dataset.interactions_df['user_id'].unique()
        recommendations = {}
        
        for user_id in tqdm(test_users, desc=f"Generating recommendations for {model.name}", leave=False):
            try:
                user_recs = model.recommend(
                    user_id=user_id,
                    dataset=train_dataset,
                    top_k=top_k,
                    exclude_seen=True
                )
                recommendations[user_id] = user_recs
            except Exception as e:
                print(f"Warning: Failed to generate recommendations for user {user_id}: {e}")
                continue
        
        if not recommendations:
            print(f"Warning: No recommendations generated for {model.name}")
            continue
        
        # Evaluate model
        print(f"Evaluating {model.name}...")
        evaluation_result = evaluator.evaluate(
            model_name=model.name,
            recommendations=recommendations,
            test_dataset=test_dataset,
            train_dataset=train_dataset
        )
        
        results.append(evaluation_result)
        
        # Print results
        print(f"\n{model.name} Results:")
        print(f"  Precision@5: {evaluation_result.precision_at_k.get(5, 0.0):.3f}")
        print(f"  Precision@10: {evaluation_result.precision_at_k.get(10, 0.0):.3f}")
        print(f"  Recall@5: {evaluation_result.recall_at_k.get(5, 0.0):.3f}")
        print(f"  Recall@10: {evaluation_result.recall_at_k.get(10, 0.0):.3f}")
        print(f"  NDCG@5: {evaluation_result.ndcg_at_k.get(5, 0.0):.3f}")
        print(f"  NDCG@10: {evaluation_result.ndcg_at_k.get(10, 0.0):.3f}")
        print(f"  Coverage: {evaluation_result.coverage:.3f}")
        print(f"  Diversity: {evaluation_result.diversity:.3f}")
        print(f"  Novelty: {evaluation_result.novelty:.3f}")
    
    return results


def create_leaderboard(results: List) -> pd.DataFrame:
    """Create and display model comparison leaderboard."""
    evaluator = MultiCriteriaEvaluator()
    leaderboard = evaluator.create_leaderboard(results)
    
    print("\n" + "="*80)
    print("MODEL COMPARISON LEADERBOARD")
    print("="*80)
    print(leaderboard.to_string(index=False, float_format='%.3f'))
    
    # Save leaderboard
    leaderboard_path = "assets/model_leaderboard.csv"
    leaderboard.to_csv(leaderboard_path, index=False)
    print(f"\nLeaderboard saved to: {leaderboard_path}")
    
    return leaderboard


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Multi-criteria Recommendation System")
    parser.add_argument("--n-users", type=int, default=1000, help="Number of users")
    parser.add_argument("--n-items", type=int, default=500, help="Number of items")
    parser.add_argument("--n-interactions", type=int, default=10000, help="Number of interactions")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set size")
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--criteria", nargs="+", default=None, help="Criteria names")
    
    args = parser.parse_args()
    
    # Set random seed
    np.random.seed(args.seed)
    
    # Setup directories
    setup_directories()
    
    print("Multi-Criteria Recommendation System")
    print("="*50)
    
    # Generate or load data
    dataset = generate_and_save_data(
        n_users=args.n_users,
        n_items=args.n_items,
        n_interactions=args.n_interactions,
        criteria=args.criteria,
        seed=args.seed
    )
    
    # Split data
    print(f"\nSplitting data (test_size={args.test_size})...")
    train_dataset, test_dataset = dataset.train_test_split(
        test_size=args.test_size,
        random_state=args.seed
    )
    
    print(f"Train set: {len(train_dataset.interactions_df)} interactions")
    print(f"Test set: {len(test_dataset.interactions_df)} interactions")
    
    # Train and evaluate models
    results = train_and_evaluate_models(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        top_k=args.top_k
    )
    
    # Create leaderboard
    if results:
        leaderboard = create_leaderboard(results)
        
        print("\n" + "="*80)
        print("EXPERIMENT COMPLETED SUCCESSFULLY")
        print("="*80)
        print(f"Best model by NDCG@10: {leaderboard.iloc[0]['Model']}")
        print(f"NDCG@10 score: {leaderboard.iloc[0]['NDCG@10']:.3f}")
    else:
        print("No results to display.")


if __name__ == "__main__":
    main()
