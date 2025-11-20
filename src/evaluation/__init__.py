"""Evaluation metrics for multi-criteria recommendation systems."""

from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd
from collections import defaultdict

from src.data import MultiCriteriaDataset, Recommendation, EvaluationResult


class MultiCriteriaEvaluator:
    """Evaluator for multi-criteria recommendation systems."""
    
    def __init__(self, k_values: List[int] = None) -> None:
        """
        Initialize the evaluator.
        
        Args:
            k_values: List of k values for precision@k, recall@k, etc.
        """
        self.k_values = k_values or [5, 10, 20]
    
    def evaluate(
        self,
        model_name: str,
        recommendations: Dict[str, List[Recommendation]],
        test_dataset: MultiCriteriaDataset,
        train_dataset: MultiCriteriaDataset
    ) -> EvaluationResult:
        """
        Evaluate a model's performance.
        
        Args:
            model_name: Name of the model being evaluated
            recommendations: Dict mapping user_id to list of recommendations
            test_dataset: Test dataset for ground truth
            train_dataset: Training dataset for coverage calculation
            
        Returns:
            EvaluationResult with all metrics
        """
        # Calculate ranking metrics
        precision_at_k = self._calculate_precision_at_k(recommendations, test_dataset)
        recall_at_k = self._calculate_recall_at_k(recommendations, test_dataset)
        ndcg_at_k = self._calculate_ndcg_at_k(recommendations, test_dataset)
        
        # Calculate diversity and novelty metrics
        coverage = self._calculate_coverage(recommendations, train_dataset)
        diversity = self._calculate_diversity(recommendations, test_dataset)
        novelty = self._calculate_novelty(recommendations, train_dataset)
        
        return EvaluationResult(
            model_name=model_name,
            precision_at_k=precision_at_k,
            recall_at_k=recall_at_k,
            ndcg_at_k=ndcg_at_k,
            coverage=coverage,
            diversity=diversity,
            novelty=novelty
        )
    
    def _get_relevant_items(self, user_id: str, dataset: MultiCriteriaDataset) -> Set[str]:
        """Get set of relevant items for a user."""
        user_interactions = dataset.get_user_interactions(user_id)
        return set(user_interactions['item_id'].tolist())
    
    def _calculate_precision_at_k(
        self, 
        recommendations: Dict[str, List[Recommendation]], 
        test_dataset: MultiCriteriaDataset
    ) -> Dict[int, float]:
        """Calculate precision@k for different k values."""
        precision_scores = {k: [] for k in self.k_values}
        
        for user_id, user_recs in recommendations.items():
            relevant_items = self._get_relevant_items(user_id, test_dataset)
            
            for k in self.k_values:
                if len(user_recs) >= k:
                    recommended_items = {rec.item_id for rec in user_recs[:k]}
                    precision = len(recommended_items & relevant_items) / k
                    precision_scores[k].append(precision)
        
        return {k: np.mean(scores) if scores else 0.0 
                for k, scores in precision_scores.items()}
    
    def _calculate_recall_at_k(
        self, 
        recommendations: Dict[str, List[Recommendation]], 
        test_dataset: MultiCriteriaDataset
    ) -> Dict[int, float]:
        """Calculate recall@k for different k values."""
        recall_scores = {k: [] for k in self.k_values}
        
        for user_id, user_recs in recommendations.items():
            relevant_items = self._get_relevant_items(user_id, test_dataset)
            
            if not relevant_items:
                continue
            
            for k in self.k_values:
                if len(user_recs) >= k:
                    recommended_items = {rec.item_id for rec in user_recs[:k]}
                    recall = len(recommended_items & relevant_items) / len(relevant_items)
                    recall_scores[k].append(recall)
        
        return {k: np.mean(scores) if scores else 0.0 
                for k, scores in recall_scores.items()}
    
    def _calculate_ndcg_at_k(
        self, 
        recommendations: Dict[str, List[Recommendation]], 
        test_dataset: MultiCriteriaDataset
    ) -> Dict[int, float]:
        """Calculate NDCG@k for different k values."""
        ndcg_scores = {k: [] for k in self.k_values}
        
        for user_id, user_recs in recommendations.items():
            relevant_items = self._get_relevant_items(user_id, test_dataset)
            
            if not relevant_items:
                continue
            
            for k in self.k_values:
                if len(user_recs) >= k:
                    # Calculate DCG
                    dcg = 0.0
                    for i, rec in enumerate(user_recs[:k]):
                        if rec.item_id in relevant_items:
                            dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0
                    
                    # Calculate IDCG (ideal DCG)
                    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(relevant_items))))
                    
                    # Calculate NDCG
                    ndcg = dcg / idcg if idcg > 0 else 0.0
                    ndcg_scores[k].append(ndcg)
        
        return {k: np.mean(scores) if scores else 0.0 
                for k, scores in ndcg_scores.items()}
    
    def _calculate_coverage(
        self, 
        recommendations: Dict[str, List[Recommendation]], 
        train_dataset: MultiCriteriaDataset
    ) -> float:
        """Calculate catalog coverage."""
        all_items = set(train_dataset.items_df['item_id'].tolist())
        recommended_items = set()
        
        for user_recs in recommendations.values():
            for rec in user_recs:
                recommended_items.add(rec.item_id)
        
        return len(recommended_items) / len(all_items) if all_items else 0.0
    
    def _calculate_diversity(
        self, 
        recommendations: Dict[str, List[Recommendation]], 
        test_dataset: MultiCriteriaDataset
    ) -> float:
        """Calculate intra-list diversity using cosine similarity."""
        diversity_scores = []
        
        for user_recs in recommendations.values():
            if len(user_recs) < 2:
                continue
            
            # Get item features for recommendations
            item_features = []
            for rec in user_recs:
                features = test_dataset.get_item_features(rec.item_id)
                feature_vector = np.array(list(features.values()))
                item_features.append(feature_vector)
            
            if not item_features:
                continue
            
            # Calculate pairwise cosine similarities
            similarities = []
            for i in range(len(item_features)):
                for j in range(i + 1, len(item_features)):
                    vec1, vec2 = item_features[i], item_features[j]
                    similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                    similarities.append(similarity)
            
            # Diversity is 1 - average similarity
            avg_similarity = np.mean(similarities) if similarities else 0.0
            diversity = 1.0 - avg_similarity
            diversity_scores.append(diversity)
        
        return np.mean(diversity_scores) if diversity_scores else 0.0
    
    def _calculate_novelty(
        self, 
        recommendations: Dict[str, List[Recommendation]], 
        train_dataset: MultiCriteriaDataset
    ) -> float:
        """Calculate novelty based on item popularity in training data."""
        # Calculate item popularity in training data
        item_counts = train_dataset.interactions_df['item_id'].value_counts()
        total_interactions = len(train_dataset.interactions_df)
        
        novelty_scores = []
        
        for user_recs in recommendations.values():
            user_novelty = []
            for rec in user_recs:
                item_popularity = item_counts.get(rec.item_id, 0) / total_interactions
                # Novelty is inverse of popularity (with log to handle zero counts)
                novelty = -np.log2(item_popularity + 1e-10)
                user_novelty.append(novelty)
            
            if user_novelty:
                novelty_scores.append(np.mean(user_novelty))
        
        return np.mean(novelty_scores) if novelty_scores else 0.0
    
    def create_leaderboard(self, results: List[EvaluationResult]) -> pd.DataFrame:
        """Create a leaderboard comparing multiple models."""
        leaderboard_data = []
        
        for result in results:
            row = {
                'Model': result.model_name,
                'Precision@5': result.precision_at_k.get(5, 0.0),
                'Precision@10': result.precision_at_k.get(10, 0.0),
                'Recall@5': result.recall_at_k.get(5, 0.0),
                'Recall@10': result.recall_at_k.get(10, 0.0),
                'NDCG@5': result.ndcg_at_k.get(5, 0.0),
                'NDCG@10': result.ndcg_at_k.get(10, 0.0),
                'Coverage': result.coverage,
                'Diversity': result.diversity,
                'Novelty': result.novelty
            }
            leaderboard_data.append(row)
        
        df = pd.DataFrame(leaderboard_data)
        
        # Sort by NDCG@10 (primary) and Precision@10 (secondary)
        df = df.sort_values(['NDCG@10', 'Precision@10'], ascending=False)
        
        return df
