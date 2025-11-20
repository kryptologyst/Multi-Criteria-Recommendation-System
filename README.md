# Multi-Criteria Recommendation System

A comprehensive multi-criteria recommendation system that implements multiple algorithms for handling recommendations based on multiple criteria simultaneously. This system is designed to be clean, reproducible, and showcase-ready.

## Features

- **Multiple Algorithms**: Weighted Sum, TOPSIS, VIKOR, and Utility-Based approaches
- **Comprehensive Evaluation**: Precision@K, Recall@K, NDCG@K, Coverage, Diversity, Novelty
- **Interactive Demo**: Streamlit-based web interface for exploring recommendations
- **Synthetic Data Generation**: Realistic multi-criteria datasets for testing
- **Production Ready**: Clean code with type hints, docstrings, and comprehensive testing

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Multi-Criteria-Recommendation-System.git
cd Multi-Criteria-Recommendation-System
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Demo

1. Generate synthetic data and train models:
```bash
python scripts/train.py --n-users 1000 --n-items 500 --n-interactions 10000
```

2. Launch the interactive demo:
```bash
streamlit run scripts/demo.py
```

## Project Structure

```
├── src/                          # Source code
│   ├── data.py                   # Data structures and dataset classes
│   ├── models/                   # Recommendation models
│   │   └── multi_criteria.py     # Multi-criteria algorithms
│   ├── evaluation/               # Evaluation metrics
│   │   └── metrics.py            # Evaluation framework
│   └── utils/                    # Utility functions
│       └── data_generation.py    # Data generation utilities
├── scripts/                      # Executable scripts
│   ├── train.py                  # Training and evaluation script
│   └── demo.py                   # Streamlit demo
├── tests/                        # Unit tests
│   └── test_multi_criteria.py    # Test suite
├── data/                         # Data files
├── models/saved/                 # Saved model files
├── assets/                       # Generated assets (leaderboards, plots)
├── configs/                      # Configuration files
├── notebooks/                    # Jupyter notebooks
├── requirements.txt              # Python dependencies
├── pyproject.toml                # Project configuration
└── README.md                     # This file
```

## Algorithms

### 1. Weighted Sum Recommender
Simple weighted linear combination of criteria values based on user preferences.

**Formula**: `score = Σ(w_i * x_i)` where `w_i` is user weight for criterion `i` and `x_i` is item's value for criterion `i`.

### 2. TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)
Finds alternatives that are closest to the ideal solution and farthest from the negative ideal solution.

**Advantages**: 
- Considers both positive and negative ideal solutions
- Provides ranking based on relative distance

### 3. VIKOR (VlseKriterijumska Optimizacija I Kompromisno Resenje)
Compromise solution method that provides a ranking based on closeness to the ideal solution.

**Advantages**:
- Provides compromise solutions
- Good for decision-making scenarios

### 4. Utility-Based Recommender
Uses customizable utility functions (linear, exponential, logarithmic) to transform criterion values before aggregation.

**Advantages**:
- Flexible utility functions
- Better handling of non-linear preferences

## Dataset Schema

### Items CSV (`data/items.csv`)
```csv
item_id,price,quality,brand,convenience
item_0001,299.99,4.2,4,3.8
item_0002,149.50,3.5,3,4.1
...
```

### Interactions CSV (`data/interactions.csv`)
```csv
user_id,item_id,rating,timestamp
user_0001,item_0001,4.5,2024-01-15 10:30:00
user_0001,item_0002,3.0,2024-01-16 14:20:00
...
```

### Users CSV (`data/users.csv`)
```csv
user_id,price,quality,brand,convenience
user_0001,0.3,0.5,0.1,0.1
user_0002,0.1,0.7,0.1,0.1
...
```

## Usage Examples

### Basic Usage

```python
from src.data import MultiCriteriaDataset
from src.models.multi_criteria import WeightedSumRecommender
from src.utils.data_generation import generate_synthetic_data

# Generate synthetic data
items_df, interactions_df, users_df = generate_synthetic_data()
dataset = MultiCriteriaDataset(items_df, interactions_df, users_df)

# Train model
model = WeightedSumRecommender()
model.fit(dataset)

# Generate recommendations
recommendations = model.recommend('user_0001', dataset, top_k=10)
for rec in recommendations:
    print(f"{rec.item_id}: {rec.score:.3f}")
```

### Advanced Usage with Custom Utility Functions

```python
from src.models.multi_criteria import UtilityBasedRecommender

# Custom utility functions
utility_functions = {
    'price': 'exponential',      # Exponential decay for price (lower is better)
    'quality': 'linear',         # Linear for quality
    'brand': 'logarithmic'       # Logarithmic for brand
}

model = UtilityBasedRecommender(
    name="CustomUtility",
    utility_functions=utility_functions
)
model.fit(dataset)
```

### Evaluation

```python
from src.evaluation.metrics import MultiCriteriaEvaluator

# Train-test split
train_dataset, test_dataset = dataset.train_test_split(test_size=0.2)

# Generate recommendations for all test users
recommendations = {}
for user_id in test_dataset.interactions_df['user_id'].unique():
    recommendations[user_id] = model.recommend(user_id, train_dataset, top_k=10)

# Evaluate
evaluator = MultiCriteriaEvaluator(k_values=[5, 10, 20])
results = evaluator.evaluate("MyModel", recommendations, test_dataset, train_dataset)

print(f"Precision@10: {results.precision_at_k[10]:.3f}")
print(f"NDCG@10: {results.ndcg_at_k[10]:.3f}")
```

## Command Line Interface

### Training Script

```bash
# Basic usage
python scripts/train.py

# Custom parameters
python scripts/train.py \
    --n-users 2000 \
    --n-items 1000 \
    --n-interactions 20000 \
    --test-size 0.3 \
    --top-k 15 \
    --seed 123
```

### Available Parameters

- `--n-users`: Number of users to generate (default: 1000)
- `--n-items`: Number of items to generate (default: 500)
- `--n-interactions`: Number of interactions to generate (default: 10000)
- `--test-size`: Fraction of data for testing (default: 0.2)
- `--top-k`: Number of recommendations to generate (default: 10)
- `--seed`: Random seed for reproducibility (default: 42)
- `--criteria`: Custom criteria names (default: price, quality, brand, convenience)

## Evaluation Metrics

### Ranking Metrics
- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **NDCG@K**: Normalized Discounted Cumulative Gain

### Diversity Metrics
- **Coverage**: Fraction of catalog items that are recommended
- **Diversity**: Intra-list diversity based on cosine similarity
- **Novelty**: Average novelty of recommended items

## Interactive Demo Features

The Streamlit demo provides:

1. **User Selection**: Choose any user and view their preference weights
2. **Model Comparison**: Switch between different recommendation algorithms
3. **Recommendation Visualization**: See top-K recommendations with explanations
4. **Criteria Analysis**: Radar charts showing user weights vs item features
5. **Item Similarity**: Find similar items based on criteria similarity
6. **Dataset Statistics**: Overview of the dataset characteristics

## Development

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_multi_criteria.py
```

### Code Quality

```bash
# Format code
black src/ scripts/ tests/

# Lint code
ruff check src/ scripts/ tests/

# Type checking
mypy src/
```

### Pre-commit Hooks

```bash
# Install pre-commit
pip install pre-commit

# Install hooks
pre-commit install

# Run on all files
pre-commit run --all-files
```

## Configuration

### Model Configuration

Create custom configurations in `configs/`:

```yaml
# configs/model_config.yaml
models:
  weighted_sum:
    name: "WeightedSum"
    class: "WeightedSumRecommender"
  
  topsis:
    name: "TOPSIS"
    class: "TOPSISRecommender"
  
  utility_based:
    name: "UtilityBased"
    class: "UtilityBasedRecommender"
    utility_functions:
      price: "exponential"
      quality: "linear"
      brand: "logarithmic"

evaluation:
  k_values: [5, 10, 20]
  metrics: ["precision", "recall", "ndcg", "coverage", "diversity", "novelty"]
```

## Extending the System

### Adding New Algorithms

1. Create a new class inheriting from `BaseMultiCriteriaRecommender`
2. Implement `fit()` and `recommend()` methods
3. Add to the model registry in `train.py`

```python
class MyCustomRecommender(BaseMultiCriteriaRecommender):
    def __init__(self, name: str = "MyCustom"):
        super().__init__(name)
    
    def fit(self, dataset: MultiCriteriaDataset) -> None:
        # Implementation here
        pass
    
    def recommend(self, user_id: str, dataset: MultiCriteriaDataset, 
                  top_k: int = 10, exclude_seen: bool = True) -> List[Recommendation]:
        # Implementation here
        pass
```

### Adding New Metrics

1. Add method to `MultiCriteriaEvaluator` class
2. Update `EvaluationResult` dataclass if needed
3. Include in `evaluate()` method

## Performance Considerations

- **Scalability**: The system handles datasets with thousands of users and items efficiently
- **Memory Usage**: Models are lightweight and don't require significant memory
- **Speed**: Recommendations are generated in real-time for interactive demos
- **Parallelization**: Evaluation can be parallelized across users for faster processing

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure `src/` is in Python path
2. **Data Not Found**: Run `train.py` first to generate synthetic data
3. **Memory Issues**: Reduce dataset size for testing
4. **Model Errors**: Check that models are fitted before making recommendations

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this system in your research, please cite:

```bibtex
@software{multi_criteria_recommendation_system,
  title={Multi-Criteria Recommendation System},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Multi-Criteria-Recommendation-System}
}
```

## Acknowledgments

- Multi-criteria decision making algorithms from PyMCDM library
- Streamlit for the interactive demo interface
- Pandas and NumPy for data manipulation
- Plotly for interactive visualizations
# Multi-Criteria-Recommendation-System
