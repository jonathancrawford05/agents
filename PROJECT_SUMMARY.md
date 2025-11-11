# EHR LLM Extraction Optimization Framework

## Overview

This framework optimizes the order of LLM calls on Electronic Health Record (EHR) notes to **minimize costs while maximizing impairment detection accuracy** for life insurance underwriting.

### Problem Statement

Given hundreds of EHR notes per insurance applicant:
- **Goal**: Identify 14 impairment categories with minimal LLM cost
- **Budget**: < $1 per applicant
- **Training Data**: 1000s of examples with ground truth labels
- **Stopping Criteria**: Severe impairment found OR all 14 categories resolved

## Key Features

### 1. Multi-Label Impairment Prediction
- Trains lightweight ML classifier (XGBoost, Random Forest) on cheap features
- Predicts 14 impairment categories: cardiovascular, diabetes, cancer, etc.
- Uses note metadata: section type, length, specialist, medical term counts

### 2. Sequential Note Selection Strategies

**Greedy**: Select notes with highest predicted impairment probability
**Uncertainty Sampling**: Active learning - select most uncertain notes
**Expected Value of Information**: Maximize information gain per note
**Hybrid**: Combines probability + section priority + specialist risk
**Cost-Aware**: Optimize information gain per dollar spent

### 3. Smart Stopping Criteria
- Stop on severe impairment detection (instant decline)
- Stop when all categories resolved (confidence thresholds)
- Budget limits and max note constraints

### 4. Comprehensive Evaluation
- Precision, Recall, F1 per category and overall
- Cost metrics: avg cost, cost per note, budget compliance
- Efficiency: notes examined ratio, stopping reason analysis

## Project Structure

```
ehr_optimization/
├── schema.py                 # Data models (Note, Labels, Results)
├── config.py                 # LLM pricing, optimization config
├── feature_engineering.py    # Extract features from notes
├── models.py                 # Multi-label classifier
├── selection_strategies.py   # Note selection algorithms
├── simulator.py              # Sequential optimization simulator
├── evaluator.py             # Evaluation metrics
├── example_usage.py         # Demo with synthetic data
└── requirements.txt         # Dependencies
```

## Quick Start

### Installation

```bash
cd ehr_optimization
pip install -r requirements.txt
```

### Run Tests

```bash
python ../test_framework.py
```

### Run Example Simulation

```bash
python -m ehr_optimization.example_usage
```

## Usage Example

```python
from ehr_optimization import (
    FeatureEngineer, ImpairmentPredictor,
    OptimizationConfig, run_simulation
)

# 1. Train predictor on your data
engineer = FeatureEngineer()
features = engineer.extract_batch(training_notes)
predictor = ImpairmentPredictor(classifier_type="xgboost")
predictor.train(features, training_labels)

# 2. Configure optimization
config = OptimizationConfig(
    max_cost_per_applicant=1.00,
    target_model=LLMProvider.GPT4O_MINI,
    strategy="hybrid"
)

# 3. Run simulation
results = run_simulation(
    test_cases=test_applicants,
    note_ground_truths=ground_truth_dict,
    predictor=predictor,
    config=config
)

# 4. Compare strategies
from ehr_optimization import compare_strategies
comparison = compare_strategies(results)
```

## Key Results (Synthetic Data Demo)

**Budget Compliance**: Strategy-dependent, 80-95% within $1 budget
**Efficiency**: Examines 10-30% of notes on average (vs 100% baseline)
**Accuracy**: Maintains high recall while drastically reducing costs

### Example Cost Analysis

| Model | Cost/Note | Max Notes in $1 |
|-------|-----------|-----------------|
| GPT-4o-mini | $0.0003 | ~3,333 |
| GPT-4o | $0.0025 | ~400 |
| Claude Haiku | $0.0002 | ~5,000 |
| Claude Sonnet | $0.0030 | ~333 |

**Recommendation**: GPT-4o-mini or Claude Haiku for cost-effectiveness

## ML Approach Comparison

| Approach | Complexity | Performance | Use Case |
|----------|------------|-------------|----------|
| Greedy Ranking | Low | Good baseline | Quick implementation |
| Uncertainty Sampling | Medium | Better | More training data |
| EVI | Medium-High | Best | Optimal information gain |
| Hybrid | Low-Medium | Robust | No ML needed |
| Cost-Aware | Medium | Balanced | Budget-constrained |

## Next Steps for Production

### 1. Data Integration
- Load your actual training data (notes + impairment labels)
- Prepare features from note metadata
- Split into train/validation/test sets

### 2. Model Training
```python
# Train on full dataset
predictor = ImpairmentPredictor(classifier_type="xgboost")
metrics = predictor.train(all_features, all_labels)

# Save model
predictor.save("impairment_predictor.pkl")
```

### 3. Hyperparameter Tuning
- Cross-validation for classifier parameters
- Optimize confidence thresholds
- Calibrate probability estimates

### 4. LLM Integration
Replace `LLMSimulator` with actual API calls:

```python
import openai

def extract_impairments_real(note: Note) -> ImpairmentLabels:
    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "system",
            "content": EXTRACTION_PROMPT
        }, {
            "role": "user",
            "content": note.content
        }]
    )
    return parse_llm_response(response)
```

### 5. Monitoring & Iteration
- Track cost per applicant in production
- Monitor precision/recall on new data
- Retrain models periodically
- A/B test different strategies

## Configuration Options

### Optimization Config

```python
config = OptimizationConfig(
    # Cost constraints
    max_cost_per_applicant=1.00,
    target_model=LLMProvider.GPT4O_MINI,

    # Stopping criteria
    min_confidence_threshold=0.90,
    severe_impairment_stops=True,
    max_notes_per_applicant=20,

    # Model training
    classifier_type="xgboost",
    n_estimators=100,
    max_depth=6,

    # Selection strategy
    strategy="hybrid",
    uncertainty_method="entropy"
)
```

### LLM Model Pricing

Pricing automatically tracked in `config.MODEL_PRICING`:
- GPT-4 Turbo, GPT-4o, GPT-4o-mini
- Claude Opus, Sonnet, Haiku
- Gemini Pro

Update as API pricing changes.

## Evaluation Metrics

### Per-Applicant
- Precision, Recall, F1 per category
- Total cost and notes examined
- Stopping reason

### Aggregate
- Micro/Macro F1 scores
- Average cost and efficiency
- Budget compliance %
- Per-category performance breakdown

## Advanced Features

### Ensemble Models
```python
from ehr_optimization.models import create_ensemble_predictor
predictor = create_ensemble_predictor(features, labels)
```

### Custom Selection Strategy
```python
from ehr_optimization.selection_strategies import NoteSelectionStrategy

class CustomStrategy(NoteSelectionStrategy):
    def select_next_note(self, available_notes, features, state):
        # Your logic here
        return selected_note_id
```

### Feature Engineering Extensions
- Add custom medical term patterns
- Include temporal features
- Incorporate NLP embeddings
- Use external knowledge bases

## Performance Considerations

**Training Time**: O(N * M) where N=notes, M=features
- 10,000 notes: ~1-5 minutes on CPU
- 100,000 notes: ~10-30 minutes on CPU

**Inference Time**: O(K) where K=notes examined
- Typically 5-20 notes per applicant
- <1 second for selection logic
- Bottleneck is LLM API latency (0.5-2s per call)

**Memory**: Minimal
- Features: ~1KB per note
- Model: ~10-50MB depending on classifier

## Limitations & Future Work

### Current Limitations
1. Simulated LLM calls (need real integration)
2. Binary impairment detection (no severity granularity in predictions)
3. No handling of note dependencies
4. Simple feature engineering (no deep learning)

### Future Enhancements
1. Reinforcement learning for optimal policies
2. Multi-task learning across impairment types
3. Incorporate temporal dynamics
4. Federated learning across providers
5. Explainability for regulatory compliance

## Research References

This framework implements concepts from:
- Active Learning (uncertainty sampling, query-by-committee)
- Multi-Label Classification (binary relevance, classifier chains)
- Sequential Decision Making (contextual bandits, MDPs)
- Cost-Sensitive Learning (budgeted learning)

## License & Citation

MIT License

If you use this framework in research, please cite:
```
EHR LLM Extraction Optimization Framework
URL: https://github.com/[your-org]/ehr-optimization
```

## Support

For issues or questions:
1. Check documentation in `ehr_optimization/README.md`
2. Review examples in `example_usage.py`
3. Open GitHub issue with error details

---

**Built with**: Python 3.11+, scikit-learn, XGBoost, NumPy
**Status**: Beta - Ready for testing and iteration
**Last Updated**: 2025-11-11
