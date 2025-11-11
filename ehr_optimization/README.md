# EHR Note Extraction Optimization

## Overview

Framework for optimizing LLM calls on Electronic Health Record notes to minimize cost while maximizing impairment detection accuracy for life insurance underwriting.

## Problem Statement

Given 100s of EHR notes per applicant:
- **Goal**: Identify presence of 14 impairment categories with minimal LLM cost
- **Budget**: < $1 per applicant
- **Stopping Criteria**: Severe impairment found OR all 14 categories resolved
- **Training Data**: 1000s of examples with ground truth labels

## Approach

### Phase 1: Supervised Note Ranking
1. Train lightweight multi-label classifier on cheap features
2. Rank notes by impairment probability
3. Send top-ranked notes to LLM sequentially
4. Stop when criteria met

### Phase 2: Active Learning
1. Select notes based on uncertainty/information gain
2. Update beliefs after each LLM call
3. Dynamic stopping based on confidence

## Project Structure

```
ehr_optimization/
├── config.py                 # Configuration, pricing, impairment definitions
├── schema.py                 # Data models (Note, Features, Labels)
├── feature_engineering.py    # Extract features from notes
├── models.py                 # Multi-label classifier training
├── selection_strategies.py   # Note selection logic
├── cost_tracker.py          # LLM cost calculation
├── evaluator.py             # Metrics (precision, recall, cost)
├── simulator.py             # Run experiments on training data
└── example_usage.py         # Demo script
```

## Quick Start

```python
from ehr_optimization import OptimizationPipeline

# Load training data
pipeline = OptimizationPipeline()
pipeline.train(notes_df, labels_df)

# Optimize note selection for new applicant
results = pipeline.optimize_applicant(applicant_notes)
print(f"Cost: ${results.total_cost:.2f}")
print(f"Impairments found: {results.impairments}")
```

## Evaluation Metrics

- **Cost Efficiency**: Avg # LLM calls, total cost per applicant
- **Accuracy**: Precision, recall, F1 per impairment category
- **Business**: % correct underwriting decisions

## Configuration

See `config.py` for:
- LLM pricing (GPT-4, Claude, etc.)
- Impairment category definitions
- Stopping criteria thresholds
- Feature engineering parameters
