"""
EHR Note Extraction Optimization Framework

Optimizes LLM call order for electronic health record notes to minimize cost
while maximizing impairment detection accuracy for life insurance underwriting.
"""

from .schema import (
    Note,
    NoteFeatures,
    ImpairmentLabels,
    ImpairmentCategory,
    SeverityLevel,
    EHRSection,
    ApplicantCase,
    LLMExtractionResult,
    OptimizationResult
)

from .config import (
    OptimizationConfig,
    LLMProvider,
    MODEL_PRICING,
    estimate_llm_cost,
    get_budget_allocation
)

from .feature_engineering import FeatureEngineer

from .models import ImpairmentPredictor

from .selection_strategies import (
    create_strategy,
    GreedyMaxProbabilityStrategy,
    UncertaintySamplingStrategy,
    ExpectedValueOfInformationStrategy,
    HybridPriorityStrategy,
    CostAwareStrategy
)

from .simulator import (
    SequentialOptimizer,
    LLMSimulator,
    run_simulation,
    SimulationResults
)

from .evaluator import (
    Evaluator,
    AggregateMetrics,
    compare_strategies
)

__version__ = "0.1.0"
__all__ = [
    # Schema
    'Note',
    'NoteFeatures',
    'ImpairmentLabels',
    'ImpairmentCategory',
    'SeverityLevel',
    'EHRSection',
    'ApplicantCase',
    'LLMExtractionResult',
    'OptimizationResult',

    # Config
    'OptimizationConfig',
    'LLMProvider',
    'MODEL_PRICING',
    'estimate_llm_cost',
    'get_budget_allocation',

    # Feature engineering
    'FeatureEngineer',

    # Models
    'ImpairmentPredictor',

    # Selection strategies
    'create_strategy',
    'GreedyMaxProbabilityStrategy',
    'UncertaintySamplingStrategy',
    'ExpectedValueOfInformationStrategy',
    'HybridPriorityStrategy',
    'CostAwareStrategy',

    # Simulator
    'SequentialOptimizer',
    'LLMSimulator',
    'run_simulation',
    'SimulationResults',

    # Evaluator
    'Evaluator',
    'AggregateMetrics',
    'compare_strategies',
]
