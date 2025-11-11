"""
Configuration for LLM pricing, thresholds, and optimization parameters.
"""
from dataclasses import dataclass
from typing import Dict
from enum import Enum


class LLMProvider(Enum):
    """Supported LLM providers for extraction."""
    GPT4_TURBO = "gpt-4-turbo-preview"
    GPT4O = "gpt-4o"
    GPT4O_MINI = "gpt-4o-mini"
    CLAUDE_OPUS = "claude-opus-3"
    CLAUDE_SONNET = "claude-sonnet-3.5"
    CLAUDE_HAIKU = "claude-haiku-3"
    GEMINI_PRO = "gemini-pro-1.5"


@dataclass
class ModelPricing:
    """Pricing per 1M tokens (as of 2025)."""
    model: LLMProvider
    input_cost_per_1m: float  # USD per 1M input tokens
    output_cost_per_1m: float  # USD per 1M output tokens

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate total cost for a request."""
        input_cost = (input_tokens / 1_000_000) * self.input_cost_per_1m
        output_cost = (output_tokens / 1_000_000) * self.output_cost_per_1m
        return input_cost + output_cost


# Pricing data (update as needed)
MODEL_PRICING = {
    LLMProvider.GPT4_TURBO: ModelPricing(
        model=LLMProvider.GPT4_TURBO,
        input_cost_per_1m=10.00,
        output_cost_per_1m=30.00
    ),
    LLMProvider.GPT4O: ModelPricing(
        model=LLMProvider.GPT4O,
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00
    ),
    LLMProvider.GPT4O_MINI: ModelPricing(
        model=LLMProvider.GPT4O_MINI,
        input_cost_per_1m=0.150,
        output_cost_per_1m=0.600
    ),
    LLMProvider.CLAUDE_OPUS: ModelPricing(
        model=LLMProvider.CLAUDE_OPUS,
        input_cost_per_1m=15.00,
        output_cost_per_1m=75.00
    ),
    LLMProvider.CLAUDE_SONNET: ModelPricing(
        model=LLMProvider.CLAUDE_SONNET,
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00
    ),
    LLMProvider.CLAUDE_HAIKU: ModelPricing(
        model=LLMProvider.CLAUDE_HAIKU,
        input_cost_per_1m=0.25,
        output_cost_per_1m=1.25
    ),
    LLMProvider.GEMINI_PRO: ModelPricing(
        model=LLMProvider.GEMINI_PRO,
        input_cost_per_1m=1.25,
        output_cost_per_1m=5.00
    )
}


@dataclass
class OptimizationConfig:
    """Configuration for the optimization framework."""

    # Cost constraints
    max_cost_per_applicant: float = 1.00  # USD
    target_model: LLMProvider = LLMProvider.GPT4O_MINI  # Balance of cost/quality

    # Stopping criteria
    min_confidence_threshold: float = 0.90  # Stop when all categories > this confidence
    severe_impairment_stops: bool = True  # Stop immediately on severe impairment
    max_notes_per_applicant: int = 20  # Hard limit on notes examined

    # Feature engineering
    lookback_years: int = 10  # Only consider impairments in last 10 years
    medical_term_regex_path: str = "medical_terms.json"  # Path to regex patterns

    # Model training
    classifier_type: str = "xgboost"  # "xgboost", "random_forest", "logistic"
    n_estimators: int = 100
    max_depth: int = 6
    learning_rate: float = 0.1

    # Selection strategy
    strategy: str = "greedy"  # "greedy", "uncertainty", "evi"
    uncertainty_method: str = "entropy"  # "entropy", "margin", "least_confident"

    # Evaluation
    cross_validation_folds: int = 5
    test_split_ratio: float = 0.2
    random_seed: int = 42


# Medical term regex patterns for feature engineering
MEDICAL_TERM_PATTERNS = {
    'cardiovascular': [
        r'\b(heart attack|myocardial infarction|MI|coronary|angina|CHF|heart failure|arrhythmia|'
        r'atrial fibrillation|afib|cardiomyopathy|hypertension|HTN|cardiac)\b'
    ],
    'diabetes': [
        r'\b(diabetes|diabetic|DM|type 1|type 2|T1DM|T2DM|insulin|hyperglycemia|hypoglycemia|'
        r'A1C|hemoglobin A1c|glucose|metformin)\b'
    ],
    'cancer': [
        r'\b(cancer|carcinoma|malignancy|tumor|neoplasm|oncology|chemotherapy|radiation|'
        r'metastasis|lymphoma|leukemia|melanoma|biopsy)\b'
    ],
    'respiratory': [
        r'\b(asthma|COPD|emphysema|bronchitis|pneumonia|pulmonary|respiratory|dyspnea|'
        r'shortness of breath|SOB|oxygen|inhaler|nebulizer)\b'
    ],
    'neurological': [
        r'\b(stroke|CVA|TIA|seizure|epilepsy|multiple sclerosis|MS|Parkinson|dementia|'
        r'Alzheimer|neuropathy|migraine|headache)\b'
    ],
    'psychiatric': [
        r'\b(depression|anxiety|bipolar|schizophrenia|psychosis|PTSD|panic|OCD|'
        r'psychiatric|mental health|suicide|antidepressant)\b'
    ],
    'renal': [
        r'\b(kidney|renal|CKD|chronic kidney disease|dialysis|creatinine|GFR|'
        r'nephropathy|proteinuria|uremia)\b'
    ],
    'hepatic': [
        r'\b(liver|hepatic|cirrhosis|hepatitis|jaundice|ALT|AST|bilirubin|'
        r'hepatocellular|fatty liver)\b'
    ],
    'musculoskeletal': [
        r'\b(arthritis|osteoarthritis|rheumatoid|back pain|joint|fracture|'
        r'osteoporosis|spinal|orthopedic)\b'
    ],
    'gastrointestinal': [
        r'\b(GI|gastrointestinal|Crohn|colitis|IBD|IBS|GERD|ulcer|reflux|'
        r'abdominal pain|diarrhea|constipation)\b'
    ],
    'endocrine': [
        r'\b(thyroid|hypothyroid|hyperthyroid|TSH|adrenal|pituitary|hormone|'
        r'endocrine|goiter)\b'
    ],
    'hematological': [
        r'\b(anemia|hemoglobin|thrombocytopenia|platelet|coagulation|bleeding|'
        r'clotting|hematology|blood disorder)\b'
    ],
    'infectious': [
        r'\b(HIV|AIDS|hepatitis|tuberculosis|TB|infection|sepsis|abscess|'
        r'viral|bacterial|antibiotic)\b'
    ]
}


# Specialist types that indicate high-value referrals
HIGH_RISK_SPECIALISTS = {
    'Cardiologist': ['cardiovascular'],
    'Oncologist': ['cancer'],
    'Endocrinologist': ['diabetes', 'endocrine'],
    'Nephrologist': ['renal'],
    'Pulmonologist': ['respiratory'],
    'Neurologist': ['neurological'],
    'Psychiatrist': ['psychiatric'],
    'Gastroenterologist': ['gastrointestinal'],
    'Rheumatologist': ['musculoskeletal'],
    'Hepatologist': ['hepatic'],
    'Hematologist': ['hematological'],
    'Infectious Disease': ['infectious']
}


# Section priority weights (based on typical impairment yield)
SECTION_PRIORITY = {
    'discharge_summary': 1.0,      # Highest - comprehensive
    'assessment_plan': 0.9,         # High - diagnostic conclusions
    'reason_for_referral': 0.85,   # High - specific concerns
    'consultation': 0.8,            # High - specialist opinions
    'past_medical_history': 0.75,  # High - known conditions
    'medications': 0.7,             # Medium-high - indicates active treatment
    'procedures': 0.65,             # Medium-high - significant interventions
    'labs_imaging': 0.6,            # Medium - objective findings
    'history_present_illness': 0.55, # Medium - current issues
    'physical_exam': 0.5,           # Medium - examination findings
    'review_of_systems': 0.4,       # Medium-low - symptoms
    'chief_complaint': 0.35,        # Medium-low - presenting issue
    'social_history': 0.3,          # Low - risk factors
    'family_history': 0.25,         # Low - genetic risk
    'allergies': 0.2,               # Low - limited info
    'progress_note': 0.15,          # Low - routine updates
    'other': 0.1                    # Lowest - unknown
}


def get_estimated_tokens(text: str) -> int:
    """
    Rough token estimation (more accurate with tiktoken in production).
    Rule of thumb: ~4 characters per token for English text.
    """
    return len(text) // 4


def get_extraction_prompt_tokens() -> int:
    """
    Estimated tokens for the standard extraction prompt + schema.
    Includes system prompt, instructions, and JSON schema for 14 categories.
    """
    return 800  # Conservative estimate


def estimate_llm_cost(note_length: int, model: LLMProvider = LLMProvider.GPT4O_MINI) -> float:
    """
    Estimate cost to send a single note to LLM.

    Args:
        note_length: Character length of note
        model: LLM model to use

    Returns:
        Estimated cost in USD
    """
    pricing = MODEL_PRICING[model]

    # Input: prompt + note content
    # Convert note_length to tokens (rule of thumb: 4 chars per token)
    note_tokens = note_length // 4
    input_tokens = get_extraction_prompt_tokens() + note_tokens

    # Output: JSON response with 14 binary values + confidence scores
    # Roughly 200-300 tokens for structured output
    output_tokens = 250

    return pricing.calculate_cost(input_tokens, output_tokens)


def get_budget_allocation(total_budget: float, avg_note_length: int,
                          model: LLMProvider = LLMProvider.GPT4O_MINI) -> Dict:
    """
    Calculate how many notes can be examined within budget.

    Args:
        total_budget: Total USD budget per applicant
        avg_note_length: Average note length in characters
        model: LLM model to use

    Returns:
        Dictionary with budget analysis
    """
    cost_per_note = estimate_llm_cost(avg_note_length, model)
    max_notes = int(total_budget / cost_per_note)

    return {
        'total_budget': total_budget,
        'cost_per_note': cost_per_note,
        'max_notes': max_notes,
        'model': model.value,
        'avg_note_length': avg_note_length
    }


# Example usage
if __name__ == "__main__":
    # Example: How many notes can we examine with $1 budget?
    print("=== Budget Analysis ===")
    for model in [LLMProvider.GPT4O_MINI, LLMProvider.GPT4O, LLMProvider.CLAUDE_HAIKU]:
        analysis = get_budget_allocation(1.00, avg_note_length=2000, model=model)
        print(f"\n{model.value}:")
        print(f"  Cost per note: ${analysis['cost_per_note']:.4f}")
        print(f"  Max notes in $1 budget: {analysis['max_notes']}")
