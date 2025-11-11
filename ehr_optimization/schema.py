"""
Data models and schemas for EHR note optimization.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from enum import Enum


class ImpairmentCategory(Enum):
    """14 impairment categories used in medical underwriting."""
    CARDIOVASCULAR = "cardiovascular"
    DIABETES = "diabetes"
    CANCER = "cancer"
    RESPIRATORY = "respiratory"
    NEUROLOGICAL = "neurological"
    PSYCHIATRIC = "psychiatric"
    RENAL = "renal"
    HEPATIC = "hepatic"
    MUSCULOSKELETAL = "musculoskeletal"
    GASTROINTESTINAL = "gastrointestinal"
    ENDOCRINE = "endocrine"
    HEMATOLOGICAL = "hematological"
    INFECTIOUS = "infectious"
    OTHER = "other"


class SeverityLevel(Enum):
    """Severity classification for impairments."""
    NONE = "none"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"  # Typically leads to decline


class EHRSection(Enum):
    """Common EHR note section types."""
    CHIEF_COMPLAINT = "chief_complaint"
    HISTORY_PRESENT_ILLNESS = "history_present_illness"
    PAST_MEDICAL_HISTORY = "past_medical_history"
    MEDICATIONS = "medications"
    ALLERGIES = "allergies"
    SOCIAL_HISTORY = "social_history"
    FAMILY_HISTORY = "family_history"
    REVIEW_OF_SYSTEMS = "review_of_systems"
    PHYSICAL_EXAM = "physical_exam"
    ASSESSMENT_PLAN = "assessment_plan"
    LABS_IMAGING = "labs_imaging"
    PROCEDURES = "procedures"
    DISCHARGE_SUMMARY = "discharge_summary"
    CONSULTATION = "consultation"
    REASON_FOR_REFERRAL = "reason_for_referral"
    PROGRESS_NOTE = "progress_note"
    OTHER = "other"


@dataclass
class Note:
    """Represents a single EHR note."""
    note_id: str
    applicant_id: str
    section: EHRSection
    content: str
    length: int  # Character or token count
    date: Optional[str] = None  # ISO format date
    specialist_type: Optional[str] = None  # For referrals: "Cardiologist", etc.

    # Additional metadata
    metadata: Dict[str, any] = field(default_factory=dict)

    def __post_init__(self):
        if self.length == 0 and self.content:
            self.length = len(self.content)


@dataclass
class NoteFeatures:
    """Engineered features for a note."""
    note_id: str

    # Basic features
    section: EHRSection
    length: int
    specialist_type: Optional[str] = None

    # Regex-based features (counts of medical terms)
    cardiovascular_terms: int = 0
    diabetes_terms: int = 0
    cancer_terms: int = 0
    respiratory_terms: int = 0
    neurological_terms: int = 0
    psychiatric_terms: int = 0
    medication_mentions: int = 0
    procedure_mentions: int = 0

    # Temporal features
    days_since_note: Optional[int] = None
    is_recent: bool = False  # Within last 10 years

    # Section-specific features
    is_referral: bool = False
    is_discharge: bool = False
    is_consultation: bool = False

    # Composite scores
    medical_term_density: float = 0.0  # Total terms / length

    def to_dict(self) -> Dict:
        """Convert to dictionary for ML model input."""
        return {
            'section': self.section.value,
            'length': self.length,
            'specialist_type': self.specialist_type or 'none',
            'cardiovascular_terms': self.cardiovascular_terms,
            'diabetes_terms': self.diabetes_terms,
            'cancer_terms': self.cancer_terms,
            'respiratory_terms': self.respiratory_terms,
            'neurological_terms': self.neurological_terms,
            'psychiatric_terms': self.psychiatric_terms,
            'medication_mentions': self.medication_mentions,
            'procedure_mentions': self.procedure_mentions,
            'is_recent': int(self.is_recent),
            'is_referral': int(self.is_referral),
            'is_discharge': int(self.is_discharge),
            'is_consultation': int(self.is_consultation),
            'medical_term_density': self.medical_term_density
        }


@dataclass
class ImpairmentLabels:
    """Ground truth or predicted impairment labels for a note."""
    note_id: str

    # Binary presence indicators for each category
    cardiovascular: bool = False
    diabetes: bool = False
    cancer: bool = False
    respiratory: bool = False
    neurological: bool = False
    psychiatric: bool = False
    renal: bool = False
    hepatic: bool = False
    musculoskeletal: bool = False
    gastrointestinal: bool = False
    endocrine: bool = False
    hematological: bool = False
    infectious: bool = False
    other: bool = False

    # Optional: severity per category
    severity: Dict[ImpairmentCategory, SeverityLevel] = field(default_factory=dict)

    # Confidence scores (for predictions)
    confidence: Dict[ImpairmentCategory, float] = field(default_factory=dict)

    def to_array(self) -> List[int]:
        """Convert to binary array for ML model."""
        return [
            int(self.cardiovascular),
            int(self.diabetes),
            int(self.cancer),
            int(self.respiratory),
            int(self.neurological),
            int(self.psychiatric),
            int(self.renal),
            int(self.hepatic),
            int(self.musculoskeletal),
            int(self.gastrointestinal),
            int(self.endocrine),
            int(self.hematological),
            int(self.infectious),
            int(self.other)
        ]

    @classmethod
    def from_array(cls, note_id: str, arr: List[int]) -> 'ImpairmentLabels':
        """Create from binary array."""
        return cls(
            note_id=note_id,
            cardiovascular=bool(arr[0]),
            diabetes=bool(arr[1]),
            cancer=bool(arr[2]),
            respiratory=bool(arr[3]),
            neurological=bool(arr[4]),
            psychiatric=bool(arr[5]),
            renal=bool(arr[6]),
            hepatic=bool(arr[7]),
            musculoskeletal=bool(arr[8]),
            gastrointestinal=bool(arr[9]),
            endocrine=bool(arr[10]),
            hematological=bool(arr[11]),
            infectious=bool(arr[12]),
            other=bool(arr[13])
        )

    def get_positive_categories(self) -> Set[ImpairmentCategory]:
        """Get set of impairment categories present."""
        categories = []
        if self.cardiovascular: categories.append(ImpairmentCategory.CARDIOVASCULAR)
        if self.diabetes: categories.append(ImpairmentCategory.DIABETES)
        if self.cancer: categories.append(ImpairmentCategory.CANCER)
        if self.respiratory: categories.append(ImpairmentCategory.RESPIRATORY)
        if self.neurological: categories.append(ImpairmentCategory.NEUROLOGICAL)
        if self.psychiatric: categories.append(ImpairmentCategory.PSYCHIATRIC)
        if self.renal: categories.append(ImpairmentCategory.RENAL)
        if self.hepatic: categories.append(ImpairmentCategory.HEPATIC)
        if self.musculoskeletal: categories.append(ImpairmentCategory.MUSCULOSKELETAL)
        if self.gastrointestinal: categories.append(ImpairmentCategory.GASTROINTESTINAL)
        if self.endocrine: categories.append(ImpairmentCategory.ENDOCRINE)
        if self.hematological: categories.append(ImpairmentCategory.HEMATOLOGICAL)
        if self.infectious: categories.append(ImpairmentCategory.INFECTIOUS)
        if self.other: categories.append(ImpairmentCategory.OTHER)
        return set(categories)

    def has_severe_impairment(self) -> bool:
        """Check if any impairment is marked as severe."""
        return any(
            sev == SeverityLevel.SEVERE
            for sev in self.severity.values()
        )


@dataclass
class ApplicantCase:
    """Collection of notes for a single insurance applicant."""
    applicant_id: str
    notes: List[Note]
    ground_truth: Optional[ImpairmentLabels] = None  # Applicant-level labels

    def get_note_by_id(self, note_id: str) -> Optional[Note]:
        """Retrieve specific note by ID."""
        return next((n for n in self.notes if n.note_id == note_id), None)


@dataclass
class LLMExtractionResult:
    """Result from calling expensive LLM on a note."""
    note_id: str
    predicted_labels: ImpairmentLabels
    input_tokens: int
    output_tokens: int
    cost: float
    model_name: str
    latency_seconds: float


@dataclass
class OptimizationResult:
    """Results from optimizing note selection for an applicant."""
    applicant_id: str
    notes_examined: List[str]  # Note IDs in order examined
    llm_results: List[LLMExtractionResult]
    final_labels: ImpairmentLabels  # Aggregated across all examined notes
    total_cost: float
    total_tokens: int
    stopped_early: bool
    stop_reason: str  # "severe_impairment" | "all_resolved" | "budget_exceeded"
    ground_truth: Optional[ImpairmentLabels] = None

    def get_num_notes_examined(self) -> int:
        return len(self.notes_examined)

    def get_metrics(self) -> Dict:
        """Calculate performance metrics if ground truth available."""
        if not self.ground_truth:
            return {}

        pred_array = self.final_labels.to_array()
        truth_array = self.ground_truth.to_array()

        # Per-category metrics
        true_positives = sum(p and t for p, t in zip(pred_array, truth_array))
        false_positives = sum(p and not t for p, t in zip(pred_array, truth_array))
        false_negatives = sum(not p and t for p, t in zip(pred_array, truth_array))

        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'cost': self.total_cost,
            'num_notes': self.get_num_notes_examined()
        }
