"""
Feature engineering for EHR notes.
"""
import re
from typing import List, Dict
from datetime import datetime, timedelta
from .schema import Note, NoteFeatures, EHRSection
from .config import MEDICAL_TERM_PATTERNS, HIGH_RISK_SPECIALISTS


class FeatureEngineer:
    """Extract features from EHR notes for ML model."""

    def __init__(self, lookback_years: int = 10):
        """
        Initialize feature engineer.

        Args:
            lookback_years: Only consider notes within this many years as recent
        """
        self.lookback_years = lookback_years
        self.patterns = self._compile_patterns()

    def _compile_patterns(self) -> Dict[str, re.Pattern]:
        """Compile regex patterns for efficient matching."""
        compiled = {}
        for category, patterns in MEDICAL_TERM_PATTERNS.items():
            # Combine all patterns for a category with OR
            combined_pattern = '|'.join(patterns)
            compiled[category] = re.compile(combined_pattern, re.IGNORECASE)
        return compiled

    def extract_features(self, note: Note) -> NoteFeatures:
        """
        Extract features from a single note.

        Args:
            note: Note object to extract features from

        Returns:
            NoteFeatures object with engineered features
        """
        features = NoteFeatures(
            note_id=note.note_id,
            section=note.section,
            length=note.length,
            specialist_type=note.specialist_type
        )

        # Extract regex-based term counts
        content_lower = note.content.lower()
        features.cardiovascular_terms = len(self.patterns['cardiovascular'].findall(content_lower))
        features.diabetes_terms = len(self.patterns['diabetes'].findall(content_lower))
        features.cancer_terms = len(self.patterns['cancer'].findall(content_lower))
        features.respiratory_terms = len(self.patterns['respiratory'].findall(content_lower))
        features.neurological_terms = len(self.patterns['neurological'].findall(content_lower))
        features.psychiatric_terms = len(self.patterns['psychiatric'].findall(content_lower))

        # Count medication and procedure mentions (generic patterns)
        medication_pattern = re.compile(
            r'\b(mg|mcg|tablet|capsule|injection|IV|oral|dose|prescription|rx)\b',
            re.IGNORECASE
        )
        procedure_pattern = re.compile(
            r'\b(surgery|procedure|operation|biopsy|imaging|MRI|CT scan|X-ray|ultrasound)\b',
            re.IGNORECASE
        )
        features.medication_mentions = len(medication_pattern.findall(content_lower))
        features.procedure_mentions = len(procedure_pattern.findall(content_lower))

        # Temporal features
        if note.date:
            try:
                note_date = datetime.fromisoformat(note.date)
                today = datetime.now()
                days_diff = (today - note_date).days
                features.days_since_note = days_diff
                features.is_recent = days_diff <= (self.lookback_years * 365)
            except (ValueError, TypeError):
                features.is_recent = True  # Assume recent if can't parse

        # Section-specific features
        features.is_referral = note.section == EHRSection.REASON_FOR_REFERRAL
        features.is_discharge = note.section == EHRSection.DISCHARGE_SUMMARY
        features.is_consultation = note.section == EHRSection.CONSULTATION

        # Composite scores
        total_terms = sum([
            features.cardiovascular_terms,
            features.diabetes_terms,
            features.cancer_terms,
            features.respiratory_terms,
            features.neurological_terms,
            features.psychiatric_terms,
            features.medication_mentions,
            features.procedure_mentions
        ])
        features.medical_term_density = total_terms / max(note.length, 1)

        return features

    def extract_batch(self, notes: List[Note]) -> List[NoteFeatures]:
        """
        Extract features from multiple notes.

        Args:
            notes: List of Note objects

        Returns:
            List of NoteFeatures objects
        """
        return [self.extract_features(note) for note in notes]

    def get_specialist_risk_score(self, specialist_type: str) -> float:
        """
        Get risk score for specialist type (0-1 scale).

        Args:
            specialist_type: Specialist name (e.g., "Cardiologist")

        Returns:
            Risk score between 0 and 1
        """
        if not specialist_type:
            return 0.0

        # Check if specialist is in high-risk list
        if specialist_type in HIGH_RISK_SPECIALISTS:
            # Number of impairment categories associated with specialist
            num_categories = len(HIGH_RISK_SPECIALISTS[specialist_type])
            return min(num_categories / 3.0, 1.0)  # Normalize

        return 0.1  # Low risk for unknown specialists

    def get_section_priority_score(self, section: EHRSection) -> float:
        """
        Get priority score for note section type.

        Args:
            section: EHR section enum

        Returns:
            Priority score between 0 and 1
        """
        from config import SECTION_PRIORITY
        return SECTION_PRIORITY.get(section.value, 0.1)

    def create_feature_matrix(self, features_list: List[NoteFeatures]) -> List[Dict]:
        """
        Convert list of NoteFeatures to feature matrix for ML model.

        Args:
            features_list: List of NoteFeatures objects

        Returns:
            List of feature dictionaries suitable for ML
        """
        return [features.to_dict() for features in features_list]


# Utility functions for feature analysis

def get_top_features_for_category(features_list: List[NoteFeatures],
                                   category: str,
                                   top_n: int = 10) -> List[str]:
    """
    Identify which notes have highest signal for a specific impairment category.

    Args:
        features_list: List of extracted features
        category: Impairment category name
        top_n: Number of top notes to return

    Returns:
        List of note IDs with highest feature values for category
    """
    category_attr = f"{category}_terms"

    # Sort notes by category-specific term count
    sorted_features = sorted(
        features_list,
        key=lambda f: getattr(f, category_attr, 0),
        reverse=True
    )

    return [f.note_id for f in sorted_features[:top_n]]


def get_feature_statistics(features_list: List[NoteFeatures]) -> Dict:
    """
    Calculate summary statistics for features across all notes.

    Args:
        features_list: List of extracted features

    Returns:
        Dictionary with feature statistics
    """
    if not features_list:
        return {}

    total_notes = len(features_list)

    return {
        'total_notes': total_notes,
        'avg_length': sum(f.length for f in features_list) / total_notes,
        'avg_medical_term_density': sum(f.medical_term_density for f in features_list) / total_notes,
        'num_referrals': sum(1 for f in features_list if f.is_referral),
        'num_discharges': sum(1 for f in features_list if f.is_discharge),
        'num_consultations': sum(1 for f in features_list if f.is_consultation),
        'recent_notes': sum(1 for f in features_list if f.is_recent),
        'avg_cardiovascular_terms': sum(f.cardiovascular_terms for f in features_list) / total_notes,
        'avg_diabetes_terms': sum(f.diabetes_terms for f in features_list) / total_notes,
        'avg_cancer_terms': sum(f.cancer_terms for f in features_list) / total_notes
    }


# Example usage
if __name__ == "__main__":
    # Example note
    example_note = Note(
        note_id="note_001",
        applicant_id="app_123",
        section=EHRSection.DISCHARGE_SUMMARY,
        content="""
        Patient presented with chest pain and shortness of breath.
        Diagnosed with myocardial infarction. Cardiac catheterization performed.
        Started on aspirin, metoprolol, and atorvastatin.
        Patient has history of hypertension and diabetes type 2.
        A1C was 8.2%. Patient counseled on diet and exercise.
        Follow up with cardiologist in 2 weeks.
        """,
        length=300,
        date="2024-01-15",
        specialist_type="Cardiologist"
    )

    # Extract features
    engineer = FeatureEngineer()
    features = engineer.extract_features(example_note)

    print("=== Extracted Features ===")
    print(f"Note ID: {features.note_id}")
    print(f"Section: {features.section.value}")
    print(f"Length: {features.length}")
    print(f"Specialist: {features.specialist_type}")
    print(f"\nTerm Counts:")
    print(f"  Cardiovascular: {features.cardiovascular_terms}")
    print(f"  Diabetes: {features.diabetes_terms}")
    print(f"  Medication mentions: {features.medication_mentions}")
    print(f"  Procedure mentions: {features.procedure_mentions}")
    print(f"\nComposite Features:")
    print(f"  Medical term density: {features.medical_term_density:.4f}")
    print(f"  Is recent: {features.is_recent}")
    print(f"  Is discharge: {features.is_discharge}")
    print(f"\nRisk Scores:")
    print(f"  Specialist risk: {engineer.get_specialist_risk_score(features.specialist_type):.2f}")
    print(f"  Section priority: {engineer.get_section_priority_score(features.section):.2f}")
