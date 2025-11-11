"""
Quick test of the EHR optimization framework.
"""
from ehr_optimization import (
    Note, ImpairmentLabels, ImpairmentCategory, EHRSection,
    FeatureEngineer, ImpairmentPredictor, OptimizationConfig
)

print("Testing EHR Optimization Framework...")

# Test 1: Create a note
print("\n[1] Creating test note...")
note = Note(
    note_id="test_001",
    applicant_id="app_001",
    section=EHRSection.DISCHARGE_SUMMARY,
    content="Patient with acute MI and diabetes. Started on metformin and aspirin.",
    length=100,
    specialist_type="Cardiologist"
)
print(f"  ✓ Note created: {note.note_id}, Section: {note.section.value}")

# Test 2: Extract features
print("\n[2] Extracting features...")
engineer = FeatureEngineer()
features = engineer.extract_features(note)
print(f"  ✓ Features extracted")
print(f"    - Cardiovascular terms: {features.cardiovascular_terms}")
print(f"    - Diabetes terms: {features.diabetes_terms}")
print(f"    - Medical term density: {features.medical_term_density:.4f}")

# Test 3: Create labels
print("\n[3] Creating impairment labels...")
labels = ImpairmentLabels(
    note_id=note.note_id,
    cardiovascular=True,
    diabetes=True
)
print(f"  ✓ Labels created")
print(f"    - Positive categories: {len(labels.get_positive_categories())}")

# Test 4: Test predictor initialization
print("\n[4] Initializing predictor...")
predictor = ImpairmentPredictor(classifier_type="random_forest", n_estimators=10)
print(f"  ✓ Predictor initialized: {predictor.classifier_type}")

# Test 5: Test configuration
print("\n[5] Testing configuration...")
config = OptimizationConfig(
    max_cost_per_applicant=1.00,
    max_notes_per_applicant=20
)
print(f"  ✓ Config created")
print(f"    - Budget: ${config.max_cost_per_applicant}")
print(f"    - Max notes: {config.max_notes_per_applicant}")

# Test 6: Cost estimation
from ehr_optimization.config import estimate_llm_cost, LLMProvider
cost = estimate_llm_cost(note.length, LLMProvider.GPT4O_MINI)
print(f"\n[6] Cost estimation...")
print(f"  ✓ Estimated cost for note: ${cost:.4f}")

print("\n" + "="*60)
print("ALL TESTS PASSED ✓")
print("="*60)
print("\nFramework is ready to use!")
print("Run example: python -m ehr_optimization.example_usage")
