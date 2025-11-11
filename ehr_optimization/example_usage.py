"""
Example usage of the EHR optimization framework with synthetic data generation.
"""
import random
import numpy as np
from typing import List, Dict, Tuple

from .schema import (Note, ImpairmentLabels, ImpairmentCategory, SeverityLevel,
                     EHRSection, ApplicantCase)
from .config import OptimizationConfig, LLMProvider
from .feature_engineering import FeatureEngineer
from .models import ImpairmentPredictor
from .simulator import run_simulation
from .evaluator import Evaluator, compare_strategies


class SyntheticDataGenerator:
    """Generate realistic synthetic EHR data for testing."""

    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)

        # Medical content templates
        self.cardiovascular_content = [
            "Patient presented with chest pain and dyspnea. ECG shows ST elevation. Diagnosed with acute MI.",
            "History of hypertension and coronary artery disease. Previous CABG in 2015.",
            "Cardiac catheterization performed. 90% stenosis in LAD. Stent placed.",
            "Patient with CHF, NYHA class III. EF 35%. On furosemide and carvedilol."
        ]

        self.diabetes_content = [
            "Type 2 diabetes mellitus. A1C 8.5%. Started on metformin 1000mg BID.",
            "Diabetic neuropathy present. Blood glucose poorly controlled.",
            "History of DM with retinopathy. Insulin therapy initiated.",
            "Patient with T2DM, on oral hypoglycemics. Recent hyperglycemic episode."
        ]

        self.cancer_content = [
            "Diagnosed with stage II breast cancer. Underwent mastectomy and chemotherapy.",
            "Lung mass noted on CT. Biopsy confirmed adenocarcinoma.",
            "History of colon cancer, status post resection. Currently in remission.",
            "Metastatic melanoma. Treated with immunotherapy."
        ]

        self.respiratory_content = [
            "COPD with moderate obstruction. FEV1 60% predicted. On bronchodilators.",
            "Asthma exacerbation. Admitted for nebulizer treatments.",
            "Pulmonary embolism diagnosed. Anticoagulation started.",
            "History of pneumonia. Resolved with antibiotics."
        ]

        self.psychiatric_content = [
            "Major depressive disorder. On sertraline 100mg daily.",
            "Generalized anxiety disorder. Panic attacks reported.",
            "Bipolar disorder type I. Mood stabilizers prescribed.",
            "PTSD following trauma. Undergoing therapy."
        ]

        self.routine_content = [
            "Annual wellness visit. Patient reports no complaints.",
            "Routine follow-up. Vital signs stable.",
            "Health maintenance exam. Discussed diet and exercise.",
            "Progress note: Patient doing well on current medications."
        ]

    def generate_note(self, applicant_id: str, note_num: int,
                      impairments: List[ImpairmentCategory]) -> Note:
        """Generate a single synthetic note."""

        # Randomly select section type (weighted by importance)
        sections = list(EHRSection)
        section_weights = [0.15, 0.12, 0.15, 0.12, 0.03, 0.05, 0.03, 0.05,
                          0.08, 0.1, 0.05, 0.05, 0.1, 0.08, 0.08, 0.05]
        section = random.choices(sections, weights=section_weights)[0]

        # Generate content based on impairments
        content_parts = []

        if ImpairmentCategory.CARDIOVASCULAR in impairments and random.random() < 0.6:
            content_parts.append(random.choice(self.cardiovascular_content))

        if ImpairmentCategory.DIABETES in impairments and random.random() < 0.6:
            content_parts.append(random.choice(self.diabetes_content))

        if ImpairmentCategory.CANCER in impairments and random.random() < 0.6:
            content_parts.append(random.choice(self.cancer_content))

        if ImpairmentCategory.RESPIRATORY in impairments and random.random() < 0.6:
            content_parts.append(random.choice(self.respiratory_content))

        if ImpairmentCategory.PSYCHIATRIC in impairments and random.random() < 0.6:
            content_parts.append(random.choice(self.psychiatric_content))

        # Add routine content
        if not content_parts or random.random() < 0.3:
            content_parts.append(random.choice(self.routine_content))

        content = " ".join(content_parts)

        # Determine specialist type for referrals
        specialist_type = None
        if section == EHRSection.REASON_FOR_REFERRAL or section == EHRSection.CONSULTATION:
            specialists = {
                ImpairmentCategory.CARDIOVASCULAR: "Cardiologist",
                ImpairmentCategory.DIABETES: "Endocrinologist",
                ImpairmentCategory.CANCER: "Oncologist",
                ImpairmentCategory.RESPIRATORY: "Pulmonologist",
                ImpairmentCategory.PSYCHIATRIC: "Psychiatrist"
            }
            for imp in impairments:
                if imp in specialists and random.random() < 0.7:
                    specialist_type = specialists[imp]
                    break

        note = Note(
            note_id=f"{applicant_id}_note_{note_num}",
            applicant_id=applicant_id,
            section=section,
            content=content,
            length=len(content),
            date="2024-01-15",  # Simplified
            specialist_type=specialist_type
        )

        return note

    def generate_applicant(self, applicant_id: str,
                          num_notes: int = None) -> Tuple[ApplicantCase, Dict[str, ImpairmentLabels]]:
        """Generate a complete applicant case with ground truth."""

        if num_notes is None:
            num_notes = random.randint(50, 150)  # Realistic range

        # Randomly select which impairments this applicant has
        all_categories = list(ImpairmentCategory)
        num_impairments = random.choices([0, 1, 2, 3, 4, 5],
                                        weights=[0.2, 0.3, 0.25, 0.15, 0.07, 0.03])[0]

        applicant_impairments = random.sample(all_categories, num_impairments)

        # Determine severity
        applicant_severities = {}
        has_severe = False
        for imp in applicant_impairments:
            severity = random.choices(
                [SeverityLevel.MILD, SeverityLevel.MODERATE, SeverityLevel.SEVERE],
                weights=[0.6, 0.3, 0.1]
            )[0]
            applicant_severities[imp] = severity
            if severity == SeverityLevel.SEVERE:
                has_severe = True

        # Generate notes
        notes = []
        note_ground_truths = {}

        for i in range(num_notes):
            # Each note may contain some or all of applicant's impairments
            note_impairments = []
            for imp in applicant_impairments:
                # High-value sections more likely to contain impairments
                if random.random() < 0.4:  # 40% chance impairment appears in note
                    note_impairments.append(imp)

            note = self.generate_note(applicant_id, i, note_impairments)
            notes.append(note)

            # Create ground truth for this note
            note_labels = ImpairmentLabels(note_id=note.note_id)
            for imp in note_impairments:
                setattr(note_labels, imp.value, True)
                note_labels.severity[imp] = applicant_severities[imp]

            note_ground_truths[note.note_id] = note_labels

        # Create applicant-level ground truth
        applicant_labels = ImpairmentLabels(note_id=f"{applicant_id}_aggregate")
        for imp in applicant_impairments:
            setattr(applicant_labels, imp.value, True)
            applicant_labels.severity[imp] = applicant_severities[imp]

        applicant_case = ApplicantCase(
            applicant_id=applicant_id,
            notes=notes,
            ground_truth=applicant_labels
        )

        return applicant_case, note_ground_truths

    def generate_dataset(self, num_applicants: int = 100
                        ) -> Tuple[List[ApplicantCase], Dict[str, Dict[str, ImpairmentLabels]]]:
        """Generate a complete dataset."""

        applicants = []
        all_ground_truths = {}

        for i in range(num_applicants):
            applicant_id = f"applicant_{i:04d}"
            applicant, note_truths = self.generate_applicant(applicant_id)
            applicants.append(applicant)
            all_ground_truths[applicant_id] = note_truths

        return applicants, all_ground_truths


def main():
    """Main example workflow."""

    print("="*80)
    print("EHR NOTE EXTRACTION OPTIMIZATION - EXAMPLE USAGE")
    print("="*80)

    # Step 1: Generate synthetic dataset
    print("\n[1/5] Generating synthetic dataset...")
    generator = SyntheticDataGenerator(seed=42)

    # Generate training and test data
    train_applicants, train_ground_truths = generator.generate_dataset(num_applicants=20)
    test_applicants, test_ground_truths = generator.generate_dataset(num_applicants=10)

    print(f"  Generated {len(train_applicants)} training applicants")
    print(f"  Generated {len(test_applicants)} test applicants")
    print(f"  Avg notes per applicant: {np.mean([len(a.notes) for a in train_applicants]):.1f}")

    # Step 2: Extract features and train predictor
    print("\n[2/5] Training impairment predictor...")
    engineer = FeatureEngineer()

    # Extract features from all training notes
    train_features = []
    train_labels = []

    for applicant in train_applicants:
        app_features = engineer.extract_batch(applicant.notes)
        train_features.extend(app_features)

        for note in applicant.notes:
            note_labels = train_ground_truths[applicant.applicant_id].get(note.note_id)
            if note_labels:
                train_labels.append(note_labels)

    print(f"  Extracted {len(train_features)} note features")

    # Train predictor
    predictor = ImpairmentPredictor(
        classifier_type="random_forest",
        n_estimators=100,
        max_depth=10,
        random_seed=42
    )

    metrics = predictor.train(train_features, train_labels, validation_split=0.2)
    print(f"  Training complete. Validation score: {metrics['val_score']:.3f}")

    # Step 3: Configure optimization
    print("\n[3/5] Configuring optimization...")
    config = OptimizationConfig(
        max_cost_per_applicant=1.00,
        target_model=LLMProvider.GPT4O_MINI,
        min_confidence_threshold=0.90,
        severe_impairment_stops=True,
        max_notes_per_applicant=20,
        strategy="greedy"
    )

    print(f"  Budget: ${config.max_cost_per_applicant}")
    print(f"  Model: {config.target_model.value}")
    print(f"  Max notes: {config.max_notes_per_applicant}")

    # Step 4: Run simulation with multiple strategies
    print("\n[4/5] Running simulations...")
    strategies_to_test = ['greedy', 'uncertainty', 'hybrid', 'cost_aware']

    simulation_results = run_simulation(
        test_cases=test_applicants,
        note_ground_truths=test_ground_truths,
        predictor=predictor,
        config=config,
        strategy_names=strategies_to_test
    )

    # Step 5: Evaluate and compare
    print("\n[5/5] Evaluating results...")

    # Prepare results dict for comparison
    strategy_results = {
        name: sim_results.applicant_results
        for name, sim_results in simulation_results.items()
    }

    # Compare strategies
    comparison = compare_strategies(strategy_results, budget_limit=config.max_cost_per_applicant)

    # Print recommendations
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)

    # Find best strategy by different criteria
    best_f1 = max(comparison.items(), key=lambda x: x[1].micro_f1)
    best_cost = min(comparison.items(), key=lambda x: x[1].avg_cost)
    best_efficiency = min(comparison.items(), key=lambda x: x[1].avg_notes_examined)

    print(f"\nBest F1 Score: {best_f1[0]} (F1: {best_f1[1].micro_f1:.4f})")
    print(f"Lowest Cost: {best_cost[0]} (Cost: ${best_cost[1].avg_cost:.4f})")
    print(f"Most Efficient: {best_efficiency[0]} (Notes: {best_efficiency[1].avg_notes_examined:.2f})")

    print("\nFor production deployment, consider:")
    print("1. Train on full dataset (1000s of examples)")
    print("2. Tune hyperparameters via cross-validation")
    print("3. Implement actual LLM API calls (replace simulator)")
    print("4. Monitor performance and retrain periodically")
    print("5. Add confidence calibration for better stopping criteria")

    print("\n" + "="*80)
    print("EXAMPLE COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
