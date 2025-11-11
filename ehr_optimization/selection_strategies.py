"""
Note selection strategies for sequential LLM calling optimization.
"""
import numpy as np
from typing import List, Dict, Set, Optional, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .schema import Note, NoteFeatures, ImpairmentLabels, ImpairmentCategory
from .models import ImpairmentPredictor
from .config import SECTION_PRIORITY, estimate_llm_cost


@dataclass
class SelectionState:
    """
    Current state of the selection process for an applicant.
    """
    applicant_id: str
    examined_note_ids: Set[str]  # Notes already sent to LLM
    current_beliefs: Dict[ImpairmentCategory, float]  # Current probability estimates
    cumulative_cost: float
    severe_impairment_found: bool

    def is_category_resolved(self, category: ImpairmentCategory,
                              confidence_threshold: float = 0.90) -> bool:
        """Check if category has high confidence prediction."""
        prob = self.current_beliefs.get(category, 0.5)
        return prob >= confidence_threshold or prob <= (1 - confidence_threshold)

    def are_all_categories_resolved(self, confidence_threshold: float = 0.90) -> bool:
        """Check if all 14 categories are resolved."""
        return all(
            self.is_category_resolved(cat, confidence_threshold)
            for cat in ImpairmentCategory
        )

    def update_beliefs(self, new_labels: ImpairmentLabels):
        """Update probability estimates based on new LLM results."""
        # Simple update: use LLM confidence if available, else binary
        for category in ImpairmentCategory:
            if category in new_labels.confidence:
                # Use LLM's confidence
                self.current_beliefs[category] = new_labels.confidence[category]
            else:
                # Binary update
                attr_name = category.value
                has_impairment = getattr(new_labels, attr_name, False)
                self.current_beliefs[category] = 1.0 if has_impairment else 0.0

            # Check for severe impairments
            if category in new_labels.severity:
                from schema import SeverityLevel
                if new_labels.severity[category] == SeverityLevel.SEVERE:
                    self.severe_impairment_found = True


class NoteSelectionStrategy(ABC):
    """Abstract base class for note selection strategies."""

    def __init__(self, predictor: ImpairmentPredictor):
        """
        Initialize strategy.

        Args:
            predictor: Trained ImpairmentPredictor for scoring notes
        """
        self.predictor = predictor

    @abstractmethod
    def select_next_note(self, available_notes: List[Note],
                         features: List[NoteFeatures],
                         state: SelectionState) -> Optional[str]:
        """
        Select the next note to send to LLM.

        Args:
            available_notes: Notes not yet examined
            features: Pre-extracted features for available notes
            state: Current selection state

        Returns:
            note_id of selected note, or None if should stop
        """
        pass

    def _get_feature_by_note_id(self, note_id: str,
                                 features: List[NoteFeatures]) -> Optional[NoteFeatures]:
        """Helper to get features for specific note."""
        return next((f for f in features if f.note_id == note_id), None)


class GreedyMaxProbabilityStrategy(NoteSelectionStrategy):
    """
    Select note with highest predicted probability of containing impairments.
    Simple baseline strategy.
    """

    def select_next_note(self, available_notes: List[Note],
                         features: List[NoteFeatures],
                         state: SelectionState) -> Optional[str]:
        if not available_notes:
            return None

        # Get predictions for all available notes
        predictions, probas = self.predictor.predict_proba(features)

        # Calculate max probability across all categories for each note
        max_probas = np.max(probas, axis=1)

        # Select note with highest max probability
        best_idx = np.argmax(max_probas)
        return available_notes[best_idx].note_id


class UncertaintySamplingStrategy(NoteSelectionStrategy):
    """
    Select note with highest uncertainty (active learning approach).
    Focuses on notes where model is most uncertain.
    """

    def __init__(self, predictor: ImpairmentPredictor, method: str = "entropy"):
        """
        Args:
            predictor: Trained model
            method: Uncertainty measure ("entropy", "margin", "least_confident")
        """
        super().__init__(predictor)
        self.method = method

    def select_next_note(self, available_notes: List[Note],
                         features: List[NoteFeatures],
                         state: SelectionState) -> Optional[str]:
        if not available_notes:
            return None

        predictions, probas = self.predictor.predict_proba(features)

        if self.method == "entropy":
            # Calculate entropy for each note (averaged across categories)
            entropies = []
            for i in range(len(probas)):
                category_entropies = []
                for j in range(14):
                    p = probas[i, j]
                    # Binary entropy: -p*log(p) - (1-p)*log(1-p)
                    if p > 0 and p < 1:
                        entropy = -p * np.log2(p) - (1-p) * np.log2(1-p)
                    else:
                        entropy = 0
                    category_entropies.append(entropy)
                entropies.append(np.mean(category_entropies))

            best_idx = np.argmax(entropies)

        elif self.method == "margin":
            # Smallest margin between top 2 predictions (per note)
            margins = []
            for i in range(len(probas)):
                sorted_probs = np.sort(probas[i])[::-1]
                margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else 1.0
                margins.append(margin)

            best_idx = np.argmin(margins)  # Smallest margin = highest uncertainty

        elif self.method == "least_confident":
            # Least confident prediction (closest to 0.5)
            confidences = []
            for i in range(len(probas)):
                # Distance from 0.5 for each category
                distances = np.abs(probas[i] - 0.5)
                # Average distance
                confidences.append(np.mean(distances))

            best_idx = np.argmin(confidences)  # Smallest distance = least confident

        else:
            raise ValueError(f"Unknown uncertainty method: {self.method}")

        return available_notes[best_idx].note_id


class ExpectedValueOfInformationStrategy(NoteSelectionStrategy):
    """
    Select note that maximizes expected reduction in uncertainty about unresolved categories.
    More sophisticated than simple uncertainty sampling.
    """

    def select_next_note(self, available_notes: List[Note],
                         features: List[NoteFeatures],
                         state: SelectionState) -> Optional[str]:
        if not available_notes:
            return None

        predictions, probas = self.predictor.predict_proba(features)

        # Calculate EVI for each note
        evis = []
        for i in range(len(available_notes)):
            # Focus on unresolved categories
            category_evis = []
            for j, category in enumerate(ImpairmentCategory):
                current_belief = state.current_beliefs.get(category, 0.5)

                # If already resolved, no value
                if state.is_category_resolved(category):
                    category_evis.append(0)
                    continue

                # Expected information gain = reduction in uncertainty
                # Current uncertainty
                current_uncertainty = min(current_belief, 1 - current_belief)

                # Expected uncertainty after observing this note
                pred_prob = probas[i, j]
                expected_uncertainty = pred_prob * min(1.0, 1 - 1.0) + \
                                        (1 - pred_prob) * min(0.0, 1 - 0.0)

                # Information gain
                info_gain = current_uncertainty - expected_uncertainty
                category_evis.append(max(0, info_gain))

            # Total EVI is sum across categories
            evis.append(sum(category_evis))

        best_idx = np.argmax(evis)
        return available_notes[best_idx].note_id


class HybridPriorityStrategy(NoteSelectionStrategy):
    """
    Combines multiple signals: predicted probability, section priority, and specialist risk.
    Practical baseline that works well without training.
    """

    def __init__(self, predictor: ImpairmentPredictor,
                 prob_weight: float = 0.5,
                 section_weight: float = 0.3,
                 specialist_weight: float = 0.2):
        super().__init__(predictor)
        self.prob_weight = prob_weight
        self.section_weight = section_weight
        self.specialist_weight = specialist_weight

    def select_next_note(self, available_notes: List[Note],
                         features: List[NoteFeatures],
                         state: SelectionState) -> Optional[str]:
        if not available_notes:
            return None

        predictions, probas = self.predictor.predict_proba(features)

        # Calculate composite scores
        scores = []
        for i, (note, feat) in enumerate(zip(available_notes, features)):
            # Predicted impairment probability
            max_prob = np.max(probas[i])

            # Section priority
            section_priority = SECTION_PRIORITY.get(note.section.value, 0.1)

            # Specialist risk
            from feature_engineering import FeatureEngineer
            engineer = FeatureEngineer()
            specialist_risk = engineer.get_specialist_risk_score(note.specialist_type)

            # Composite score
            score = (self.prob_weight * max_prob +
                     self.section_weight * section_priority +
                     self.specialist_weight * specialist_risk)

            scores.append(score)

        best_idx = np.argmax(scores)
        return available_notes[best_idx].note_id


class CostAwareStrategy(NoteSelectionStrategy):
    """
    Select notes based on cost-benefit ratio: expected information gain per dollar.
    """

    def __init__(self, predictor: ImpairmentPredictor, model_name: str = "gpt-4o-mini"):
        super().__init__(predictor)
        self.model_name = model_name

    def select_next_note(self, available_notes: List[Note],
                         features: List[NoteFeatures],
                         state: SelectionState) -> Optional[str]:
        if not available_notes:
            return None

        predictions, probas = self.predictor.predict_proba(features)

        # Calculate cost-benefit for each note
        cost_benefits = []
        for i, note in enumerate(available_notes):
            # Expected information gain (max probability)
            info_gain = np.max(probas[i])

            # Cost to process this note
            from config import LLMProvider, MODEL_PRICING
            model = LLMProvider.GPT4O_MINI  # Use from config
            cost = estimate_llm_cost(note.length, model)

            # Cost-benefit ratio
            cb_ratio = info_gain / max(cost, 0.0001)  # Avoid division by zero
            cost_benefits.append(cb_ratio)

        best_idx = np.argmax(cost_benefits)
        return available_notes[best_idx].note_id


# Factory function
def create_strategy(strategy_name: str,
                    predictor: ImpairmentPredictor,
                    **kwargs) -> NoteSelectionStrategy:
    """
    Factory function to create selection strategy by name.

    Args:
        strategy_name: Strategy name
        predictor: Trained ImpairmentPredictor
        **kwargs: Additional parameters for strategy

    Returns:
        NoteSelectionStrategy instance
    """
    strategies = {
        'greedy': GreedyMaxProbabilityStrategy,
        'uncertainty': UncertaintySamplingStrategy,
        'evi': ExpectedValueOfInformationStrategy,
        'hybrid': HybridPriorityStrategy,
        'cost_aware': CostAwareStrategy
    }

    if strategy_name not in strategies:
        raise ValueError(f"Unknown strategy: {strategy_name}. Available: {list(strategies.keys())}")

    return strategies[strategy_name](predictor, **kwargs)


# Example usage
if __name__ == "__main__":
    from schema import Note, EHRSection
    from feature_engineering import FeatureEngineer
    from models import ImpairmentPredictor

    # Create example notes
    notes = [
        Note("n1", "app1", EHRSection.DISCHARGE_SUMMARY, "MI, cardiac cath", 100, specialist_type="Cardiologist"),
        Note("n2", "app1", EHRSection.MEDICATIONS, "Metformin for diabetes", 50),
        Note("n3", "app1", EHRSection.PROGRESS_NOTE, "Routine follow up", 80),
    ]

    # Extract features
    engineer = FeatureEngineer()
    features = engineer.extract_batch(notes)

    # Create dummy predictor
    predictor = ImpairmentPredictor(classifier_type="random_forest")

    # Create state
    state = SelectionState(
        applicant_id="app1",
        examined_note_ids=set(),
        current_beliefs={cat: 0.5 for cat in ImpairmentCategory},
        cumulative_cost=0.0,
        severe_impairment_found=False
    )

    # Test different strategies
    strategies = ['greedy', 'uncertainty', 'hybrid']
    for strat_name in strategies:
        strategy = create_strategy(strat_name, predictor)
        # Note: Would need trained predictor for real selection
        print(f"\n{strat_name} strategy created successfully")
