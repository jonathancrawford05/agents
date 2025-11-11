"""
Simulation framework for testing note selection strategies on training data.
"""
import numpy as np
from typing import List, Dict, Tuple, Callable, Optional
from dataclasses import dataclass, field

from .schema import (Note, NoteFeatures, ImpairmentLabels, ImpairmentCategory,
                     ApplicantCase, LLMExtractionResult, OptimizationResult)
from .models import ImpairmentPredictor
from .feature_engineering import FeatureEngineer
from .selection_strategies import (NoteSelectionStrategy, SelectionState,
                                    create_strategy)
from .config import (OptimizationConfig, LLMProvider, MODEL_PRICING,
                     get_extraction_prompt_tokens, get_estimated_tokens)


class LLMSimulator:
    """
    Simulates LLM extraction calls using ground truth data.
    In production, this would call real LLM API.
    """

    def __init__(self, model: LLMProvider = LLMProvider.GPT4O_MINI):
        self.model = model
        self.pricing = MODEL_PRICING[model]

    def extract_impairments(self, note: Note,
                            ground_truth: ImpairmentLabels) -> LLMExtractionResult:
        """
        Simulate LLM extraction.
        In real implementation, this would call LLM API and parse response.

        Args:
            note: Note to extract from
            ground_truth: Actual labels (simulates perfect LLM)

        Returns:
            LLMExtractionResult with costs
        """
        # Calculate tokens
        input_tokens = get_extraction_prompt_tokens() + get_estimated_tokens(note.content)
        output_tokens = 250  # Structured JSON response

        # Calculate cost
        cost = self.pricing.calculate_cost(input_tokens, output_tokens)

        # In simulation, use ground truth
        # In production, would parse LLM response
        predicted_labels = ground_truth

        return LLMExtractionResult(
            note_id=note.note_id,
            predicted_labels=predicted_labels,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            model_name=self.model.value,
            latency_seconds=0.5  # Simulated latency
        )


class StoppingCriteria:
    """
    Determines when to stop examining notes.
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config

    def should_stop(self, state: SelectionState,
                    num_notes_examined: int) -> Tuple[bool, str]:
        """
        Check if stopping criteria met.

        Args:
            state: Current selection state
            num_notes_examined: Number of notes examined so far

        Returns:
            Tuple of (should_stop, reason)
        """
        # Check severe impairment
        if self.config.severe_impairment_stops and state.severe_impairment_found:
            return True, "severe_impairment"

        # Check if all categories resolved
        if state.are_all_categories_resolved(self.config.min_confidence_threshold):
            return True, "all_resolved"

        # Check budget
        if state.cumulative_cost >= self.config.max_cost_per_applicant:
            return True, "budget_exceeded"

        # Check max notes limit
        if num_notes_examined >= self.config.max_notes_per_applicant:
            return True, "max_notes_reached"

        return False, ""


class SequentialOptimizer:
    """
    Main optimizer that selects notes sequentially to minimize cost.
    """

    def __init__(self, config: OptimizationConfig,
                 predictor: ImpairmentPredictor,
                 strategy: NoteSelectionStrategy):
        """
        Initialize optimizer.

        Args:
            config: Optimization configuration
            predictor: Trained impairment predictor
            strategy: Note selection strategy
        """
        self.config = config
        self.predictor = predictor
        self.strategy = strategy
        self.llm_simulator = LLMSimulator(config.target_model)
        self.stopping_criteria = StoppingCriteria(config)
        self.feature_engineer = FeatureEngineer(config.lookback_years)

    def optimize_applicant(self, applicant: ApplicantCase,
                           note_ground_truths: Dict[str, ImpairmentLabels]
                           ) -> OptimizationResult:
        """
        Optimize note selection for a single applicant.

        Args:
            applicant: ApplicantCase with all notes
            note_ground_truths: Ground truth labels per note (for simulation)

        Returns:
            OptimizationResult with metrics
        """
        # Extract features for all notes
        all_features = self.feature_engineer.extract_batch(applicant.notes)

        # Initialize state
        state = SelectionState(
            applicant_id=applicant.applicant_id,
            examined_note_ids=set(),
            current_beliefs={cat: 0.5 for cat in ImpairmentCategory},
            cumulative_cost=0.0,
            severe_impairment_found=False
        )

        notes_examined = []
        llm_results = []

        # Sequential selection loop
        while True:
            # Check stopping criteria
            should_stop, stop_reason = self.stopping_criteria.should_stop(
                state, len(notes_examined)
            )
            if should_stop:
                break

            # Get available notes (not yet examined)
            available_notes = [
                note for note in applicant.notes
                if note.note_id not in state.examined_note_ids
            ]

            if not available_notes:
                stop_reason = "no_more_notes"
                break

            # Get features for available notes
            available_features = [
                feat for feat in all_features
                if feat.note_id not in state.examined_note_ids
            ]

            # Select next note
            selected_note_id = self.strategy.select_next_note(
                available_notes, available_features, state
            )

            if selected_note_id is None:
                stop_reason = "strategy_stopped"
                break

            # Get selected note
            selected_note = applicant.get_note_by_id(selected_note_id)
            if not selected_note:
                break

            # Simulate LLM extraction
            ground_truth = note_ground_truths.get(selected_note_id)
            if not ground_truth:
                # Create empty labels if not available
                ground_truth = ImpairmentLabels(note_id=selected_note_id)

            llm_result = self.llm_simulator.extract_impairments(
                selected_note, ground_truth
            )

            # Update state
            state.examined_note_ids.add(selected_note_id)
            state.cumulative_cost += llm_result.cost
            state.update_beliefs(llm_result.predicted_labels)

            notes_examined.append(selected_note_id)
            llm_results.append(llm_result)

        # Aggregate final labels across all examined notes
        final_labels = self._aggregate_labels(llm_results)

        return OptimizationResult(
            applicant_id=applicant.applicant_id,
            notes_examined=notes_examined,
            llm_results=llm_results,
            final_labels=final_labels,
            total_cost=state.cumulative_cost,
            total_tokens=sum(r.input_tokens + r.output_tokens for r in llm_results),
            stopped_early=len(notes_examined) < len(applicant.notes),
            stop_reason=stop_reason,
            ground_truth=applicant.ground_truth
        )

    def _aggregate_labels(self, llm_results: List[LLMExtractionResult]
                          ) -> ImpairmentLabels:
        """
        Aggregate impairment labels across multiple notes.
        Uses logical OR: if any note has impairment, mark as present.
        """
        if not llm_results:
            return ImpairmentLabels(note_id="aggregated")

        aggregated = ImpairmentLabels(note_id="aggregated")

        for result in llm_results:
            labels = result.predicted_labels
            # OR logic: if any note has impairment, aggregate has it
            aggregated.cardiovascular |= labels.cardiovascular
            aggregated.diabetes |= labels.diabetes
            aggregated.cancer |= labels.cancer
            aggregated.respiratory |= labels.respiratory
            aggregated.neurological |= labels.neurological
            aggregated.psychiatric |= labels.psychiatric
            aggregated.renal |= labels.renal
            aggregated.hepatic |= labels.hepatic
            aggregated.musculoskeletal |= labels.musculoskeletal
            aggregated.gastrointestinal |= labels.gastrointestinal
            aggregated.endocrine |= labels.endocrine
            aggregated.hematological |= labels.hematological
            aggregated.infectious |= labels.infectious
            aggregated.other |= labels.other

            # Aggregate severity (take max)
            for cat, sev in labels.severity.items():
                if cat not in aggregated.severity:
                    aggregated.severity[cat] = sev
                else:
                    from schema import SeverityLevel
                    current = aggregated.severity[cat]
                    severity_order = [SeverityLevel.NONE, SeverityLevel.MILD,
                                      SeverityLevel.MODERATE, SeverityLevel.SEVERE]
                    if severity_order.index(sev) > severity_order.index(current):
                        aggregated.severity[cat] = sev

        return aggregated


@dataclass
class SimulationResults:
    """Results from simulating strategy on test set."""
    strategy_name: str
    applicant_results: List[OptimizationResult]

    # Summary metrics
    avg_cost: float = 0.0
    avg_notes_examined: float = 0.0
    avg_precision: float = 0.0
    avg_recall: float = 0.0
    avg_f1: float = 0.0

    total_applicants: int = 0
    budget_exceeded_count: int = 0
    severe_found_count: int = 0

    def calculate_metrics(self):
        """Calculate summary metrics from applicant results."""
        if not self.applicant_results:
            return

        self.total_applicants = len(self.applicant_results)

        # Aggregate metrics
        costs = []
        notes_examined = []
        precisions = []
        recalls = []
        f1s = []

        for result in self.applicant_results:
            costs.append(result.total_cost)
            notes_examined.append(result.get_num_notes_examined())

            if result.stop_reason == "budget_exceeded":
                self.budget_exceeded_count += 1
            if result.stop_reason == "severe_impairment":
                self.severe_found_count += 1

            # Get metrics if ground truth available
            metrics = result.get_metrics()
            if metrics:
                precisions.append(metrics['precision'])
                recalls.append(metrics['recall'])
                f1s.append(metrics['f1'])

        self.avg_cost = np.mean(costs)
        self.avg_notes_examined = np.mean(notes_examined)

        if precisions:
            self.avg_precision = np.mean(precisions)
            self.avg_recall = np.mean(recalls)
            self.avg_f1 = np.mean(f1s)

    def print_summary(self):
        """Print summary of results."""
        print(f"\n{'='*60}")
        print(f"Simulation Results: {self.strategy_name}")
        print(f"{'='*60}")
        print(f"Total applicants: {self.total_applicants}")
        print(f"Average cost: ${self.avg_cost:.3f}")
        print(f"Average notes examined: {self.avg_notes_examined:.1f}")
        print(f"Budget exceeded: {self.budget_exceeded_count} ({self.budget_exceeded_count/max(self.total_applicants,1)*100:.1f}%)")
        print(f"Severe impairments found: {self.severe_found_count}")
        print(f"\nAccuracy Metrics:")
        print(f"  Precision: {self.avg_precision:.3f}")
        print(f"  Recall: {self.avg_recall:.3f}")
        print(f"  F1 Score: {self.avg_f1:.3f}")
        print(f"{'='*60}\n")


def run_simulation(test_cases: List[ApplicantCase],
                   note_ground_truths: Dict[str, Dict[str, ImpairmentLabels]],
                   predictor: ImpairmentPredictor,
                   config: OptimizationConfig,
                   strategy_names: List[str] = None) -> Dict[str, SimulationResults]:
    """
    Run simulation comparing multiple strategies.

    Args:
        test_cases: List of applicant cases to test
        note_ground_truths: Dict mapping applicant_id -> note_id -> labels
        predictor: Trained impairment predictor
        config: Optimization configuration
        strategy_names: List of strategy names to test (default: all)

    Returns:
        Dictionary mapping strategy name to SimulationResults
    """
    if strategy_names is None:
        strategy_names = ['greedy', 'uncertainty', 'hybrid', 'cost_aware']

    results = {}

    for strategy_name in strategy_names:
        print(f"\nRunning simulation for strategy: {strategy_name}")

        # Create strategy
        strategy = create_strategy(strategy_name, predictor)

        # Create optimizer
        optimizer = SequentialOptimizer(config, predictor, strategy)

        # Run on all test cases
        applicant_results = []
        for applicant in test_cases:
            app_ground_truths = note_ground_truths.get(applicant.applicant_id, {})
            result = optimizer.optimize_applicant(applicant, app_ground_truths)
            applicant_results.append(result)

        # Create simulation results
        sim_results = SimulationResults(
            strategy_name=strategy_name,
            applicant_results=applicant_results
        )
        sim_results.calculate_metrics()
        sim_results.print_summary()

        results[strategy_name] = sim_results

    return results


# Example usage
if __name__ == "__main__":
    from schema import Note, EHRSection, SeverityLevel
    from models import ImpairmentPredictor

    print("=== EHR Optimization Simulator ===\n")

    # Create example test case
    notes = [
        Note("n1", "app1", EHRSection.DISCHARGE_SUMMARY,
             "Patient with acute MI, underwent cardiac catheterization", 200,
             specialist_type="Cardiologist"),
        Note("n2", "app1", EHRSection.MEDICATIONS,
             "Metformin 500mg BID for type 2 diabetes", 100),
        Note("n3", "app1", EHRSection.PROGRESS_NOTE,
             "Routine follow up, patient doing well", 80),
    ]

    # Ground truth
    ground_truths = {
        "n1": ImpairmentLabels("n1", cardiovascular=True,
                               severity={ImpairmentCategory.CARDIOVASCULAR: SeverityLevel.SEVERE}),
        "n2": ImpairmentLabels("n2", diabetes=True, endocrine=True),
        "n3": ImpairmentLabels("n3"),
    }

    applicant_truth = ImpairmentLabels("app1", cardiovascular=True, diabetes=True, endocrine=True)
    applicant_truth.severity[ImpairmentCategory.CARDIOVASCULAR] = SeverityLevel.SEVERE

    test_case = ApplicantCase(
        applicant_id="app1",
        notes=notes,
        ground_truth=applicant_truth
    )

    # Create dummy predictor (would train on real data)
    predictor = ImpairmentPredictor(classifier_type="random_forest")

    # Create config
    config = OptimizationConfig(
        max_cost_per_applicant=1.00,
        severe_impairment_stops=True,
        min_confidence_threshold=0.90
    )

    # Note: In real usage, would train predictor first
    print("Note: Using untrained predictor for demo. Train on real data first.")
