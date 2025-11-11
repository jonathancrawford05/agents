"""
Evaluation metrics and analysis for optimization strategies.
"""
import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict
from dataclasses import dataclass

from .schema import (ImpairmentCategory, ImpairmentLabels, OptimizationResult)


@dataclass
class CategoryMetrics:
    """Metrics for a single impairment category."""
    category: ImpairmentCategory
    precision: float
    recall: float
    f1: float
    support: int  # Number of positive examples
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int


@dataclass
class AggregateMetrics:
    """Aggregate metrics across all categories and applicants."""

    # Overall metrics
    micro_precision: float
    micro_recall: float
    micro_f1: float
    macro_precision: float
    macro_recall: float
    macro_f1: float

    # Per-category metrics
    category_metrics: Dict[ImpairmentCategory, CategoryMetrics]

    # Cost metrics
    avg_cost: float
    median_cost: float
    min_cost: float
    max_cost: float
    total_cost: float

    # Efficiency metrics
    avg_notes_examined: float
    median_notes_examined: float
    avg_notes_total: float
    notes_examined_ratio: float  # examined / total

    # Stopping reasons
    stop_reason_counts: Dict[str, int]

    # Budget compliance
    budget_exceeded_pct: float
    within_budget_pct: float


class Evaluator:
    """Evaluates optimization results against ground truth."""

    def __init__(self, budget_limit: float = 1.00):
        """
        Initialize evaluator.

        Args:
            budget_limit: Budget limit for cost compliance metrics
        """
        self.budget_limit = budget_limit

    def evaluate_single(self, result: OptimizationResult) -> Dict:
        """
        Evaluate a single applicant result.

        Args:
            result: OptimizationResult to evaluate

        Returns:
            Dictionary with metrics
        """
        if not result.ground_truth:
            return {'error': 'No ground truth available'}

        pred_array = np.array(result.final_labels.to_array())
        truth_array = np.array(result.ground_truth.to_array())

        # Calculate per-category metrics
        category_metrics = {}
        for i, category in enumerate(ImpairmentCategory):
            tp = int((pred_array[i] == 1) and (truth_array[i] == 1))
            fp = int((pred_array[i] == 1) and (truth_array[i] == 0))
            fn = int((pred_array[i] == 0) and (truth_array[i] == 1))
            tn = int((pred_array[i] == 0) and (truth_array[i] == 0))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            category_metrics[category] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'tp': tp,
                'fp': fp,
                'fn': fn,
                'tn': tn
            }

        # Overall metrics
        tp_total = sum(pred_array & truth_array)
        fp_total = sum(pred_array & ~truth_array)
        fn_total = sum(~pred_array & truth_array)

        micro_precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
        micro_recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
        micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0

        return {
            'applicant_id': result.applicant_id,
            'micro_precision': micro_precision,
            'micro_recall': micro_recall,
            'micro_f1': micro_f1,
            'category_metrics': category_metrics,
            'cost': result.total_cost,
            'notes_examined': result.get_num_notes_examined(),
            'stop_reason': result.stop_reason,
            'within_budget': result.total_cost <= self.budget_limit
        }

    def evaluate_batch(self, results: List[OptimizationResult]) -> AggregateMetrics:
        """
        Evaluate batch of results and compute aggregate metrics.

        Args:
            results: List of OptimizationResult objects

        Returns:
            AggregateMetrics object
        """
        if not results:
            raise ValueError("No results to evaluate")

        # Collect metrics for each applicant
        individual_metrics = [self.evaluate_single(r) for r in results]
        individual_metrics = [m for m in individual_metrics if 'error' not in m]

        if not individual_metrics:
            raise ValueError("No valid results with ground truth")

        # Aggregate per-category metrics
        category_aggregates = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0})

        for metrics in individual_metrics:
            for category, cat_metrics in metrics['category_metrics'].items():
                category_aggregates[category]['tp'] += cat_metrics['tp']
                category_aggregates[category]['fp'] += cat_metrics['fp']
                category_aggregates[category]['fn'] += cat_metrics['fn']
                category_aggregates[category]['tn'] += cat_metrics['tn']

        # Calculate per-category metrics
        category_metrics_final = {}
        macro_precisions = []
        macro_recalls = []
        macro_f1s = []

        for category, counts in category_aggregates.items():
            tp, fp, fn, tn = counts['tp'], counts['fp'], counts['fn'], counts['tn']

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            category_metrics_final[category] = CategoryMetrics(
                category=category,
                precision=precision,
                recall=recall,
                f1=f1,
                support=tp + fn,
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
                true_negatives=tn
            )

            macro_precisions.append(precision)
            macro_recalls.append(recall)
            macro_f1s.append(f1)

        # Micro-averaged metrics (across all applicants and categories)
        total_tp = sum(counts['tp'] for counts in category_aggregates.values())
        total_fp = sum(counts['fp'] for counts in category_aggregates.values())
        total_fn = sum(counts['fn'] for counts in category_aggregates.values())

        micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0

        # Macro-averaged metrics (average of per-category metrics)
        macro_precision = np.mean(macro_precisions) if macro_precisions else 0.0
        macro_recall = np.mean(macro_recalls) if macro_recalls else 0.0
        macro_f1 = np.mean(macro_f1s) if macro_f1s else 0.0

        # Cost metrics
        costs = [m['cost'] for m in individual_metrics]
        avg_cost = np.mean(costs)
        median_cost = np.median(costs)
        min_cost = np.min(costs)
        max_cost = np.max(costs)
        total_cost = np.sum(costs)

        # Notes examined metrics
        notes_examined = [m['notes_examined'] for m in individual_metrics]
        avg_notes_examined = np.mean(notes_examined)
        median_notes_examined = np.median(notes_examined)

        # Total notes available (from results)
        total_notes_per_applicant = []
        for result in results:
            total_notes = len(result.notes_examined) if not result.stopped_early else len(result.notes_examined) + 1
            # Approximate based on examination
            total_notes_per_applicant.append(total_notes)
        avg_notes_total = np.mean(total_notes_per_applicant) if total_notes_per_applicant else 1

        notes_examined_ratio = avg_notes_examined / avg_notes_total if avg_notes_total > 0 else 0.0

        # Stopping reasons
        stop_reason_counts = defaultdict(int)
        for m in individual_metrics:
            stop_reason_counts[m['stop_reason']] += 1

        # Budget compliance
        within_budget = sum(1 for m in individual_metrics if m['within_budget'])
        budget_exceeded = len(individual_metrics) - within_budget
        within_budget_pct = within_budget / len(individual_metrics) * 100
        budget_exceeded_pct = budget_exceeded / len(individual_metrics) * 100

        return AggregateMetrics(
            micro_precision=micro_precision,
            micro_recall=micro_recall,
            micro_f1=micro_f1,
            macro_precision=macro_precision,
            macro_recall=macro_recall,
            macro_f1=macro_f1,
            category_metrics=category_metrics_final,
            avg_cost=avg_cost,
            median_cost=median_cost,
            min_cost=min_cost,
            max_cost=max_cost,
            total_cost=total_cost,
            avg_notes_examined=avg_notes_examined,
            median_notes_examined=median_notes_examined,
            avg_notes_total=avg_notes_total,
            notes_examined_ratio=notes_examined_ratio,
            stop_reason_counts=dict(stop_reason_counts),
            budget_exceeded_pct=budget_exceeded_pct,
            within_budget_pct=within_budget_pct
        )

    def print_aggregate_metrics(self, metrics: AggregateMetrics, strategy_name: str = ""):
        """Print formatted aggregate metrics."""
        print(f"\n{'='*80}")
        if strategy_name:
            print(f"Aggregate Evaluation: {strategy_name}")
        else:
            print("Aggregate Evaluation")
        print(f"{'='*80}")

        print("\n--- Overall Performance ---")
        print(f"Micro-averaged:")
        print(f"  Precision: {metrics.micro_precision:.4f}")
        print(f"  Recall:    {metrics.micro_recall:.4f}")
        print(f"  F1 Score:  {metrics.micro_f1:.4f}")
        print(f"\nMacro-averaged:")
        print(f"  Precision: {metrics.macro_precision:.4f}")
        print(f"  Recall:    {metrics.macro_recall:.4f}")
        print(f"  F1 Score:  {metrics.macro_f1:.4f}")

        print("\n--- Cost Metrics ---")
        print(f"Average cost:  ${metrics.avg_cost:.4f}")
        print(f"Median cost:   ${metrics.median_cost:.4f}")
        print(f"Min cost:      ${metrics.min_cost:.4f}")
        print(f"Max cost:      ${metrics.max_cost:.4f}")
        print(f"Total cost:    ${metrics.total_cost:.2f}")

        print("\n--- Efficiency Metrics ---")
        print(f"Avg notes examined:    {metrics.avg_notes_examined:.2f}")
        print(f"Median notes examined: {metrics.median_notes_examined:.2f}")
        print(f"Avg total notes:       {metrics.avg_notes_total:.2f}")
        print(f"Examination ratio:     {metrics.notes_examined_ratio:.2%}")

        print("\n--- Budget Compliance ---")
        print(f"Within budget:  {metrics.within_budget_pct:.1f}%")
        print(f"Exceeded budget: {metrics.budget_exceeded_pct:.1f}%")

        print("\n--- Stopping Reasons ---")
        for reason, count in metrics.stop_reason_counts.items():
            print(f"  {reason}: {count}")

        print("\n--- Per-Category Performance ---")
        print(f"{'Category':<20} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support':<10}")
        print("-" * 70)
        for category, cat_metrics in sorted(metrics.category_metrics.items(),
                                            key=lambda x: x[1].f1, reverse=True):
            print(f"{category.value:<20} {cat_metrics.precision:<10.4f} "
                  f"{cat_metrics.recall:<10.4f} {cat_metrics.f1:<10.4f} "
                  f"{cat_metrics.support:<10}")

        print(f"{'='*80}\n")


def compare_strategies(strategy_results: Dict[str, List[OptimizationResult]],
                       budget_limit: float = 1.00) -> Dict[str, AggregateMetrics]:
    """
    Compare multiple strategies side-by-side.

    Args:
        strategy_results: Dict mapping strategy name to list of results
        budget_limit: Budget limit for compliance metrics

    Returns:
        Dict mapping strategy name to AggregateMetrics
    """
    evaluator = Evaluator(budget_limit)

    all_metrics = {}
    for strategy_name, results in strategy_results.items():
        metrics = evaluator.evaluate_batch(results)
        all_metrics[strategy_name] = metrics
        evaluator.print_aggregate_metrics(metrics, strategy_name)

    # Print comparison table
    print("\n" + "="*100)
    print("STRATEGY COMPARISON")
    print("="*100)
    print(f"{'Strategy':<20} {'Micro F1':<12} {'Macro F1':<12} {'Avg Cost':<12} {'Avg Notes':<12} {'Budget OK %':<12}")
    print("-" * 100)

    for strategy_name, metrics in sorted(all_metrics.items(),
                                         key=lambda x: x[1].micro_f1,
                                         reverse=True):
        print(f"{strategy_name:<20} {metrics.micro_f1:<12.4f} {metrics.macro_f1:<12.4f} "
              f"${metrics.avg_cost:<11.4f} {metrics.avg_notes_examined:<12.2f} "
              f"{metrics.within_budget_pct:<12.1f}%")

    print("="*100 + "\n")

    return all_metrics


# Example usage
if __name__ == "__main__":
    print("Evaluator module loaded. Use with simulator results.")
