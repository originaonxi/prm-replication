"""
Evaluates the key claims of the paper:

1. Step scores correlate with solution correctness
   - Problems where worst step has negative score -> more often wrong
   - Problems where all steps positive -> more often correct

2. Filtering bad steps improves accuracy
   - Regenerate solutions that have steps with score < threshold
   - Show accuracy improvement

3. The O(N) complexity holds in practice
"""

from __future__ import annotations
from typing import List, Dict
from core.step_scorer import SolutionAnalysis


def compute_score_correctness_correlation(
    analyses: List[SolutionAnalysis],
) -> Dict:
    """
    Claim 1: Step scores predict correctness.

    Groups solutions by whether they have negative-scored steps.
    Shows accuracy difference between groups.
    """
    has_bad_step = []
    no_bad_step = []

    for a in analyses:
        worst_score = min(s.score for s in a.step_scores) if a.step_scores else 0
        if worst_score < -0.1:  # threshold for "bad step"
            has_bad_step.append(a.is_correct)
        else:
            no_bad_step.append(a.is_correct)

    acc_with_bad = sum(has_bad_step) / max(len(has_bad_step), 1)
    acc_without_bad = sum(no_bad_step) / max(len(no_bad_step), 1)

    return {
        "solutions_with_bad_step": len(has_bad_step),
        "solutions_without_bad_step": len(no_bad_step),
        "accuracy_with_bad_step": acc_with_bad,
        "accuracy_without_bad_step": acc_without_bad,
        "accuracy_difference": acc_without_bad - acc_with_bad,
        "claim_supported": acc_without_bad > acc_with_bad,
    }


def compute_step_score_distribution(
    analyses: List[SolutionAnalysis],
) -> Dict:
    """
    Show the distribution of step scores across all solutions.
    Correct solutions should have higher avg step scores.
    """
    correct_scores = []
    incorrect_scores = []

    for a in analyses:
        for s in a.step_scores:
            if a.is_correct:
                correct_scores.append(s.score)
            else:
                incorrect_scores.append(s.score)

    avg_correct = sum(correct_scores) / max(len(correct_scores), 1)
    avg_incorrect = sum(incorrect_scores) / max(len(incorrect_scores), 1)

    return {
        "avg_step_score_correct_solutions": avg_correct,
        "avg_step_score_incorrect_solutions": avg_incorrect,
        "score_gap": avg_correct - avg_incorrect,
        "claim_supported": avg_correct > avg_incorrect,
        "total_steps_analyzed": len(correct_scores) + len(incorrect_scores),
    }


def compute_overall_metrics(analyses: List[SolutionAnalysis]) -> Dict:
    """Compute summary metrics across all problems."""
    if not analyses:
        return {}

    total = len(analyses)
    correct = sum(1 for a in analyses if a.is_correct)

    all_scores = [s.score for a in analyses for s in a.step_scores]
    avg_score = sum(all_scores) / max(len(all_scores), 1)

    negative_steps = sum(1 for s in all_scores if s < 0)
    positive_steps = sum(1 for s in all_scores if s > 0)

    total_api_calls = sum(
        len(a.steps) * 2 * 8  # 2 estimates * 8 samples per step
        for a in analyses
    )

    avg_steps = sum(len(a.steps) for a in analyses) / total

    return {
        "total_problems": total,
        "correct_solutions": correct,
        "accuracy": correct / total * 100,
        "total_steps_scored": len(all_scores),
        "avg_step_score": avg_score,
        "positive_steps": positive_steps,
        "negative_steps": negative_steps,
        "pct_negative_steps": negative_steps / max(len(all_scores), 1) * 100,
        "total_api_calls": total_api_calls,
        "avg_steps_per_problem": avg_steps,
    }
