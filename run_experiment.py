"""
PRM Replication Experiment
===========================
Proves arXiv:2603.17815:
Monte Carlo information gain scores reasoning steps in O(N) time.

Pipeline per problem:
1. Claude generates step-by-step solution
2. For each step: MC estimate P(correct before) and P(correct after)
3. Score = delta P(correct) = information gain of that step
4. Analyze: do scores predict correctness?
5. Measure: is complexity actually O(N)?
"""

from __future__ import annotations
import os
import sys
import json
from datetime import datetime
from config import ANTHROPIC_API_KEY, RESULTS_DIR, K_SAMPLES, N_PROBLEMS
from benchmark.problems import PROBLEMS
from core.step_scorer import MonteCarloStepScorer
from core.complexity_analyzer import measure_complexity, compute_actual_complexity
from core.evaluator import (
    compute_score_correctness_correlation,
    compute_step_score_distribution,
    compute_overall_metrics,
)
from agents.solver_agent import solve_problem


def run_experiment():
    print()
    print("=" * 65)
    print("  PRM REPLICATION EXPERIMENT")
    print("  Proving arXiv:2603.17815 with real numbers")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 65)
    print(f"  K samples per step: {K_SAMPLES}")
    print(f"  Problems: {N_PROBLEMS}")
    print()

    if not ANTHROPIC_API_KEY:
        print("ERROR: ANTHROPIC_API_KEY not set")
        sys.exit(1)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    scorer = MonteCarloStepScorer(k_samples=K_SAMPLES)
    problems_to_run = PROBLEMS[:N_PROBLEMS]
    analyses = []

    for idx, problem in enumerate(problems_to_run, 1):
        print(f"Problem {idx}/{len(problems_to_run)}: "
              f"[{problem['category'].upper()}] {problem['problem'][:60]}...")
        print(f"  Expected answer: {problem['answer']}")

        # Step 1: Generate solution
        print(f"  Generating solution...")
        steps = solve_problem(problem)
        print(f"  Solution: {len(steps)} steps")

        # Step 2: Score each step with MC information gain
        print(f"  Scoring {len(steps)} steps with Monte Carlo ({K_SAMPLES} samples each)...")
        analysis = scorer.score_steps(problem, steps)
        analyses.append(analysis)

        # Print result
        status = "CORRECT" if analysis.is_correct else "WRONG"
        print(f"  Result: {status}")
        print(f"  Avg step score: {analysis.avg_score:+.3f}")

        if analysis.step_scores:
            worst = analysis.step_scores[analysis.worst_step_index]
            best = analysis.step_scores[analysis.best_step_index]
            print(f"  Worst step: #{worst.step_index + 1} (score={worst.score:+.3f})")
            print(f"  Best step:  #{best.step_index + 1} (score={best.score:+.3f})")
        print()

    # --- COMPUTE RESULTS -----------------------------------------
    print("=" * 65)
    print("  RESULTS")
    print("=" * 65)
    print()

    # Claim 1: Overall accuracy and step scoring
    metrics = compute_overall_metrics(analyses)
    print(f"  Overall accuracy: {metrics['accuracy']:.1f}% "
          f"({metrics['correct_solutions']}/{metrics['total_problems']})")
    print(f"  Total steps scored: {metrics['total_steps_scored']}")
    print(f"  Avg step score: {metrics['avg_step_score']:+.4f}")
    print(f"  Positive steps: {metrics['positive_steps']} "
          f"({100 - metrics['pct_negative_steps']:.1f}%)")
    print(f"  Negative steps: {metrics['negative_steps']} "
          f"({metrics['pct_negative_steps']:.1f}%)")
    print(f"  Total API calls: {scorer.api_calls}")
    print()

    # Claim 2: Score-correctness correlation
    correlation = compute_score_correctness_correlation(analyses)
    print(f"  CLAIM: Step scores predict solution correctness")
    print(f"  Accuracy (solutions with bad steps):    "
          f"{correlation['accuracy_with_bad_step']*100:.1f}%")
    print(f"  Accuracy (solutions without bad steps): "
          f"{correlation['accuracy_without_bad_step']*100:.1f}%")
    print(f"  Accuracy gap: {correlation['accuracy_difference']*100:+.1f}%")
    print(f"  Claim supported: {correlation['claim_supported']}")
    print()

    # Claim 3: Score distribution
    distribution = compute_step_score_distribution(analyses)
    print(f"  CLAIM: Correct solutions have higher step scores")
    print(f"  Avg step score (correct solutions):   "
          f"{distribution['avg_step_score_correct_solutions']:+.4f}")
    print(f"  Avg step score (incorrect solutions): "
          f"{distribution['avg_step_score_incorrect_solutions']:+.4f}")
    print(f"  Score gap: {distribution['score_gap']:+.4f}")
    print(f"  Claim supported: {distribution['claim_supported']}")
    print()

    # Claim 4: O(N) complexity
    complexity = compute_actual_complexity(analyses)
    print(f"  CLAIM: O(N) complexity (linear in number of steps)")
    print(f"  Avg ms per step: {complexity['avg_ms_per_step']:.0f}ms")
    print(f"  R^2 linearity: {complexity['r_squared_linearity']:.3f} "
          f"(1.0 = perfect linear)")
    print(f"  Complexity confirmed: {complexity['complexity_confirmed']}")
    print()

    # --- COMPARISON VS PAPER -------------------------------------
    print("-" * 65)
    print("  COMPARISON VS PAPER (arXiv:2603.17815)")
    print("-" * 65)
    print()
    print("  Paper claims:")
    print("  1. MC info gain scores steps without human annotation")
    print("  2. Negative-scored steps correlate with wrong answers")
    print(f"     -> Our result: {correlation['claim_supported']}")
    print("  3. Correct solutions have higher avg step scores")
    print(f"     -> Our result: {distribution['claim_supported']}")
    print("  4. O(N) complexity (vs O(N log N) for MCTS)")
    print(f"     -> Our result: {complexity['complexity_confirmed']}")
    print(f"     -> API calls formula: N_steps * K_samples * 2")
    print(f"     -> Measured: {scorer.api_calls} calls for "
          f"{metrics['total_steps_scored']} steps")
    print()

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = {
        "paper": "arXiv:2603.17815",
        "timestamp": timestamp,
        "config": {"k_samples": K_SAMPLES, "n_problems": N_PROBLEMS},
        "metrics": metrics,
        "correlation": correlation,
        "distribution": distribution,
        "complexity": complexity,
        "per_problem": [
            {
                "problem_id": a.problem_id,
                "is_correct": a.is_correct,
                "n_steps": len(a.steps),
                "avg_score": a.avg_score,
                "worst_step_score": min(s.score for s in a.step_scores) if a.step_scores else 0,
                "best_step_score": max(s.score for s in a.step_scores) if a.step_scores else 0,
                "step_scores": [
                    {"step": s.step_index + 1, "score": s.score,
                     "p_before": s.p_correct_before, "p_after": s.p_correct_after}
                    for s in a.step_scores
                ],
            }
            for a in analyses
        ],
    }

    results_file = os.path.join(RESULTS_DIR, f"experiment_{timestamp}.json")
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  Results saved: {results_file}")
    print()
    print("  Run python visualize.py for the full table.")
    print()


if __name__ == "__main__":
    run_experiment()
