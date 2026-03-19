"""Prints final results table from saved experiment JSON."""

import json
import os
import glob


def load_latest():
    files = glob.glob("results/experiment_*.json")
    if not files:
        return None
    with open(max(files)) as f:
        return json.load(f)


def print_table(data):
    print()
    print("=" * 70)
    print("  PRM REPLICATION -- RESULTS")
    print("=" * 70)
    print()

    m = data["metrics"]
    c = data["correlation"]
    d = data["distribution"]
    cx = data["complexity"]

    print(f"  Problems solved:    {m['correct_solutions']}/{m['total_problems']} "
          f"({m['accuracy']:.1f}% accuracy)")
    print(f"  Steps scored:       {m['total_steps_scored']} total")
    print(f"  Positive steps:     {m['positive_steps']} "
          f"({100-m['pct_negative_steps']:.1f}%)")
    print(f"  Negative steps:     {m['negative_steps']} "
          f"({m['pct_negative_steps']:.1f}%)")
    print()
    print(f"  CLAIM 1: Bad steps -> wrong answers")
    print(f"  Acc with bad step:  {c['accuracy_with_bad_step']*100:.1f}%")
    print(f"  Acc without bad:    {c['accuracy_without_bad_step']*100:.1f}%")
    print(f"  Gap:               {c['accuracy_difference']*100:+.1f}%  "
          f"{'SUPPORTED' if c['claim_supported'] else 'NOT SUPPORTED'}")
    print()
    print(f"  CLAIM 2: Correct solutions have higher step scores")
    print(f"  Correct solutions:  {d['avg_step_score_correct_solutions']:+.4f}")
    print(f"  Incorrect:          {d['avg_step_score_incorrect_solutions']:+.4f}")
    print(f"  Gap:               {d['score_gap']:+.4f}  "
          f"{'SUPPORTED' if d['claim_supported'] else 'NOT SUPPORTED'}")
    print()
    print(f"  CLAIM 3: O(N) complexity")
    print(f"  R^2 linearity:     {cx['r_squared_linearity']:.3f}")
    print(f"  Confirmed:         {cx['complexity_confirmed']}")
    print()

    # Per-problem detail
    print("-" * 70)
    print("  PER-PROBLEM DETAIL")
    print("-" * 70)
    print(f"  {'ID':<12} {'Correct':<10} {'Steps':<7} {'Avg Score':<12} {'Worst':<10} {'Best':<10}")
    print(f"  {'-'*12} {'-'*10} {'-'*7} {'-'*12} {'-'*10} {'-'*10}")
    for p in data["per_problem"]:
        correct_str = "YES" if p["is_correct"] else "NO"
        print(f"  {p['problem_id']:<12} {correct_str:<10} {p['n_steps']:<7} "
              f"{p['avg_score']:+.4f}      {p['worst_step_score']:+.3f}     {p['best_step_score']:+.3f}")
    print()


if __name__ == "__main__":
    data = load_latest()
    if data:
        print_table(data)
    else:
        print("No results found. Run python3 run_experiment.py first.")
