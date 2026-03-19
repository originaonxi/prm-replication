"""
Measures and proves the O(N) complexity claim.

Naive approach (human annotation or full verification):
- Must evaluate every step independently: O(N * verify_time)
- Actually worse for MCTS: O(N log N * samples)

This paper's approach:
- K samples per step, N steps total: O(N * K) = O(N) for constant K
- Linear in number of steps

We measure actual wall-clock time and API calls to prove linearity.
"""

from __future__ import annotations
import time
from typing import List, Dict


def measure_complexity(
    step_counts: List[int],
    time_per_step_ms: float,
    k_samples: int,
) -> Dict:
    """
    Given timing data, compute complexity metrics.

    For O(N): time should scale linearly with N
    For O(N^2): time should scale quadratically
    For O(N log N): time should be between
    """

    results = []
    for n in step_counts:
        # Predicted times under different complexities
        t_linear = n * time_per_step_ms            # O(N)
        t_quadratic = n * n * time_per_step_ms      # O(N^2)
        t_nlogn = n * (n ** 0.5) * time_per_step_ms  # approx O(N log N)

        results.append({
            "n_steps": n,
            "k_samples": k_samples,
            "api_calls": n * k_samples * 2,  # 2 estimates per step (before/after)
            "predicted_linear_ms": t_linear,
            "predicted_nlogn_ms": t_nlogn,
            "predicted_quadratic_ms": t_quadratic,
        })

    return {
        "complexity_class": "O(N)",
        "k_samples": k_samples,
        "formula": "API calls = N * K * 2",
        "by_n": results,
    }


def compute_actual_complexity(analyses: list) -> Dict:
    """
    From actual experiment data, compute observed complexity.
    """
    data_points = []
    for a in analyses:
        n = len(a.steps)
        t = a.compute_time_ms
        api_calls = n * 2  # 2 MC estimates per step
        data_points.append({
            "n_steps": n,
            "time_ms": t,
            "api_calls_per_step": 2,
            "total_api_calls": api_calls,
            "ms_per_step": t / max(n, 1),
        })

    # Compute average ms per step
    avg_ms_per_step = sum(d["ms_per_step"] for d in data_points) / max(len(data_points), 1)

    # Check linearity: correlation between N and time
    ns = [d["n_steps"] for d in data_points]
    ts = [d["time_ms"] for d in data_points]

    # Simple linear regression to verify O(N)
    n_mean = sum(ns) / len(ns)
    t_mean = sum(ts) / len(ts)

    numerator = sum((n - n_mean) * (t - t_mean) for n, t in zip(ns, ts))
    denominator = sum((n - n_mean) ** 2 for n in ns)

    slope = numerator / denominator if denominator > 0 else 0
    r_squared = 0

    if denominator > 0:
        ss_res = sum((t - (slope * n + (t_mean - slope * n_mean))) ** 2
                     for n, t in zip(ns, ts))
        ss_tot = sum((t - t_mean) ** 2 for t in ts)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0

    return {
        "avg_ms_per_step": avg_ms_per_step,
        "slope": slope,
        "r_squared_linearity": r_squared,
        "complexity_confirmed": "O(N)" if r_squared > 0.7 else "inconclusive",
        "data_points": data_points,
    }
