"""
THE HEART OF THE PAPER.

Monte Carlo Information Gain Step Scorer.

For each reasoning step, we estimate:
  Score(step_i) = P(correct | prefix + step_i) - P(correct | prefix)

This is measured by sampling K completions from each state
and checking how many lead to the correct answer.

Complexity: O(N * K) where N = number of steps, K = samples per step
This is O(N) when K is constant -- the paper's key contribution.

Compare to naive approach:
- Human annotation: O(N * human_time) -- doesn't scale
- Full MCTS: O(N log N * samples) -- expensive
- This method: O(N * K) = O(N) -- scales linearly
"""

from __future__ import annotations
import time
import re
from dataclasses import dataclass
from typing import List, Tuple
import anthropic
from config import ANTHROPIC_API_KEY

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


@dataclass
class StepScore:
    step_index: int
    step_text: str
    score: float           # information gain = delta P(correct)
    p_correct_before: float  # P(correct) before this step
    p_correct_after: float   # P(correct) after this step
    k_samples: int
    compute_time_ms: int


@dataclass
class SolutionAnalysis:
    problem_id: str
    problem_text: str
    steps: List[str]
    step_scores: List[StepScore]
    final_answer: str
    is_correct: bool
    worst_step_index: int    # step with lowest score (most harmful)
    best_step_index: int     # step with highest score (most helpful)
    avg_score: float
    compute_time_ms: int


class MonteCarloStepScorer:
    """
    Implements the paper's Monte Carlo information gain scoring.

    Algorithm:
    1. Given problem P and reasoning prefix up to step i
    2. Sample K completions from current state -> measure P(correct before)
    3. Add step i+1 to prefix
    4. Sample K completions from new state -> measure P(correct after)
    5. Score = P(correct after) - P(correct before)

    Steps with positive scores help. Steps with negative scores hurt.
    """

    def __init__(self, k_samples: int = 8):
        self.k_samples = k_samples  # Monte Carlo samples per step
        self.api_calls = 0
        self.total_compute_ms = 0

    def estimate_p_correct(
        self,
        problem: str,
        prefix: str,
        correct_answer: str,
        k: int = None,
    ) -> float:
        """
        Sample K completions from current state.
        Return fraction that reach the correct answer.
        This is P(correct | current prefix).
        """
        if k is None:
            k = self.k_samples

        correct_count = 0

        for _ in range(k):
            try:
                prompt = f"""Problem: {problem}

Reasoning so far:
{prefix}

Continue reasoning and give the final numerical answer.
End your response with: ANSWER: [number]"""

                msg = client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=300,
                    temperature=0.8,  # temperature > 0 for diverse sampling
                    messages=[{"role": "user", "content": prompt}]
                )
                self.api_calls += 1

                response = msg.content[0].text

                # Extract answer
                if self._check_answer(response, correct_answer):
                    correct_count += 1

            except Exception:
                pass

        return correct_count / max(k, 1)

    def score_steps(
        self,
        problem: dict,
        steps: List[str],
    ) -> SolutionAnalysis:
        """
        Score each step using Monte Carlo information gain.
        Main method -- implements the paper's O(N) algorithm.
        """
        start_total = time.time()

        problem_text = problem["problem"]
        correct_answer = problem["answer"]
        problem_id = problem["id"]

        step_scores = []
        prefix = ""

        # Score each step
        for i, step in enumerate(steps):
            start_step = time.time()

            # P(correct) BEFORE adding this step
            p_before = self.estimate_p_correct(
                problem_text, prefix, correct_answer, k=self.k_samples
            )

            # Add the step to prefix
            new_prefix = prefix + f"\nStep {i+1}: {step}" if prefix else f"Step {i+1}: {step}"

            # P(correct) AFTER adding this step
            p_after = self.estimate_p_correct(
                problem_text, new_prefix, correct_answer, k=self.k_samples
            )

            # Information gain = delta P(correct)
            score = p_after - p_before

            step_ms = int((time.time() - start_step) * 1000)
            self.total_compute_ms += step_ms

            step_scores.append(StepScore(
                step_index=i,
                step_text=step,
                score=score,
                p_correct_before=p_before,
                p_correct_after=p_after,
                k_samples=self.k_samples,
                compute_time_ms=step_ms,
            ))

            # Update prefix
            prefix = new_prefix

            print(f"      Step {i+1}: score={score:+.3f} "
                  f"(P_before={p_before:.2f} -> P_after={p_after:.2f})")

        # Determine if final solution is correct
        # Use the final P(correct) from MC scoring — if the last step's
        # p_correct_after >= 0.5, the solution likely reaches the right answer.
        # This is more reliable than string matching on step text.
        final_answer = steps[-1] if steps else ""
        if step_scores:
            final_p = step_scores[-1].p_correct_after
            is_correct = final_p >= 0.5
        else:
            is_correct = self._check_answer(" ".join(steps), correct_answer)

        # Find best and worst steps
        worst_idx = min(range(len(step_scores)), key=lambda i: step_scores[i].score)
        best_idx = max(range(len(step_scores)), key=lambda i: step_scores[i].score)
        avg_score = sum(s.score for s in step_scores) / max(len(step_scores), 1)

        total_ms = int((time.time() - start_total) * 1000)

        return SolutionAnalysis(
            problem_id=problem_id,
            problem_text=problem_text,
            steps=steps,
            step_scores=step_scores,
            final_answer=final_answer,
            is_correct=is_correct,
            worst_step_index=worst_idx,
            best_step_index=best_idx,
            avg_score=avg_score,
            compute_time_ms=total_ms,
        )

    def _check_answer(self, response: str, correct_answer: str) -> bool:
        """
        Check if response contains the correct answer.
        Handles numeric answers with tolerance.
        """
        # Extract ANSWER: marker if present
        answer_match = re.search(r'ANSWER:\s*([^\n]+)', response, re.IGNORECASE)
        if answer_match:
            response_answer = answer_match.group(1).strip()
        else:
            response_answer = response

        # Try numeric comparison with tolerance
        try:
            # Extract number from correct answer
            correct_nums = re.findall(r'-?\d+\.?\d*', correct_answer)
            response_nums = re.findall(r'-?\d+\.?\d*', response_answer)

            if correct_nums and response_nums:
                correct_val = float(correct_nums[0])
                response_val = float(response_nums[0])

                # Tolerance: 1% or 0.01 absolute
                tolerance = max(abs(correct_val) * 0.01, 0.01)
                return abs(correct_val - response_val) <= tolerance
        except (ValueError, IndexError):
            pass

        # String matching fallback
        correct_clean = correct_answer.lower().strip()
        response_clean = response.lower().strip()
        return correct_clean in response_clean
