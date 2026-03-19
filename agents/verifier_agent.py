"""
Verifier Agent: Claude checks if a step is logically correct.
Used as ground truth comparison for our MC scoring.
"""

from __future__ import annotations
import anthropic
from config import ANTHROPIC_API_KEY

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def verify_step(
    problem: str,
    previous_steps: list[str],
    current_step: str,
) -> dict:
    """
    Have Claude judge if this step is correct given what came before.
    Returns {correct: bool, confidence: float, explanation: str}
    """

    prefix = "\n".join(f"Step {i+1}: {s}"
                       for i, s in enumerate(previous_steps))

    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=150,
        messages=[{
            "role": "user",
            "content": f"""Problem: {problem}

Previous steps:
{prefix if prefix else "(none)"}

Current step to verify:
"{current_step}"

Is this step mathematically correct given the previous steps?
Reply with exactly: CORRECT or INCORRECT, then one sentence explanation."""
        }]
    )

    text = msg.content[0].text.strip()
    is_correct = text.upper().startswith("CORRECT")

    return {
        "correct": is_correct,
        "explanation": text,
    }
