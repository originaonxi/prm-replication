"""
Solver Agent: Claude generates step-by-step solutions.
Each step is clearly numbered and separated.
This gives us the reasoning chain to score.
"""

from __future__ import annotations
import re
import anthropic
from config import ANTHROPIC_API_KEY

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def solve_problem(problem: dict) -> list[str]:
    """
    Generate a step-by-step solution.
    Returns list of individual steps.
    """

    msg = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        messages=[{
            "role": "user",
            "content": f"""Solve this problem step by step.

Problem: {problem['problem']}

Format your response as numbered steps:
Step 1: [first reasoning step]
Step 2: [second reasoning step]
...
Step N: [final answer - must include the numerical value]

Be precise. Each step should contain exactly one logical operation.
The final step must clearly state the answer."""
        }]
    )

    response = msg.content[0].text

    # Parse numbered steps
    steps = []
    pattern = r'Step\s+\d+:\s*(.+?)(?=Step\s+\d+:|$)'
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)

    for match in matches:
        step = match.strip().replace('\n', ' ')
        step = re.sub(r'\s+', ' ', step)
        if step:
            steps.append(step)

    # Fallback: split by newlines if no numbered steps found
    if not steps:
        lines = [l.strip() for l in response.split('\n') if l.strip()]
        steps = lines[:8]

    return steps
