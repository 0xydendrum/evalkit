"""Smoke test 1: Inspect -> llama-server (OpenAI-compatible) with native tool calling.

No sandbox needed: the tool is plain Python. Passes when the model calls add() and
answers 42.

Run (see run_smoke.sh): inspect eval smoke_model.py --model openai-api/llamacpp/local
"""
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import includes
from inspect_ai.solver import generate, system_message, use_tools
from inspect_ai.tool import tool


@tool
def add():
    async def execute(x: int, y: int) -> int:
        """Add two integers.

        Args:
            x: First integer.
            y: Second integer.

        Returns:
            The sum of x and y.
        """
        return x + y

    return execute


@task
def smoke_model():
    return Task(
        dataset=[Sample(input="Use the add tool to compute 17 + 25, then reply with just the number.",
                        target="42")],
        solver=[system_message("You must use the provided tools for arithmetic."),
                use_tools(add()), generate()],
        scorer=includes(),
    )
