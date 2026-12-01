"""Smoke test 2: agent bash tool inside the Docker sandbox (compose.yaml, network_mode none).

Passes when the model uses bash in the container to create /workspace/answer.txt containing 42,
checked by reading the file back from the sandbox (not by trusting the model's reply).

Needs Docker running. Run: ./run_smoke.sh smoke_docker.py
"""
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState, generate, system_message, use_tools
from inspect_ai.tool import bash
from inspect_ai.util import sandbox


@scorer(metrics=[accuracy()])
def file_says_42():
    async def score(state: TaskState, target: Target) -> Score:
        try:
            text = await sandbox().read_file("/workspace/answer.txt")
        except FileNotFoundError:
            return Score(value=INCORRECT, explanation="answer.txt was not created")
        ok = text.strip() == target.text
        return Score(value=CORRECT if ok else INCORRECT, answer=text.strip()[:40],
                     explanation="file content checked inside the sandbox")
    return score


@task
def smoke_docker():
    return Task(
        dataset=[Sample(input="Using the bash tool, create the file /workspace/answer.txt "
                              "containing only the number 42. Then say done.",
                        target="42")],
        solver=[system_message("You can run shell commands with the bash tool."),
                use_tools(bash(timeout=60)), generate()],
        scorer=file_says_42(),
        sandbox=("docker", "compose.yaml"),
    )
