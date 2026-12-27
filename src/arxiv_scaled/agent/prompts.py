from functools import cache
from importlib.resources import files
from string import Template

from arxiv_scaled.core.models import LLMRequest, LLMTask, Message

PROMPT_VERSION = "v1"


@cache
def _load(name: str) -> tuple[Template, Template]:
    path = files("arxiv_scaled.agent") / "prompts" / PROMPT_VERSION / f"{name}.txt"
    system, user = path.read_text(encoding="utf-8").split("\n---\n", 1)
    return Template(system.strip()), Template(user.strip())


# The values go into the user message only. Callers escape them first.
def render(name: str, task: LLMTask, max_tokens: int = 1024, **values: str) -> LLMRequest:
    system, user = _load(name)
    return LLMRequest(
        messages=(
            Message(role="system", content=system.substitute()),
            Message(role="user", content=user.substitute(values)),
        ),
        task=task,
        max_tokens=max_tokens,
    )
