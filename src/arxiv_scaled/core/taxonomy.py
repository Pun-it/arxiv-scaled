import json
from functools import cache
from importlib import resources

from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.models import Model


class Category(Model):
    code: str
    name: str
    group: str
    description: str


@cache
def load_taxonomy() -> dict[str, Category]:
    text = resources.files(__package__).joinpath("taxonomy.json").read_text(encoding="utf-8")
    return {code: Category(code=code, **entry) for code, entry in json.loads(text).items()}


def check_categories(codes: tuple[str, ...]) -> tuple[str, ...]:
    unknown = [code for code in codes if code not in load_taxonomy()]
    if unknown:
        raise ConfigError(
            f"Unknown arXiv category: {', '.join(unknown)}.",
            "Use an official code such as cs.LG. See https://arxiv.org/category_taxonomy.",
        )
    return codes
