from importlib import import_module
from types import ModuleType

from arxiv_scaled.core.errors import MissingDependencyError


def require(module: str, extra: str) -> ModuleType:
    try:
        return import_module(module)
    except ModuleNotFoundError as error:
        if error.name and module.startswith(error.name):
            raise MissingDependencyError(module, extra) from error
        raise
