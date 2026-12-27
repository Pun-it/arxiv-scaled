class ArxivScaledError(Exception):
    def __init__(self, fault: str, action: str) -> None:
        super().__init__(f"{fault} {action}")
        self.fault = fault
        self.action = action


class ConfigError(ArxivScaledError):
    pass


class UnknownComponentError(ConfigError):
    pass


class ComponentUnavailableError(ConfigError):
    pass


class MissingDependencyError(ConfigError):
    def __init__(self, package: str, extra: str) -> None:
        super().__init__(
            f"The package '{package}' is not installed.",
            f"Install it with: uv sync --extra {extra}",
        )
        self.extra = extra


class NotFoundError(ArxivScaledError):
    pass


class SourceError(ArxivScaledError):
    pass


class UnsafeURLError(SourceError):
    pass


class DownloadLimitError(SourceError):
    pass


class CreditBudgetError(SourceError):
    pass


class ParseError(ArxivScaledError):
    pass


class StorageError(ArxivScaledError):
    pass


class LLMError(ArxivScaledError):
    pass


class LLMOutputError(LLMError):
    pass


class BudgetExceededError(LLMError):
    pass
