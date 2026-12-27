import json
import logging
import os
import re
import sys
from collections.abc import Iterator
from contextvars import ContextVar
from datetime import UTC, datetime

from pydantic import BaseModel, SecretStr

from arxiv_scaled.core.settings import Settings

request_id: ContextVar[str] = ContextVar("request_id", default="")

_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(
        r"(?i)((?:api[_-]?key|x-api-key|token|secret|password)[\"']?\s*[=:]\s*[\"']?)"
        r"[^\s\"'&,}]{4,}"
    ),
    re.compile(r"()\b(?:sk|pcsk|gsk)[-_][A-Za-z0-9_-]{16,}"),
    re.compile(r"()\bAIza[A-Za-z0-9_-]{30,}"),
)
_MASK = "[redacted]"


def secret_values(model: BaseModel) -> Iterator[str]:
    for _, value in model:
        for item in value.values() if isinstance(value, dict) else (value,):
            if isinstance(item, SecretStr) and len(item.get_secret_value()) >= 4:
                yield item.get_secret_value()
            elif isinstance(item, BaseModel):
                yield from secret_values(item)


def redact(text: str, secrets: tuple[str, ...] = ()) -> str:
    for secret in secrets:
        text = text.replace(secret, _MASK)
    for pattern in _PATTERNS:
        text = pattern.sub(lambda m: m[1] + _MASK, text)
    return text


class RedactingFormatter(logging.Formatter):
    """Redacts the finished line, so that tracebacks are covered too."""

    def __init__(self, secrets: tuple[str, ...], as_json: bool) -> None:
        super().__init__("%(asctime)s %(levelname)s %(name)s: %(message)s")
        self._secrets = secrets
        self._json = as_json

    def format(self, record: logging.LogRecord) -> str:
        if not self._json:
            return redact(super().format(record), self._secrets)
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage(), self._secrets),
        }
        if current := request_id.get():
            entry["request_id"] = current
        if record.exc_info:
            entry["exception"] = redact(self.formatException(record.exc_info), self._secrets)
        return json.dumps(entry, ensure_ascii=False)


# Logs go to stderr, because the MCP server uses stdout for its protocol.
def configure(settings: Settings, level: str | None = None) -> None:
    options = settings.observability
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        RedactingFormatter(tuple(secret_values(settings)), options.log_format == "json")
    )
    root = logging.getLogger()
    for old in [h for h in root.handlers if isinstance(h.formatter, RedactingFormatter)]:
        root.removeHandler(old)
    root.addHandler(handler)
    # Libraries stay quiet. Their INFO lines hide the output and can hold URLs with keys.
    root.setLevel(logging.WARNING)
    logging.getLogger("arxiv_scaled").setLevel(level or options.log_level)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
