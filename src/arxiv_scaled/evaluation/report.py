"""Machine-readable result files."""

import json
import platform
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

_PACKAGES = (
    "arxiv-scaled",
    "fastembed",
    "onnxruntime",
    "onnxruntime-directml",
    "numpy",
    "scikit-learn",
    "httpx",
)


def package_versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


def save_result(
    directory: Path,
    name: str,
    *,
    command: str,
    seed: int,
    dataset: dict[str, Any],
    results: dict[str, Any],
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    content = {
        "date": datetime.now(UTC).date().isoformat(),
        "command": command,
        "seed": seed,
        "versions": package_versions(),
        "dataset": dataset,
        "results": results,
    }
    path.write_text(json.dumps(content, indent=2, default=str) + "\n", encoding="utf-8")
    return path
