"""Shared structured result base class for mlquality reports and sub-results."""

from __future__ import annotations

import json
from typing import Any

from mlquality.utils.validators import to_serializable


class BaseResult:
    """Base mixin providing consistent serialization and display helpers."""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        raise NotImplementedError

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the result into a formatted JSON string."""
        return json.dumps(to_serializable(self.to_dict()), indent=indent)

    def summary(self) -> str:
        """Return a human-readable plain-text summary."""
        raise NotImplementedError

    def show(self) -> None:
        """Print the human-readable summary to standard output."""
        print(self.summary())

    def __str__(self) -> str:
        return self.summary()
