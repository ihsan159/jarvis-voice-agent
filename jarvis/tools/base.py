"""Tool framework: a Tool couples a provider-neutral spec with a Python handler.
Tools flagged ``requires_confirmation`` never run unless the user says yes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from jarvis.providers.base import ToolSpec


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., str]
    requires_confirmation: bool = False
    # Human-readable summary shown when asking for confirmation.
    describe: Callable[[dict[str, Any]], str] | None = None

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.input_schema)

    def summary(self, args: dict[str, Any]) -> str:
        if self.describe:
            return self.describe(args)
        return f"{self.name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"


def schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required if required is not None else list(properties),
        "additionalProperties": False,
    }


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)
