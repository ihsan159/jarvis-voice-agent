"""Provider interfaces. Every concrete STT / LLM / TTS engine implements one of these,
so engines can be swapped through configuration without touching the agent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------- speech-to-text
class STTProvider(ABC):
    """Turns mono float32 audio into text."""

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str: ...


# ---------------------------------------------------------------- text-to-speech
@dataclass
class SpeechAudio:
    samples: np.ndarray  # int16 mono
    sample_rate: int


class TTSProvider(ABC):
    """Turns text into audio samples."""

    @abstractmethod
    def synthesize(self, text: str) -> SpeechAudio: ...


# ---------------------------------------------------------------- language model
@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ToolResult:
    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass
class ToolSpec:
    """Provider-neutral tool description (JSON Schema for inputs)."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    # Provider-native assistant message to append to history unchanged.
    native_message: Any = None


class LLMProvider(ABC):
    """Chat model with tool calling. History is kept in the provider's native
    message format; the agent only builds messages through these helpers."""

    @abstractmethod
    def generate(
        self, system: str, messages: list[Any], tools: list[ToolSpec]
    ) -> LLMResponse: ...

    @abstractmethod
    def user_message(self, text: str) -> Any: ...

    @abstractmethod
    def assistant_text_message(self, text: str) -> Any: ...

    @abstractmethod
    def tool_results_message(self, results: list[ToolResult]) -> Any: ...
