"""Composition root: builds an Agent with all tools from Settings."""

from __future__ import annotations

from jarvis.agent.loop import Agent, ConfirmFn, deny_all
from jarvis.config import Settings
from jarvis.memory.store import MemoryStore
from jarvis.providers.base import LLMProvider
from jarvis.providers.registry import create_llm
from jarvis.tools.base import ToolRegistry
from jarvis.tools.memory_tools import memory_tools
from jarvis.tools.pdf_tools import pdf_tools
from jarvis.tools.system_tools import system_tools


def build_tools(settings: Settings, memory: MemoryStore) -> ToolRegistry:
    return ToolRegistry(
        memory_tools(memory) + pdf_tools(settings.docs_dir) + system_tools(settings.app_allowlist)
    )


def build_agent(
    settings: Settings,
    confirm: ConfirmFn = deny_all,
    llm: LLMProvider | None = None,
    memory: MemoryStore | None = None,
) -> Agent:
    memory = memory or MemoryStore(settings.db_path)
    return Agent(
        llm=llm or create_llm(settings),
        tools=build_tools(settings, memory),
        memory=memory,
        confirm=confirm,
        history_turns=settings.history_turns,
    )
