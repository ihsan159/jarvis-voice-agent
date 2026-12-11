"""Tools that let JARVIS remember and recall things across sessions."""

from __future__ import annotations

from jarvis.memory.store import MemoryStore
from jarvis.tools.base import Tool, schema


def memory_tools(store: MemoryStore) -> list[Tool]:
    def remember(fact: str) -> str:
        fact_id = store.add_fact(fact)
        return f"Saved as fact #{fact_id}."

    def recall(query: str) -> str:
        facts = store.search_facts(query)
        past = store.search_messages(query, limit=5)
        lines = [f"Fact #{f.id}: {f.text}" for f in facts]
        lines += [f"[{m['created_at']}] {m['role']}: {m['content'][:300]}" for m in past]
        return "\n".join(lines) if lines else "Nothing found in memory for that."

    def forget(fact_id: int) -> str:
        return "Deleted." if store.delete_fact(int(fact_id)) else f"No fact #{fact_id}."

    return [
        Tool(
            "remember_fact",
            "Save a durable fact about the user or their preferences to long-term memory "
            "(e.g. 'User's name is Jafry', 'User prefers metric units'). Use when the user "
            "shares something worth remembering or says 'remember ...'.",
            schema({"fact": {"type": "string", "description": "One self-contained fact."}}),
            remember,
        ),
        Tool(
            "recall_memory",
            "Search long-term memory (saved facts and past conversations) by keywords.",
            schema({"query": {"type": "string"}}),
            recall,
        ),
        Tool(
            "forget_fact",
            "Delete a saved fact by its number, when the user asks to forget it.",
            schema({"fact_id": {"type": "integer"}}),
            forget,
        ),
    ]
