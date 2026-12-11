def test_facts_roundtrip(memory):
    fid = memory.add_fact("User's name is Jafry")
    memory.add_fact("User prefers metric units")
    assert [f.text for f in memory.search_facts("what is my name")] == ["User's name is Jafry"]
    assert len(memory.list_facts()) == 2
    assert memory.delete_fact(fid) is True
    assert memory.delete_fact(fid) is False


def test_empty_fact_rejected(memory):
    import pytest

    with pytest.raises(ValueError):
        memory.add_fact("   ")


def test_messages_recent_and_search(memory):
    c1 = memory.new_conversation()
    memory.add_message(c1, "user", "hello there")
    memory.add_message(c1, "assistant", "hi")
    c2 = memory.new_conversation()
    memory.add_message(c2, "user", "new chat")
    assert [m["content"] for m in memory.recent_messages(10)] == ["hello there", "hi", "new chat"]
    assert [m["content"] for m in memory.recent_messages(10, exclude_conversation=c2)] == ["hello there", "hi"]
    assert memory.recent_messages(1)[0]["content"] == "new chat"
    assert memory.search_messages("hello")[0]["role"] == "user"


def test_file_db_persists(tmp_path):
    from jarvis.memory.store import MemoryStore

    path = tmp_path / "sub" / "j.db"
    s = MemoryStore(path)
    s.add_fact("persisted")
    s.close()
    assert MemoryStore(path).list_facts()[0].text == "persisted"
