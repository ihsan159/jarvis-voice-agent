import pytest

from jarvis.tools.memory_tools import memory_tools
from jarvis.tools.pdf_tools import pdf_tools
from jarvis.tools.system_tools import system_tools


def by_name(tools):
    return {t.name: t for t in tools}


@pytest.fixture
def docs(tmp_path):
    import pymupdf as fitz

    doc = fitz.open()
    for text in ["Introduction to JARVIS", "The arc reactor powers the suit", "Conclusion"]:
        doc.new_page().insert_text((72, 72), text)
    doc.save(tmp_path / "manual.pdf")
    doc.close()
    return tmp_path


def test_pdf_list_read_search(docs):
    t = by_name(pdf_tools(docs))
    assert t["list_documents"].handler() == "manual.pdf"
    text = t["read_pdf"].handler(path="manual.pdf", start_page=2, end_page=2)
    assert "3 pages" in text and "arc reactor" in text and "Introduction" not in text
    assert "page 2" in t["search_pdf"].handler(path="manual.pdf", query="ARC REACTOR")
    assert "not found" in t["search_pdf"].handler(path="manual.pdf", query="vibranium")


def test_pdf_rejects_non_pdf_and_missing(docs):
    t = by_name(pdf_tools(docs))
    with pytest.raises(ValueError):
        t["read_pdf"].handler(path="notes.txt")
    with pytest.raises(FileNotFoundError):
        t["read_pdf"].handler(path="missing.pdf")


def test_memory_tools(memory):
    t = by_name(memory_tools(memory))
    assert "fact #1" in t["remember_fact"].handler(fact="User lives in Kerala")
    assert "Kerala" in t["recall_memory"].handler(query="kerala")
    assert t["forget_fact"].handler(fact_id=1) == "Deleted."
    assert "Nothing found" in t["recall_memory"].handler(query="kerala")


def test_system_tools_confirmation_flags_and_guards():
    launched, opened = [], []
    t = by_name(system_tools({"notepad": "notepad.exe"}, launcher=launched.append, url_opener=opened.append))
    assert t["open_url"].requires_confirmation and t["open_application"].requires_confirmation
    assert not t["get_datetime"].requires_confirmation
    assert t["open_application"].summary({"name": "notepad"}) == "launch the application 'notepad'"

    t["open_application"].handler(name="Notepad")
    assert launched == ["notepad.exe"]
    with pytest.raises(ValueError):
        t["open_application"].handler(name="powershell")

    t["open_url"].handler(url="https://example.com")
    assert opened == ["https://example.com"]
    with pytest.raises(ValueError):
        t["open_url"].handler(url="file:///C:/Windows/System32")
