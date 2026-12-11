"""PDF tools backed by PyMuPDF."""

from __future__ import annotations

from pathlib import Path

from jarvis.tools.base import Tool, schema

MAX_CHARS = 40_000


def _resolve(path: str, docs_dir: Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = docs_dir / p
    if p.suffix.lower() != ".pdf":
        raise ValueError("only .pdf files are supported")
    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    return p


def extract_pages(path: Path, start: int = 1, end: int | None = None) -> list[tuple[int, str]]:
    import pymupdf

    with pymupdf.open(path) as doc:
        last = min(end or doc.page_count, doc.page_count)
        return [(i, doc[i - 1].get_text("text")) for i in range(max(start, 1), last + 1)]


def pdf_tools(docs_dir: str | Path) -> list[Tool]:
    docs_dir = Path(docs_dir)

    def list_documents() -> str:
        docs_dir.mkdir(parents=True, exist_ok=True)
        names = sorted(p.name for p in docs_dir.glob("*.pdf"))
        return "\n".join(names) if names else f"No PDFs in {docs_dir}."

    def read_pdf(path: str, start_page: int = 1, end_page: int | None = None) -> str:
        import pymupdf

        p = _resolve(path, docs_dir)
        with pymupdf.open(p) as doc:
            total = doc.page_count
        pages = extract_pages(p, start_page, end_page)
        out = f"{p.name}: {total} pages. Showing {pages[0][0] if pages else 0}-{pages[-1][0] if pages else 0}.\n"
        for num, text in pages:
            out += f"\n--- page {num} ---\n{text.strip()}"
            if len(out) > MAX_CHARS:
                out = out[:MAX_CHARS] + (
                    f"\n[truncated at page {num}; call read_pdf again with start_page={num + 1}]"
                )
                break
        return out

    def search_pdf(path: str, query: str) -> str:
        p = _resolve(path, docs_dir)
        q = query.lower()
        hits = []
        for num, text in extract_pages(p):
            low = text.lower()
            idx = low.find(q)
            if idx >= 0:
                snippet = " ".join(text[max(0, idx - 200) : idx + 300].split())
                hits.append(f"page {num}: ...{snippet}...")
        return "\n".join(hits[:15]) if hits else f"'{query}' not found in {p.name}."

    return [
        Tool(
            "list_documents",
            "List the PDF files available in the user's documents folder.",
            schema({}),
            list_documents,
        ),
        Tool(
            "read_pdf",
            "Extract text from a PDF (file name in the documents folder, or absolute path). "
            "Read in page ranges for long documents.",
            schema(
                {
                    "path": {"type": "string"},
                    "start_page": {"type": "integer", "description": "1-based, default 1"},
                    "end_page": {"type": "integer", "description": "inclusive, default last"},
                },
                required=["path"],
            ),
            read_pdf,
        ),
        Tool(
            "search_pdf",
            "Find the pages of a PDF that mention a phrase, with snippets.",
            schema({"path": {"type": "string"}, "query": {"type": "string"}}),
            search_pdf,
        ),
    ]
