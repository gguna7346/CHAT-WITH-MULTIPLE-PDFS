from types import SimpleNamespace

from main import build_citation_sources, format_answer_with_citations


def test_build_citation_sources_uses_page_metadata():
    docs = [
        SimpleNamespace(
            page_content="The project goals include launching the new dashboard in Q4.",
            metadata={
                "source": "policy.pdf",
                "page_number": 7,
                "page_description": "Project goals and launch plan",
            },
        )
    ]

    citations = build_citation_sources(docs)

    assert citations[0]["source"] == "policy.pdf"
    assert citations[0]["page_number"] == 7
    assert "Project goals" in citations[0]["description"]


def test_format_answer_with_citations_appends_sources():
    answer = "The launch plan is on schedule."
    docs = [
        SimpleNamespace(
            page_content="The launch plan is on schedule.",
            metadata={
                "source": "policy.pdf",
                "page_number": 7,
                "page_description": "Launch plan summary",
            },
        )
    ]

    formatted = format_answer_with_citations(answer, docs)

    assert "The launch plan is on schedule." in formatted
    assert "[1]" in formatted
    assert "policy.pdf" in formatted
    assert "Page 7" in formatted
