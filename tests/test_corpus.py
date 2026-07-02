from agentdesk.tools.corpus import Corpus

DOCS = {
    "battery.md": "# Battery basics\nLithium-ion round-trip efficiency is about ninety percent.",
    "policy.md": "# Policy\nInvestment tax credits lower the upfront cost of storage projects.",
    "grid.md": "# Grid\nInterconnection queues can exceed three years and block deployment.",
}


def test_search_ranks_the_relevant_document_first():
    corpus = Corpus(DOCS)
    top = corpus.search("what is lithium-ion efficiency", k=1)
    assert top[0].doc_id == "battery.md"
    assert top[0].score > 0


def test_search_ignores_documents_with_no_overlap():
    corpus = Corpus(DOCS)
    results = corpus.search("interconnection queue delays", k=3)
    assert results[0].doc_id == "grid.md"
    assert all(p.score > 0 for p in results)


def test_titles_come_from_first_heading():
    corpus = Corpus(DOCS)
    listing = {d["doc_id"]: d["title"] for d in corpus.list_documents()}
    assert listing["policy.md"] == "Policy"
