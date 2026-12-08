from public_policy_intelligence.retrieval import EvidenceIndex


def make_index():
    return EvidenceIndex(
        [
            {"id": "a", "text": "Recife saúde health"},
            {"id": "b", "text": "Recife educação education"},
            {"id": "c", "text": "Manaus saúde health"},
        ]
    )


def test_relevant_document():
    result = make_index().search("Recife saúde")
    assert result[0]["evidence"]["id"] == "a"


def test_accent_normalization():
    index = make_index()
    assert index.search("saúde") == index.search("saude")


def test_english_query():
    result = make_index().search("Recife education")
    assert result[0]["evidence"]["id"] == "b"


def test_empty_query():
    assert make_index().search("") == []


def test_unknown_vocabulary():
    assert make_index().search("zzzzzzzzzzzz") == []


def test_result_limit():
    assert len(make_index().search("Recife", limit=1)) == 1
