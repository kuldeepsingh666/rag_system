from conftest import vector
from rag_system.search import KeywordIndex, SearchIndex, fuse, tokenize
from rag_system.store import StoredChunk


def test_tokenize_folds_case_plurals_and_stopwords() -> None:
    assert tokenize("The Contracts of TechVenture") == ["contract", "techventure"]
    assert tokenize("business class") == ["business", "class"]


def test_rare_words_outrank_common_ones() -> None:
    index = KeywordIndex(["report revenue", "report costs", "report staff", "report zebra"])
    assert index.search("zebra report", 4)[0] == 3


def test_keyword_search_ignores_texts_without_a_match() -> None:
    assert KeywordIndex(["apples", "pears"]).search("plums", 5) == []


def test_vector_search_finds_the_closest_first() -> None:
    chunks = [StoredChunk("d", "d.txt", "", str(n), 0, 1) for n in range(3)]
    vectors = [vector(1, 0).tobytes(), vector(0, 1).tobytes(), vector(0.6, 0.8).tobytes()]
    index = SearchIndex(0, chunks, vectors)
    assert index.by_vector(vector(0, 1), 5) == [1, 2, 0]
    assert index.by_vector(vector(0, 1), 1) == [1]


def test_empty_indexes_return_nothing() -> None:
    index = SearchIndex(0, [], [])
    assert index.by_keyword("anything", 5) == []
    assert index.by_vector(vector(1, 0), 5) == []


def test_fusion_prefers_results_that_searches_agree_on() -> None:
    assert fuse([[1, 2, 3], [4, 2, 5]])[0][0] == 2
