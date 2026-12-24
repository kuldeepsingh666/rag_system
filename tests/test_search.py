import numpy as np

from rag_system.search import KeywordIndex, SearchIndex, fuse, tokenize


def test_tokenize_folds_case_plurals_and_stopwords() -> None:
    assert tokenize("The Contracts of TechVenture") == ["contract", "techventure"]
    assert tokenize("business class") == ["business", "class"]


def test_rare_words_outrank_common_ones() -> None:
    index = KeywordIndex(["report revenue", "report costs", "report staff", "report zebra"])
    assert index.search("zebra report", 4)[0] == 3


def test_keyword_search_ignores_texts_without_a_match() -> None:
    assert KeywordIndex(["apples", "pears"]).search("plums", 5) == []


def test_empty_indexes_return_nothing() -> None:
    index = SearchIndex(0, [], np.zeros((0, 8), dtype=np.float32))
    assert index.by_keyword("anything", 5) == []
    assert index.by_vector(np.ones(8, dtype=np.float32), 5) == []


def test_fusion_prefers_results_that_searches_agree_on() -> None:
    assert fuse([[1, 2, 3], [4, 2, 5]])[0][0] == 2
