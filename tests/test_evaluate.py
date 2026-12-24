import json

import pytest
from fakes import make_chunk

from pdf_rag.evaluate import evaluate_retrieval, hit_rate, load_questions


class PageRetriever:
    """Returns chunks from fixed pages depending on the question."""

    def __init__(self, pages_by_question):
        self.pages_by_question = pages_by_question

    def invoke(self, question):
        return [make_chunk(number) for number in self.pages_by_question.get(question, [])]


def write_questions(tmp_path, items):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def test_hit_rate_counts_the_fraction_of_hits():
    assert hit_rate([{"hit": True}, {"hit": False}, {"hit": True}, {"hit": True}]) == 0.75
    assert hit_rate([{"hit": False}]) == 0.0
    assert hit_rate([{"hit": True}]) == 1.0


def test_hit_rate_needs_results():
    with pytest.raises(ValueError, match="without any results"):
        hit_rate([])


def test_evaluate_retrieval_marks_hits_and_misses():
    questions = [
        {"question": "first", "expected_page": 15},
        {"question": "second", "expected_page": 3},
        {"question": "third", "expected_page": 8},
    ]
    retriever = PageRetriever({"first": [2, 15], "second": [4, 4], "third": []})

    results = evaluate_retrieval(retriever, questions)

    assert [result["hit"] for result in results] == [True, False, False]
    assert [result["retrieved_pages"] for result in results] == [[2, 15], [4], []]
    assert results[0]["question"] == "first"
    assert results[0]["expected_page"] == 15
    assert hit_rate(results) == pytest.approx(1 / 3)


def test_load_questions_reads_a_valid_file(tmp_path):
    items = [{"question": "What is a perceptron?", "expected_page": 86}]
    assert load_questions(write_questions(tmp_path, items)) == items


@pytest.mark.parametrize(
    "items",
    [
        [],
        {"question": "not a list", "expected_page": 1},
        ["just a string"],
        [{"question": "", "expected_page": 1}],
        [{"question": "no page"}],
        [{"question": "zero is not one-based", "expected_page": 0}],
        [{"question": "page as text", "expected_page": "12"}],
        [{"question": "boolean page", "expected_page": True}],
    ],
)
def test_load_questions_rejects_malformed_files(tmp_path, items):
    with pytest.raises(ValueError):
        load_questions(write_questions(tmp_path, items))


def test_load_questions_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Questions file not found"):
        load_questions(tmp_path / "absent.json")
