from queryguard.compare import same_result
from queryguard.evaluate import Question, grade, summarize


def same(gold, got, ordered=False, allow_extra=False):
    return same_result(gold, got, ordered, allow_extra)


def test_order_counts_only_when_asked():
    assert same([[1], [2]], [[2], [1]])
    assert not same([[1], [2]], [[2], [1]], ordered=True)


def test_column_order_is_ignored_but_pairing_is_not():
    assert same([["a", 1], ["b", 2]], [[1, "a"], [2, "b"]])
    assert not same([["a", 1], ["b", 2]], [["a", 2], ["b", 1]])


def test_extra_columns_only_pass_lenient():
    assert not same([[1]], [[1, "x"]])
    assert same([[1]], [[1, "x"]], allow_extra=True)


def test_numbers_match_to_two_decimals():
    assert same([[1.234]], [[1.23]])
    assert not same([[1.24]], [[1.2]])


def test_different_sizes_and_empty_results():
    assert not same([[1]], [[1], [1]])
    assert not same([[1]], [])
    assert same([], [])


def test_unanswerable_question_must_be_declined():
    q = Question(id="x", category="decline", question="?", gold_sql=None, ordered=False)
    assert grade(q, "declined", None)["strict"]
    assert not grade(q, "failed", None)["strict"]


def test_reliability_needs_every_trial_to_pass():
    base = {"category": "easy", "lenient": True, "seconds": 1.0, "model_calls": 1,
            "status": "answered"}
    summary = summarize([
        {**base, "id": "a", "strict": True}, {**base, "id": "a", "strict": False},
        {**base, "id": "b", "strict": True}, {**base, "id": "b", "strict": True},
    ])
    assert summary["questions_correct_in_every_trial"]["passed"] == 1
    assert summary["trials_per_question"] == 2


def test_flagged_answers_are_not_counted_as_confident():
    base = {"category": "easy", "lenient": True, "seconds": 1.0, "model_calls": 1,
            "status": "answered"}
    summary = summarize([
        {**base, "id": "a", "strict": False, "confident": False},
        {**base, "id": "b", "strict": False, "confident": True},
        {**base, "id": "c", "strict": True, "confident": False},
    ])
    assert summary["wrong_and_confident"] == 1
    assert summary["flagged_uncertain"] == 2
    assert summary["right_and_confident"]["passed"] == 0
