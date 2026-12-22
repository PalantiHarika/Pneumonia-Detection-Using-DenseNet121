import pytest

from evaluate import summarize


def test_report():
    report = summarize([0, 0, 0, 1, 1], [0.5, 0.2, 0.8, 0.3, 0.9])
    assert report["confusion_matrix"] == [[2, 1], [1, 1]]
    assert report["accuracy"] == 0.6
    assert report["sensitivity"] == 0.5
    assert report["specificity"] == 2 / 3


@pytest.mark.parametrize("scores", [[0], [0, float("nan")], [0, 1.1]])
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        summarize([0, 1], scores)


def test_missing_class():
    with pytest.raises(ValueError):
        summarize([0], [0.5])
