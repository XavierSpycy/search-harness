from experiments.eval import normalize_answer, em_match, f1_score


def test_normalize_answer():
    assert normalize_answer("The  Quick, Brown!") == "quick brown"
    assert normalize_answer("PARIS") == "paris"
    assert normalize_answer("a  cat ") == "cat"


def test_em_match():
    assert em_match("Paris", "paris") == 1.0
    assert em_match("Paris, France", "Paris") == 0.0
    assert em_match("", "") == 1.0


def test_f1_score():
    assert f1_score("Paris, France", "Paris") > 0.5
    assert f1_score("albert einstein", "einstein") > 0.5
    assert f1_score("totally", "different") == 0.0
    assert f1_score("", "") == 1.0
