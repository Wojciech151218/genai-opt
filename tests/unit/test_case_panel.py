"""Panel aggregation: repeats average within a case, cases weigh equally, errors are not zeros."""

import random

import pytest
from experiments.case_panel import (
    Case,
    CasePanel,
    CaseResult,
    IncompleteCaseScoresError,
    PanelInvocation,
    aggregate_scores,
    assert_disjoint_groups,
    score_bounds,
)


def _panel(name="p", split="train", groups=("a", "b"), repeats=1):
    cases = tuple(Case(case_id=f"{name}-{g}", text=g, group=g) for g in groups)
    return CasePanel(name=name, split=split, cases=cases, repeats=repeats)


def test_cases_have_equal_weight_whatever_their_number_of_repeats():
    assert aggregate_scores({"a": [0.0, 0.0, 0.0, 0.0], "b": [100.0]}, ["a", "b"]) == 50.0


def test_the_order_in_which_stages_finish_does_not_change_the_aggregate():
    scores = [("a", 10.0), ("b", 70.0), ("a", 30.0), ("b", 90.0)]
    reference = None
    for seed in range(5):
        shuffled = scores[:]
        random.Random(seed).shuffle(shuffled)
        grouped: dict[str, list[float]] = {}
        for case, score in shuffled:
            grouped.setdefault(case, []).append(score)
        value = aggregate_scores(grouped, ["a", "b"])
        reference = reference if reference is not None else value
        assert value == pytest.approx(reference) == pytest.approx(50.0)


def test_a_missing_case_is_an_error_not_a_zero():
    with pytest.raises(IncompleteCaseScoresError, match="'b'"):
        aggregate_scores({"a": [80.0]}, ["a", "b"])


def test_a_non_finite_score_is_an_error():
    with pytest.raises(IncompleteCaseScoresError):
        aggregate_scores({"a": [float("nan")]}, ["a"])


@pytest.mark.parametrize("fill", [0.0, 100.0])
def test_bounds_equal_the_final_score_once_everything_is_scored(fill):
    scores = {"a": [fill, fill], "b": [fill, fill]}
    low, high = score_bounds(scores, ["a", "b"], 2, 0.0, 100.0)
    assert low == high == aggregate_scores(scores, ["a", "b"])


def test_bounds_cover_every_possible_completion():
    low, high = score_bounds({"a": [40.0]}, ["a", "b"], 2, 0.0, 100.0)
    assert (low, high) == (10.0, 85.0)


def test_extreme_scores_give_the_extreme_fitness():
    assert aggregate_scores({"a": [0.0], "b": [0.0]}, ["a", "b"]) == 0.0
    assert aggregate_scores({"a": [100.0], "b": [100.0]}, ["a", "b"]) == 100.0


def test_panel_rejects_duplicate_case_ids_and_empty_panels():
    case = Case(case_id="x", text="t", group="g")
    with pytest.raises(ValueError, match="unique"):
        CasePanel(name="p", split="train", cases=(case, case))
    with pytest.raises(ValueError, match="at least one"):
        CasePanel(name="p", split="train", cases=())


def test_a_group_may_not_appear_in_two_splits():
    train, test = _panel("train", "train", ("a", "b")), _panel("test", "test", ("c", "a"))
    with pytest.raises(ValueError, match="'a'"):
        assert_disjoint_groups(train, test)
    assert_disjoint_groups(train, _panel("test", "test", ("c", "d")))


def test_the_fingerprint_changes_with_cases_repeats_and_version():
    base = _panel().fingerprint()
    assert _panel().fingerprint() == base
    assert _panel(groups=("a", "c")).fingerprint() != base
    assert _panel(repeats=2).fingerprint() != base


def test_valid_share_reports_valid_forms_separately_from_the_score():
    results = [
        CaseResult(case_id="a", repeat=0, score=0.0, diagnostics={"valid_structure": False}),
        CaseResult(case_id="b", repeat=0, score=80.0, diagnostics={"valid_structure": True}),
    ]
    assert PanelInvocation(results=results).valid_share() == 0.5
    assert PanelInvocation().valid_share() == 0.0
