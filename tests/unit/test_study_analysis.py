"""The paired analysis, on hand-made summaries whose answers are known."""

import json
import xml.etree.ElementTree as ET

import pytest
from experiments.study.analysis import analyse, bootstrap_ci, difference_dotplot, top_k_agreement, write_analysis


def _summary(variant, seed, test, cost, validation=None, judge=10, stop=None, price_source="simulated"):
    return {
        "run_id": f"{variant}-seed{seed}",
        "variant": variant,
        "seed": seed,
        "price_source": price_source,
        "iterations_done": 2,
        "stop_reason": stop,
        "optimisation_usage": {
            "total": {"calls": 100, "cost_usd": None if cost is None else str(cost)},
            "by_role": {"judge": {"calls": judge}},
        },
        "final": {
            "evolved": {"test_score": test, "validation_score": validation if validation is not None else test + 5},
            "baseline": None,
            "usage": {"total": {"calls": 20, "cost_usd": "0.1"}},
        },
    }


def _study(diffs, savings=0.25, method="m"):
    out = []
    for seed, diff in enumerate(diffs):
        out.append(_summary("full", seed, 50.0, 1.0))
        out.append(_summary(method, seed, 50.0 + diff, 1.0 * (1 - savings)))
    return out


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    first = bootstrap_ci(values, resamples=2000, seed=1)

    assert first == bootstrap_ci(values, resamples=2000, seed=1)
    assert first[0] <= 3.5 <= first[1]
    assert bootstrap_ci([4.0], resamples=100) == (4.0, 4.0)
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_paired_differences_and_savings_use_the_same_seed():
    result = analyse(_study([2.0, -1.0, 0.0, 3.0, 1.0]), baseline="full", delta=3.0, resamples=500)

    method = result["methods"]["m"]
    assert method["quality_difference"]["values"] == [2.0, -1.0, 0.0, 3.0, 1.0]
    assert method["quality_difference"]["mean"] == pytest.approx(1.0)
    assert method["saving_percent"]["mean"] == pytest.approx(25.0)
    assert method["saving_percent"]["verdict"] == "saving confirmed"
    assert method["paired_seeds"] == [0, 1, 2, 3, 4] and method["unpaired_seeds"] == []


def test_the_tolerance_verdict_needs_the_lower_bound_above_minus_delta():
    steady = analyse(_study([0.5, -0.5, 0.0, 0.2, -0.2, 0.1]), delta=3.0, resamples=500)["methods"]["m"]
    worse = analyse(_study([-9.0, -8.0, -10.0, -9.5, -8.5, -9.0]), delta=3.0, resamples=500)["methods"]["m"]
    noisy = analyse(_study([-12.0, 9.0, -8.0, 11.0, 0.0, -2.0]), delta=3.0, resamples=500)["methods"]["m"]

    assert steady["quality_difference"]["verdict"] == "within tolerance"
    assert worse["quality_difference"]["verdict"] == "quality loss beyond tolerance"
    assert noisy["quality_difference"]["verdict"] == "inconclusive"


def test_few_seeds_carry_a_precision_warning_and_no_difference_is_not_called_equivalence():
    result = analyse(_study([0.0, 0.0, 0.0]), delta=3.0, resamples=300)["methods"]["m"]

    assert "precision_warning" in result["quality_difference"]
    inconclusive = analyse(_study([-4.0, 4.0]), delta=3.0, resamples=300)["methods"]["m"]
    assert inconclusive["quality_difference"]["verdict"] == "inconclusive"


def test_unpaired_seeds_are_left_out_and_reported():
    summaries = _study([1.0, 1.0, 1.0])
    summaries.append(_summary("m", 9, 70.0, 0.5))

    method = analyse(summaries, resamples=200)["methods"]["m"]

    assert method["unpaired_seeds"] == [9] and method["quality_difference"]["n"] == 3


def test_savings_are_skipped_when_the_baseline_cost_is_zero_or_unknown():
    summaries = [
        _summary("full", 0, 50.0, 0),
        _summary("m", 0, 50.0, 0),
        _summary("full", 1, 50.0, None),
        _summary("m", 1, 50.0, 1),
    ]

    assert analyse(summaries, resamples=100)["methods"]["m"]["saving_percent"] == {"n": 0}


def test_the_validation_to_test_gap_is_reported_per_method():
    summaries = [_summary("full", s, 50.0, 1.0, validation=60.0) for s in range(3)]

    gap = analyse(summaries, resamples=100)["methods"]["full"]["validation_minus_test"]

    assert gap["mean"] == pytest.approx(10.0)


def test_a_missing_baseline_is_an_error():
    with pytest.raises(ValueError, match="baseline"):
        analyse([_summary("m", 0, 1.0, 1.0)], baseline="full")


def test_top_k_agreement_reports_mismatches_and_skipped_judge_share(tmp_path):
    run = tmp_path / "full-seed0"
    run.mkdir()
    (run / "replay_bounded.json").write_text(
        json.dumps(
            {
                "run_id": "full-seed0",
                "policy": "bounded",
                "complete_generations": 4,
                "incomplete_generations": 1,
                "top_k_mismatches": 0,
                "requested_judge_calls": 30,
                "recorded_judge_calls": 40,
                "replay_cost_usd": "0.75",
                "recorded_cost_usd": "1.0",
                "price_source": "simulated",
            }
        )
    )

    [row] = top_k_agreement(tmp_path)

    assert row["comparisons"] == 4 and row["incomplete"] == 1 and row["top_k_mismatches"] == 0
    assert row["judge_calls_skipped_percent"] == pytest.approx(25.0) and row["cost_saving_percent"] == pytest.approx(
        25.0
    )


def test_the_analysis_is_written_from_files_and_the_plot_is_valid_svg(tmp_path):
    for s in _study([1.0, 0.0, 2.0, -1.0, 1.0]):
        folder = tmp_path / s["run_id"]
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps(s))

    files = write_analysis(tmp_path, baseline="full", delta=3.0, resamples=200)

    analysis = json.loads(files["analysis.json"].read_text())
    assert analysis["price_source"] == ["simulated"] and "m" in analysis["methods"]
    assert ET.parse(files["paired_differences.svg"]).getroot().tag.endswith("svg")
    with pytest.raises(FileNotFoundError):
        write_analysis(tmp_path / "nothing")


def test_the_plot_handles_a_study_without_comparisons(tmp_path):
    only_baseline = analyse([_summary("full", 0, 50.0, 1.0)], resamples=50)

    difference_dotplot(only_baseline, tmp_path / "p.svg")

    assert ET.parse(tmp_path / "p.svg").getroot().tag.endswith("svg")
