"""The study runner: manifests, resumption, replay without a model, and reports from files."""

import asyncio
import csv
import json
import xml.etree.ElementTree as ET
from decimal import Decimal

import pytest
from experiments.study import runner
from experiments.study.__main__ import main
from experiments.study.config import StudyConfig, VariantSpec, load_config
from experiments.study.estimate import estimate_study
from experiments.study.offline_model import CLAUSES, OfflineChatModel, prompt_quality
from experiments.study.replay import replay_run, replay_study
from experiments.study.report import build_report
from experiments.study.runner import StudyError, finalize_study, run_one, run_order, run_study

PRICES = {
    "version": "simulated-v1",
    "effective_date": "2026-12-01",
    "input_usd_per_million": "0.15",
    "output_usd_per_million": "0.6",
    "simulated": True,
}


def _config(task="haiku", variants=None, **overrides):
    values = {
        "study_id": f"t-{task}",
        "task": task,
        "backend": "fake",
        "population_size": 4,
        "iterations": 2,
        "train_cases": 3,
        "seeds": [0],
        "validation_finalists": 2,
        "prices": PRICES,
        "variants": variants
        or [
            {"name": "full", "policy": "full", "replacement": "truncation", "k": 2},
            {"name": "bounded", "policy": "bounded", "replacement": "truncation", "k": 2},
        ],
    }
    values.update(overrides)
    return StudyConfig.model_validate(values)


@pytest.fixture(scope="module")
def haiku_study(tmp_path_factory):
    root = tmp_path_factory.mktemp("studies")
    config = _config()
    run_study(config, root)
    return config, root, root / config.study_id


def test_a_study_run_leaves_manifest_database_trials_and_summary(haiku_study):
    _, _, study = haiku_study
    for run in ("full-seed0", "bounded-seed0"):
        files = {p.name for p in (study / run).iterdir()}
        assert {"manifest.json", "run.db", "trials.csv", "summary.json", "generations.json", "events.jsonl"} <= files
    manifest = json.loads((study / "full-seed0" / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["price_source"] == "simulated"
    assert manifest["seed"] == 0 and manifest["code"]["git_sha"] and manifest["code"]["python"]
    assert set(manifest["panel_fingerprints"]) == {"train", "validation", "test"}


def test_the_total_cost_can_be_recomputed_by_hand_from_single_trials(haiku_study):
    _, _, study = haiku_study
    summary = json.loads((study / "full-seed0" / "summary.json").read_text())
    with (study / "full-seed0" / "trials.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    by_role = summary["optimisation_usage"]["by_role"]

    generation = sum(Decimal(r["generation_cost_usd"] or 0) for r in rows)
    judge = sum(Decimal(r["judge_cost_usd"] or 0) for r in rows)
    assert generation == Decimal(by_role["generation"]["cost_usd"])
    assert judge == Decimal(by_role["judge"]["cost_usd"])
    operators = sum(
        (Decimal(v["cost_usd"]) for role, v in by_role.items() if role not in {"generation", "judge"}), Decimal(0)
    )
    assert generation + judge + operators == Decimal(summary["optimisation_usage"]["total"]["cost_usd"])
    assert sum(int(r["generation_calls"]) for r in rows) == by_role["generation"]["calls"]


def test_the_bounded_variant_skips_work_and_reports_it(haiku_study):
    _, _, study = haiku_study
    full = json.loads((study / "full-seed0" / "summary.json").read_text())
    bounded = json.loads((study / "bounded-seed0" / "summary.json").read_text())

    assert full["pruned_total"] == 0
    assert bounded["optimisation_usage"]["total"]["calls"] < full["optimisation_usage"]["total"]["calls"]
    assert bounded["final"]["evolved"]["test_score"] is not None


def test_running_the_same_configuration_again_skips_finished_runs(haiku_study):
    config, root, _ = haiku_study

    assert [action for _, action in run_study(config, root)] == ["skipped", "skipped"]


def test_a_changed_configuration_is_refused_and_new_trial_starts_beside_the_old_run(haiku_study):
    config, root, study = haiku_study
    changed = config.model_copy(update={"iterations": 3})

    with pytest.raises(StudyError, match="configuration changed"):
        run_one(changed, changed.variants[0], 0, root)

    run_dir, action = run_one(config, config.variants[0], 0, root, new_trial=True)
    assert action == "started" and run_dir.name == "full-seed0-t2"
    assert (study / "full-seed0" / "manifest.json").exists()


def test_an_interrupted_run_is_resumed_not_restarted(tmp_path, monkeypatch):
    config = _config(variants=[{"name": "full", "policy": "full", "replacement": "truncation", "k": 2}])

    def boom(*args, **kwargs):
        raise RuntimeError("power cut")

    monkeypatch.setattr(runner, "final_evaluation", boom)
    with pytest.raises(RuntimeError):
        run_one(config, config.variants[0], 0, tmp_path)
    run_dir = tmp_path / config.study_id / "full-seed0"
    assert json.loads((run_dir / "manifest.json").read_text())["status"] == "interrupted"
    events_before = (run_dir / "events.jsonl").read_text()

    monkeypatch.undo()
    _, action = run_one(config, config.variants[0], 0, tmp_path)

    assert action == "resumed"
    assert (run_dir / "events.jsonl").read_text() == events_before
    assert json.loads((run_dir / "manifest.json").read_text())["status"] == "complete"


def test_replay_of_the_full_run_reproduces_its_survivors_and_cost_without_a_model(haiku_study, monkeypatch):
    config, _, study = haiku_study
    monkeypatch.setattr(OfflineChatModel, "with_structured_output", None)

    result = replay_run(study / "full-seed0", config, VariantSpec(name="r", policy="full"))

    assert result["top_k_mismatches"] == 0 and result["incomplete_generations"] == 0
    assert Decimal(result["replay_cost_usd"]) == Decimal(result["recorded_cost_usd"])


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_replay_of_bounded_evaluation_keeps_the_top_k_and_never_costs_more(haiku_study, batch_size):
    config, _, study = haiku_study
    variant = VariantSpec(name="r", policy="bounded", policy_params={"batch_size": batch_size})

    result = replay_run(study / "full-seed0", config, variant)

    assert result["top_k_mismatches"] == 0
    assert Decimal(result["replay_cost_usd"]) <= Decimal(result["recorded_cost_usd"])


def test_replay_marks_a_generation_incomplete_when_a_needed_sample_is_missing(haiku_study):
    config, _, study = haiku_study

    result = replay_run(study / "full-seed0", config, VariantSpec(name="r", policy="adaptive"))

    assert result["incomplete_generations"] > 0
    assert all(d["error"].startswith("missing sample") for d in result["detail"] if not d["complete"])


def test_replay_study_covers_every_full_run(haiku_study):
    config, root, _ = haiku_study

    results = replay_study(config, root, "reuse")

    ids = [r["run_id"] for r in results]
    assert "full-seed0" in ids and all(i.startswith("full-") for i in ids)


def test_synthetic_runs_replay_the_two_part_score_and_skip_judge_calls(tmp_path):
    config = _config(
        "synthetic",
        variants=[{"name": "full", "policy": "full", "replacement": "truncation", "k": 2}],
        baseline=False,
        train_cases=2,
    )
    run_study(config, tmp_path)
    run = tmp_path / config.study_id / "full-seed0"

    same = replay_run(run, config, VariantSpec(name="r", policy="full"))
    bounded = replay_run(run, config, VariantSpec(name="r", policy="bounded", policy_params={"batch_size": 1}))

    assert same["top_k_mismatches"] == 0 and Decimal(same["replay_cost_usd"]) == Decimal(same["recorded_cost_usd"])
    assert bounded["top_k_mismatches"] == 0
    assert bounded["requested_judge_calls"] <= same["requested_judge_calls"]


def test_the_report_is_rebuilt_from_files_alone(haiku_study, monkeypatch):
    _, _, study = haiku_study
    monkeypatch.setattr(runner, "run_one", None)
    monkeypatch.setattr(OfflineChatModel, "with_structured_output", None)

    files = build_report(study)

    assert {"report.csv", "quality_vs_cost.svg", "calls_by_role.svg", "skipped_share.svg"} <= set(files)
    for name, path in files.items():
        if name.endswith(".svg"):
            assert ET.parse(path).getroot().tag.endswith("svg")
    with files["report.csv"].open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["variant"] for r in rows} == {"full", "bounded"} and all(r["price_source"] == "simulated" for r in rows)


def test_a_report_without_runs_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path)


def test_the_estimate_is_conservative_and_compares_with_the_configured_limit():
    config = _config(
        budget={"max_calls": 1000, "max_cost_usd": "1", "input_bound": 4096},
        variants=[
            {"name": "full", "policy": "full", "replacement": "truncation", "k": 2},
            {"name": "adaptive", "policy": "adaptive", "replacement": "truncation", "k": 2},
        ],
    )

    estimate = estimate_study(config)

    full, adaptive = estimate["variants"]
    assert adaptive["optimisation"]["calls"] > 0 and estimate["price_source"] == "simulated"
    assert estimate["within_limit"] is True and Decimal(estimate["total_cost_usd"]) > 0
    tight = estimate_study(
        config.model_copy(update={"budget": config.budget.model_copy(update={"max_cost_usd": Decimal("0.001")})})
    )
    assert tight["within_limit"] is False
    assert full["final"]["calls"] > 0


def test_the_estimate_is_at_least_what_a_real_offline_run_used(haiku_study):
    config, _, study = haiku_study
    estimate = estimate_study(config)["variants"][0]["optimisation"]["calls"]
    used = json.loads((study / "full-seed0" / "summary.json").read_text())["optimisation_usage"]["total"]["calls"]

    assert estimate >= used


def test_configuration_rules():
    variants = [{"name": "a", "policy": "full"}, {"name": "a", "policy": "reuse"}]
    with pytest.raises(ValueError, match="unique"):
        _config(variants=variants)
    with pytest.raises(ValueError, match="truncation"):
        _config(variants=[{"name": "b", "policy": "bounded", "replacement": "elitist"}])
    with pytest.raises(ValueError, match="budget"):
        _config(backend="openai", prices=None)


def test_the_shipped_configurations_load():
    offline = load_config("experiments/study/configs/offline.json")
    pilot = load_config("experiments/study/configs/pilot.json")

    assert offline.backend == "fake" and pilot.backend == "openai" and pilot.budget.max_calls == 0


def test_the_command_line_runs_estimates_replays_and_reports(tmp_path, capsys):
    path = tmp_path / "study.json"
    path.write_text(_config(study_id="cli").model_dump_json())
    root = str(tmp_path / "out")

    assert main(["estimate", "--config", str(path)]) == 0
    assert "estimate, not a measurement" in capsys.readouterr().out
    assert main(["run", "--config", str(path), "--root", root]) == 0
    assert "started" in capsys.readouterr().out
    assert main(["replay", "--config", str(path), "--root", root, "--policy", "bounded"]) == 0
    assert "top_k_mismatches" in capsys.readouterr().out
    assert main(["report", "--study-id", "cli", "--root", root]) == 0
    assert "report.csv" in capsys.readouterr().out


def test_engine_can_be_run_inside_an_event_loop_through_the_public_method():
    from experiments.float_genome import FloatGenome

    from genai_opt.optimizer_engine import ExperimentBuilder, Population
    from genai_opt.optimizer_engine.convergence_criterion.convergence_criterion import iteration_limited_convergence
    from genai_opt.optimizer_engine.experiment_controller import NullExperimentController
    from genai_opt.optimizer_engine.mutation_policy.mutation_policy import random_mutation
    from genai_opt.optimizer_engine.reproduction_policy.parent_selection import tournament_selection
    from genai_opt.optimizer_engine.reproduction_policy.reproduction_policy import ReproductionPolicy
    from genai_opt.optimizer_engine.reproduction_policy.reproduction_strategy import generational_reproduction

    engine = ExperimentBuilder(
        inital_population_strategy=lambda: Population([FloatGenome(float(v)) for v in (10, 40, 70)]),
        convergence_criterion=iteration_limited_convergence(1),
        mutation_policy=random_mutation(0.5),
        reproduction_policy=ReproductionPolicy(generational_reproduction(3), tournament_selection),
        experiment_controller=NullExperimentController(),
    ).build()

    async def drive():
        return await engine.run_async()

    assert asyncio.run(drive()).get_genome_count() == 3


def test_the_offline_model_depends_on_prompt_case_and_sample_number_only():
    from experiments.haiku_experiment import HaikuOutput, build_haiku_task_message

    prompt = "You are a haiku poet. Count syllables aloud before answering."
    text = f"System: {prompt}\nHuman: {build_haiku_task_message('hanami').content}"

    def ask(model, nth_times=1):
        runnable = model.with_structured_output(HaikuOutput)
        out = None
        for _ in range(nth_times):
            out = runnable.invoke(text)["parsed"]
        return out

    a, b = OfflineChatModel(seed="1"), OfflineChatModel(seed="1")
    assert ask(a) == ask(b)
    first_ten = [ask(OfflineChatModel(seed="1"), n) for n in range(1, 11)]
    assert len({h.line_one + h.line_two for h in first_ten}) > 1
    assert prompt_quality("a haiku poet " + " ".join(list(CLAUSES)[:3])) > prompt_quality("a haiku poet")


def test_mutation_appends_a_clause_and_crossover_merges_clauses():
    from genai_opt.adapters.simple_system_prompt_genome.types import SystemPromptMutation

    model = OfflineChatModel()
    mutated = model.with_structured_output(SystemPromptMutation).invoke("Current system prompt:\nBe a poet.\n\nReturn")
    assert mutated["parsed"].system_prompt.startswith("Be a poet.") and len(mutated["parsed"].system_prompt) > 10
    clause = next(iter(CLAUSES))
    merged = model.with_structured_output(SystemPromptMutation).invoke(
        f"Prompt A:\nBe a poet.\n\nPrompt B:\nBe wise. {clause}\n\nReturn"
    )
    assert clause in merged["parsed"].system_prompt


def _frozen_config(**overrides):
    return _config(
        study_id="frozen",
        freeze_before_test=True,
        seeds=[0, 1],
        baseline=True,
        **overrides,
    )


def test_with_freezing_no_test_case_is_scored_until_finalize(tmp_path):
    config = _frozen_config()
    run_study(config, tmp_path)
    study = tmp_path / "frozen"
    summaries = [json.loads(p.read_text()) for p in sorted(study.glob("*/summary.json"))]

    assert len(summaries) == 4 and not (study / "frozen_winners.json").exists()
    for summary in summaries:
        assert summary["final"]["evolved"]["test_score"] is None and summary["final"]["evolved"]["winner_prompt"]
    before = [s["final"]["usage"]["total"]["calls"] for s in summaries]

    outcome = finalize_study(config, tmp_path)

    frozen = json.loads((study / "frozen_winners.json").read_text())
    assert outcome["sha256"] == frozen["sha256"] and outcome["tested"] == 8
    for path in sorted(study.glob("*/summary.json")):
        summary = json.loads(path.read_text())
        assert summary["final"]["evolved"]["test_score"] is not None
        assert summary["final"]["evolved"]["winner_prompt"] == frozen["winners"][summary["run_id"]]["evolved"]
    after = [
        json.loads(p.read_text())["final"]["usage"]["total"]["calls"] for p in sorted(study.glob("*/summary.json"))
    ]
    assert all(b > a for a, b in zip(before, after, strict=True))


def test_finalize_is_idempotent_and_refuses_a_changed_selection(tmp_path):
    config = _frozen_config()
    run_study(config, tmp_path)
    finalize_study(config, tmp_path)

    assert finalize_study(config, tmp_path)["tested"] == 0

    path = tmp_path / "frozen" / "full-seed0" / "summary.json"
    summary = json.loads(path.read_text())
    summary["final"]["evolved"]["winner_prompt"] = "something chosen after seeing the test"
    path.write_text(json.dumps(summary))
    with pytest.raises(StudyError, match="must not change"):
        finalize_study(config, tmp_path)


def test_finalize_waits_for_every_planned_run(tmp_path):
    config = _frozen_config()
    run_one(config, config.variants[0], 0, tmp_path)

    with pytest.raises(StudyError, match="every run must finish"):
        finalize_study(config, tmp_path)


def test_the_run_order_is_paired_by_seed_shuffled_within_a_seed_and_reproducible(tmp_path):
    config = _config(
        seeds=[0, 1, 2, 3],
        variants=[{"name": n, "policy": "full", "replacement": "truncation", "k": 2} for n in "abcd"],
    )

    order = run_order(config)

    assert order == run_order(config)
    assert [s for s, _ in order] == [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4
    per_seed = [[v for s, v in order if s == seed] for seed in range(4)]
    assert all(sorted(p) == list("abcd") for p in per_seed) and len({tuple(p) for p in per_seed}) > 1
    ordered = _config(randomize_order=False, variants=config.model_dump()["variants"], seeds=[0, 1])
    assert [v for _, v in run_order(ordered)][:4] == list("abcd")
    assert run_order(config) != run_order(config.model_copy(update={"order_seed": 99}))


def test_run_study_records_the_order_it_used(tmp_path):
    config = _config(study_id="ordered")
    run_study(config, tmp_path)

    recorded = json.loads((tmp_path / "ordered" / "run_order.json").read_text())

    assert [(r["seed"], r["variant"]) for r in recorded] == __import__(
        "experiments.study.runner", fromlist=["x"]
    ).run_order(config)


def test_the_command_line_finalizes(tmp_path, capsys):
    path = tmp_path / "frozen.json"
    config = _config(study_id="fz", freeze_before_test=True)
    path.write_text(config.model_dump_json())
    root = str(tmp_path / "out")

    main(["run", "--config", str(path), "--root", root])
    capsys.readouterr()
    assert main(["finalize", "--config", str(path), "--root", root]) == 0

    assert '"tested"' in capsys.readouterr().out
