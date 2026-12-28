"""Reproducible boundaries, context and genealogy with no external services."""

import asyncio
import json
import random

import pytest
from experiments.haiku_experiment import (
    build_haiku_experiment,
    build_haiku_task_message,
    haiku_checkpoint_restore_context,
)
from experiments.simple_experiment import build_simple_experiment

from fakes import FakeChatModel
from genai_opt.optimizer_engine import (
    EvaluationContext,
    FilesystemCheckpointer,
    IterationPhase,
    NullExperimentController,
    SqliteCheckpointer,
    elitist_replacement,
)


def _experiment(path, backend, task=None, model="fake-model"):
    llm = FakeChatModel(model=model)
    if backend == "sqlite":
        saved = SqliteCheckpointer(path).saved_context()
        if task is None and saved:
            from langchain_core.messages import HumanMessage

            task = HumanMessage(content=saved.task_text)
    builder = build_haiku_experiment(
        llm,
        shared_task=task,
        checkpoint_dir=path if backend == "file" else None,
        population_size=3,
        iterations=2,
        reuse_evaluations=True,
        mutation_rate=0.5,
        replacement_policy=elitist_replacement(1),
    )
    if backend == "sqlite":
        builder.checkpointer = SqliteCheckpointer(path, restore_context=haiku_checkpoint_restore_context(llm, task))
    builder.experiment_controller = NullExperimentController()
    return builder.build()


@pytest.mark.parametrize("backend", ["file", "sqlite"])
@pytest.mark.parametrize("boundary", range(1, 6))
def test_same_continuation_at_each_boundary(tmp_path, backend, boundary):
    engine = _experiment(tmp_path / "run", backend, build_haiku_task_message("winter"))
    for _ in range(boundary):
        asyncio.run(engine.step())
    saved = engine.progress.model_dump_json()
    resumed = _experiment(tmp_path / "run", backend).from_checkpoint()
    assert resumed.progress.model_dump_json() == saved
    engine.checkpointer = FilesystemCheckpointer(tmp_path / "continuous")
    engine.run()
    random.random()
    resumed.run()
    assert resumed.population.to_json() == engine.population.to_json()
    assert resumed.progress.random_state == engine.progress.random_state
    assert resumed.budget_manager.summary() == engine.budget_manager.summary()
    assert len(resumed.progress.trials) == len(engine.progress.trials) == 9
    assert all(t.invocation_id and t.evaluation_id and t.status == "complete" for t in resumed.progress.trials)
    assert "winter" in resumed.progress.context.task_text
    elite, *children = resumed.population.population
    assert elite.generation_created == 0 and elite.genome_id == resumed.progress.trials[0].genome_id
    assert all(g.generation_created == 2 and g.parent_ids for g in children)
    assert resumed.progress.stats(elite.genome_id, "haiku").variance is None
    assert "api_key" not in saved and "client" not in saved


@pytest.mark.parametrize("field", ["task_text", "model", "temperature", "judge", "rubric_version", "split"])
def test_incompatible_context_rejected(tmp_path, field):
    engine = _experiment(tmp_path, "file", build_haiku_task_message("spring"))
    asyncio.run(engine.step())
    resumed = _experiment(tmp_path, "file")
    values = resumed.progress.context.model_dump()
    values[field] = {"split": "validation", "temperature": 0.75}.get(field, "different")
    resumed.progress.context = EvaluationContext(**values)
    with pytest.raises(ValueError, match=field):
        resumed.from_checkpoint()


def test_legacy_score_cannot_drive_selection(tmp_path):
    engine = build_simple_experiment(population_size=1, reuse_evaluations=True).build()
    engine.experiment_controller = NullExperimentController()
    engine.checkpointer = FilesystemCheckpointer(tmp_path)
    asyncio.run(engine.step())
    path = tmp_path / "checkpoint.json"
    payload = json.loads(path.read_text())
    del payload["progress"]
    path.write_text(json.dumps(payload))
    engine.from_checkpoint()
    result = asyncio.run(engine.step())
    assert result.phase == IterationPhase.EVALUATE_POPULATION
    assert len(result.operations) == 2


def test_real_resampling_accumulates_scores_and_changed_prompt_invalidates_reuse(tmp_path):
    engine = _experiment(tmp_path, "file", build_haiku_task_message("spring"))
    asyncio.run(engine.step())
    genome = engine.population.population[0]
    genome.phenotype.system_prompt = "A new variant"
    assert not genome.has_complete_evaluation
    engine.reuse_evaluations = False
    engine.run()
    counts = [t for t in engine.progress.trials if t.genome_id == genome.genome_id]
    assert len(counts) == 2 and counts[-1].attempt == 2
    assert counts[0].variant != counts[1].variant
    assert engine.progress.stats(genome.genome_id, "haiku").count == 1


def test_policy_state_and_variance_survive_resume(tmp_path):
    class CounterPolicy:
        def __init__(self):
            self.visits = 0

        def plan(self, genomes):
            self.visits += 1
            return genomes

        def state_dict(self):
            return {"visits": self.visits}

        def load_state_dict(self, values):
            self.visits = values["visits"]

    first = _experiment(tmp_path, "file", build_haiku_task_message("autumn"))
    first.evaluation_policy = CounterPolicy()
    for _ in range(5):
        asyncio.run(first.step())
    second = _experiment(tmp_path, "file")
    second.evaluation_policy = CounterPolicy()
    second.from_checkpoint()
    assert second.evaluation_policy.visits == 2
    second.run()
    stats = second.progress.stats(second.population.population[0].genome_id, "haiku")
    assert stats.count == 2 and stats.mean == 120 and stats.variance == 0
    assert second.evaluation_policy.visits == 4


def test_corrupt_run_rejected_and_clients_excluded(tmp_path):
    engine = _experiment(tmp_path, "file", build_haiku_task_message("autumn"))
    asyncio.run(engine.step())
    path = tmp_path / "checkpoint.json"
    payload = json.loads(path.read_text())
    assert all("llm" not in g["phenotype"] for g in payload["population"])
    payload["progress"]["version"] = 999
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="version"):
        engine.from_checkpoint()


def test_sqlite_runner_reuses_original_topic_without_resampling(tmp_path, monkeypatch):
    from experiments import haiku_experiment as haiku

    monkeypatch.setattr(haiku, "WebSocketExperimentController", lambda **_: NullExperimentController())
    db = tmp_path / "run.db"
    config = {
        "llm": FakeChatModel(),
        "checkpoint_db": str(db),
        "experiment_id": "x",
        "population_size": 1,
        "reuse_evaluations": True,
    }
    haiku.run_haiku_experiment(**config, iterations=1, shared_task=build_haiku_task_message("snow"))
    monkeypatch.setattr(haiku, "choice", lambda _: pytest.fail("topic was resampled"))
    haiku.run_haiku_experiment(**config, iterations=2)
    assert "snow" in SqliteCheckpointer(db, "x").saved_context().task_text
    with pytest.raises(ValueError, match="task_text"):
        haiku.run_haiku_experiment(**config, iterations=2, shared_task=build_haiku_task_message("rain"))
