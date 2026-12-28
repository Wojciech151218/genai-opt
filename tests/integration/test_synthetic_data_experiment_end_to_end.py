"""End-to-end tests for the synthetic data generation experiment against FakeChatModel."""

import asyncio

from experiments.synthetic_data_experiment import (
    JUDGE_MIN_DETERMINISTIC_SCORE,
    SEED_SYSTEM_PROMPTS,
    SyntheticTransactionsBatch,
    build_synthetic_data_experiment,
    build_synthetic_data_task_message,
    create_synthetic_data_genome,
    synthetic_data_checkpoint_restore_context,
)

from fakes import INVALID_SYNTHETIC_BATCH, MEDIOCRE_SYNTHETIC_BATCH, FakeChatModel
from genai_opt.optimizer_engine import generational_replacement
from genai_opt.optimizer_engine.checkpointer import FilesystemCheckpointer, SqliteCheckpointer
from genai_opt.optimizer_engine.engine_state import IterationPhase


def test_full_run_evaluates_hybrid_fitness_and_reuses_survivor_evaluations() -> None:
    llm = FakeChatModel()
    engine = build_synthetic_data_experiment(
        llm,
        iterations=2,
        population_size=3,
        mutation_rate=1.0,
        shared_task=build_synthetic_data_task_message("cross-border electronics"),
    ).build()

    assert engine.reuse_evaluations is True
    population = engine.run()

    assert engine.iteration == 2
    assert population.get_genome_count() == 3
    for genome in population.population:
        assert genome.evaluation > 70.0
        assert len(genome.invocation.records) == 8

    assert set(llm.requested_schemas) == {
        "SyntheticTransactionsBatch",
        "SyntheticBatchEvaluation",
        "SystemPromptMutation",
    }


def test_invalid_and_mediocre_batches_skip_paid_judge_call() -> None:
    """Both gate-failing and low-scoring deterministic batches must spend zero judge tokens."""
    invalid_llm = FakeChatModel(replies={SyntheticTransactionsBatch: INVALID_SYNTHETIC_BATCH})
    invalid_engine = build_synthetic_data_experiment(invalid_llm, iterations=1, population_size=2).build()
    invalid_pop = invalid_engine.run()

    assert [genome.evaluation for genome in invalid_pop.population] == [0.0, 0.0]
    assert "SyntheticBatchEvaluation" not in invalid_llm.requested_schemas

    mediocre_llm = FakeChatModel(replies={SyntheticTransactionsBatch: MEDIOCRE_SYNTHETIC_BATCH})
    mediocre_engine = build_synthetic_data_experiment(mediocre_llm, iterations=1, population_size=2).build()
    mediocre_pop = mediocre_engine.run()

    scores = [genome.evaluation for genome in mediocre_pop.population]
    assert all(0.0 < score < JUDGE_MIN_DETERMINISTIC_SCORE for score in scores)
    assert "SyntheticBatchEvaluation" not in mediocre_llm.requested_schemas


def test_second_iteration_evaluate_population_spends_zero_tokens_when_reusing() -> None:
    llm = FakeChatModel()
    engine = build_synthetic_data_experiment(
        llm,
        iterations=2,
        population_size=2,
        mutation_rate=1.0,
    ).build()

    async def collect_two_iterations() -> list[tuple[int, IterationPhase, int]]:
        history: list[tuple[int, IterationPhase, int]] = []
        for _ in range(10):
            current_iter = engine.iteration
            metadata = await engine.step()
            assert metadata.phase is not None
            history.append((current_iter, metadata.phase, metadata.total_tokens))
        return history

    steps = asyncio.run(collect_two_iterations())
    iter0_eval = next(tokens for it, phase, tokens in steps if it == 0 and phase is IterationPhase.EVALUATE_POPULATION)
    iter1_eval = next(tokens for it, phase, tokens in steps if it == 1 and phase is IterationPhase.EVALUATE_POPULATION)

    assert iter0_eval > 0
    assert iter1_eval == 0


def test_filesystem_and_sqlite_checkpoint_round_trip(tmp_path) -> None:
    llm = FakeChatModel()
    task = build_synthetic_data_task_message("retail flash sales")

    fs_dir = tmp_path / "fs_ckpt"
    fs_checkpointer: FilesystemCheckpointer = FilesystemCheckpointer(
        fs_dir,
        restore_context=synthetic_data_checkpoint_restore_context(llm, task),
    )
    engine = build_synthetic_data_experiment(
        llm,
        iterations=1,
        population_size=2,
        mutation_rate=1.0,
        shared_task=task,
        replacement_policy=generational_replacement(),
    ).build()
    engine.checkpointer = fs_checkpointer
    engine.run()
    evolved_prompts = [str(g.phenotype.system_prompt) for g in engine.population.population]
    assert set(evolved_prompts).isdisjoint(set(SEED_SYSTEM_PROMPTS))

    resumed_fs = build_synthetic_data_experiment(
        llm, iterations=1, population_size=2, shared_task=task, replacement_policy=generational_replacement()
    ).build()
    resumed_fs.checkpointer = fs_checkpointer
    resumed_fs.from_checkpoint()
    assert [str(g.phenotype.system_prompt) for g in resumed_fs.population.population] == evolved_prompts

    sqlite_db = tmp_path / "synthetic.db"
    restore_genome = create_synthetic_data_genome(llm, SEED_SYSTEM_PROMPTS[0], task_message=task)
    sqlite_checkpointer = SqliteCheckpointer(
        db_path=sqlite_db,
        experiment_id="syn-exp",
        genome=restore_genome,
    )
    sqlite_engine = build_synthetic_data_experiment(
        llm,
        iterations=1,
        population_size=2,
        mutation_rate=1.0,
        shared_task=task,
    ).build()
    sqlite_engine.checkpointer = sqlite_checkpointer
    sqlite_engine.run()

    resumed_sqlite = build_synthetic_data_experiment(llm, iterations=1, population_size=2, shared_task=task).build()
    resumed_sqlite.checkpointer = sqlite_checkpointer
    resumed_sqlite.from_checkpoint(llm=llm)
    assert resumed_sqlite.iteration == 1
    assert len(sqlite_checkpointer.list_checkpoints("syn-exp")) == 5
