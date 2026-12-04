"""End-to-end tests for the synthetic data generation experiment against FakeChatModel."""

import asyncio

from experiments.synthetic_data_experiment import (
    SEED_SYSTEM_PROMPTS,
    SyntheticTransactionsBatch,
    build_synthetic_data_experiment,
    build_synthetic_data_task_message,
    create_synthetic_data_genome,
    synthetic_data_checkpoint_restore_context,
)

from fakes import INVALID_SYNTHETIC_BATCH, FakeChatModel
from genai_opt.optimizer_engine.checkpointer import FilesystemCheckpointer, SqliteCheckpointer
from genai_opt.optimizer_engine.engine_state import IterationPhase


def test_full_run_evaluates_hybrid_fitness_and_records_usage() -> None:
    llm = FakeChatModel()
    engine = build_synthetic_data_experiment(
        llm,
        iterations=2,
        population_size=3,
        mutation_rate=1.0,
        shared_task=build_synthetic_data_task_message("cross-border electronics"),
    ).build()

    population = engine.run()

    assert engine.iteration == 2
    assert population.get_genome_count() == 3
    for genome in population.population:
        assert genome.evaluation > 70.0
        assert len(genome.invocation.records) == 12

    assert set(llm.requested_schemas) == {
        "SyntheticTransactionsBatch",
        "SyntheticBatchEvaluation",
        "SystemPromptMutation",
    }


def test_invalid_batch_fails_deterministic_gate_without_calling_judge() -> None:
    """Batches rejected by the deterministic gate must spend zero judge tokens."""
    llm = FakeChatModel(replies={SyntheticTransactionsBatch: INVALID_SYNTHETIC_BATCH})
    engine = build_synthetic_data_experiment(llm, iterations=1, population_size=2).build()

    population = engine.run()

    assert [genome.evaluation for genome in population.population] == [0.0, 0.0]
    assert "SyntheticBatchEvaluation" not in llm.requested_schemas


def test_every_phase_reports_token_usage() -> None:
    llm = FakeChatModel()
    engine = build_synthetic_data_experiment(
        llm,
        iterations=1,
        population_size=2,
        mutation_rate=1.0,
    ).build()

    async def collect() -> dict[IterationPhase, int]:
        tokens: dict[IterationPhase, int] = {}
        for _ in range(5):
            metadata = await engine.step()
            assert metadata.phase is not None
            tokens[metadata.phase] = metadata.total_tokens
        return tokens

    tokens_by_phase = asyncio.run(collect())

    assert tokens_by_phase[IterationPhase.EVALUATE_POPULATION] > 0
    assert tokens_by_phase[IterationPhase.REPRODUCE] > 0
    assert tokens_by_phase[IterationPhase.MUTATE] > 0
    assert tokens_by_phase[IterationPhase.EVALUATE_OFFSPRING] > 0
    assert tokens_by_phase[IterationPhase.REPLACE] == 0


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
    ).build()
    engine.checkpointer = fs_checkpointer
    engine.run()
    evolved_prompts = [str(g.phenotype.system_prompt) for g in engine.population.population]
    assert set(evolved_prompts).isdisjoint(set(SEED_SYSTEM_PROMPTS))

    resumed_fs = build_synthetic_data_experiment(llm, iterations=1, population_size=2, shared_task=task).build()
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
