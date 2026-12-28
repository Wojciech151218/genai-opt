"""A checkpointer that stores engine state as JSON files on disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from genai_opt.optimizer_engine.checkpointer.checkpointer import Checkpointer
from genai_opt.optimizer_engine.engine_state import EngineState, IterationPhase
from genai_opt.optimizer_engine.history import EvaluationContext, RunProgress
from genai_opt.optimizer_engine.iteration_metadata import IterationMetadata
from genai_opt.optimizer_engine.operation import Operation
from genai_opt.optimizer_engine.population import Population
from genai_opt.optimizer_engine.utils.typevars import Inv, P


class FilesystemCheckpointer(Checkpointer[P, Inv]):
    """Persists engine state to disk between iterations.

    Genomes are stored as JSON (``checkpoint.json``) via each genome's
    ``to_json`` / ``from_json`` methods. A human-readable JSON summary
    (``checkpoint_meta.json``) records iteration stats and operation metadata.

    Only the latest checkpoint is kept: each save replaces the previous one, via
    a temporary file and an atomic rename, so an interrupted write cannot leave a
    corrupt checkpoint behind.

    Args:
        directory: Where the two files live. Created on first save.
        restore_context: Collaborators needed to rebuild genomes, merged with
            (and overridden by) whatever is passed to :meth:`load`. Supply the
            chat model and operation functions here for LLM-backed genomes.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        restore_context: dict[str, Any] | None = None,
    ):
        self.directory = Path(directory)
        self._checkpoint_path = self.directory / "checkpoint.json"
        self._metadata_path = self.directory / "checkpoint_meta.json"
        self._restore_context = restore_context or {}

    def save_checkpoint(
        self,
        state: EngineState[P, Inv],
        iteration_metadata: IterationMetadata[P, Inv],
    ) -> None:
        """Write state and a summary, replacing any previous checkpoint.

        Args:
            state: The state to persist.
            iteration_metadata: Statistics for the finished phase, written to the
                companion summary file.
        """
        self.directory.mkdir(parents=True, exist_ok=True)

        payload = {
            "progress": state.progress.model_dump(mode="json"),
            "iteration": state.iteration,
            "phase": state.phase.value,
            "population": state.population.to_json(),
            "offspring_population": (
                state.offspring_population.to_json() if state.offspring_population is not None else None
            ),
        }

        temp_checkpoint = self._checkpoint_path.with_suffix(".json.tmp")
        with temp_checkpoint.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        temp_checkpoint.replace(self._checkpoint_path)

        meta = self._metadata_to_dict(iteration_metadata)
        temp_metadata = self._metadata_path.with_suffix(".json.tmp")
        with temp_metadata.open("w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        temp_metadata.replace(self._metadata_path)

    def saved_context(self) -> EvaluationContext | None:
        """Read the original task before recreating any model callbacks."""
        if not self._checkpoint_path.exists():
            return None
        data = json.loads(self._checkpoint_path.read_text(encoding="utf-8"))
        return RunProgress.model_validate(data["progress"]).context if "progress" in data else None

    def load(self, **context: Any) -> EngineState[P, Inv] | None:
        """Read the checkpoint from disk, if one exists.

        Args:
            **context: Restore context, merged over ``restore_context`` given to
                the constructor.

        Returns:
            The restored state, or ``None`` when no checkpoint file is present.

        Raises:
            ValueError: If the file exists but is not a checkpoint this version
                understands, whether the payload shape, the offspring population
                or the phase name. Malformed checkpoints fail loudly rather than
                silently restarting a paid run from scratch.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        if not self._checkpoint_path.exists():
            return None

        with self._checkpoint_path.open(encoding="utf-8") as handle:
            payload = json.load(handle)

        if not isinstance(payload, dict):
            raise ValueError(f"Unrecognized checkpoint format in {self._checkpoint_path}")

        iteration = payload.get("iteration")
        genomes = payload.get("population", payload.get("genomes"))
        if not isinstance(iteration, int) or not isinstance(genomes, list):
            raise ValueError(f"Unrecognized checkpoint format in {self._checkpoint_path}")

        restore_context = {**self._restore_context, **context}
        population: Population[P, Inv] = Population.from_json(genomes, **restore_context)
        phase_value = payload.get("phase", IterationPhase.EVALUATE_POPULATION.value)
        try:
            phase = IterationPhase(phase_value)
        except ValueError as error:
            raise ValueError(f"Unrecognized checkpoint phase in {self._checkpoint_path}: {phase_value!r}") from error

        offspring_data = payload.get("offspring_population")
        if offspring_data is not None and not isinstance(offspring_data, list):
            raise ValueError(f"Unrecognized offspring population in {self._checkpoint_path}")
        offspring_population: Population[P, Inv] | None = (
            Population.from_json(offspring_data, **restore_context) if offspring_data is not None else None
        )
        return EngineState(
            progress=RunProgress.model_validate(payload["progress"]) if "progress" in payload else RunProgress(),
            population=population,
            iteration=iteration,
            phase=phase,
            offspring_population=offspring_population,
        )

    def _metadata_to_dict(self, iteration_metadata: IterationMetadata[P, Inv]) -> dict[str, Any]:
        fitnesses = [state.fitness for state in iteration_metadata.phenotype_states if state.fitness is not None]
        return {
            **iteration_metadata.report_fields(),
            "provider_calls": [c.model_dump(mode="json") for c in iteration_metadata.provider_calls],
            "iteration": iteration_metadata.iteration,
            "phase": iteration_metadata.phase.value if iteration_metadata.phase is not None else None,
            "population_size": len(iteration_metadata.phenotype_states),
            "best_fitness": max(fitnesses) if fitnesses else None,
            "worst_fitness": min(fitnesses) if fitnesses else None,
            "mean_fitness": (sum(fitnesses) / len(fitnesses)) if fitnesses else None,
            "total_tokens": iteration_metadata.total_tokens,
            "total_cost": iteration_metadata.total_cost,
            "total_duration_seconds": iteration_metadata.total_duration_seconds,
            "operations": [self._operation_to_dict(operation) for operation in iteration_metadata.operations],
        }

    @staticmethod
    def _operation_to_dict(operation: Operation) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": str(operation.id),
            "kind": operation.kind,
            "duration_seconds": operation.duration_seconds,
            "tokens": operation.tokens,
            "cost": operation.cost,
        }
        if operation.llm_metadata is not None:
            data["model"] = operation.llm_metadata.model
            data["tokens_in"] = operation.llm_metadata.tokens_in
            data["tokens_out"] = operation.llm_metadata.tokens_out
        return data
