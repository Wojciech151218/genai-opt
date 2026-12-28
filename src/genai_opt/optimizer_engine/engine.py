"""The optimization loop itself."""

from __future__ import annotations

import asyncio
import random
import time
from copy import copy
from typing import Any, Generic, Self
from uuid import UUID, uuid5

from genai_opt.optimizer_engine.budget import BudgetExceeded, BudgetManager, ExperimentBudget, PriceBook
from genai_opt.optimizer_engine.checkpointer import Checkpointer, NullCheckpointer
from genai_opt.optimizer_engine.engine_state import EngineState, IterationPhase
from genai_opt.optimizer_engine.evaluation_policy.evaluation_policy import EvaluationPolicy, _EvaluationConfig
from genai_opt.optimizer_engine.experiment_controller import ExperimentController, NullExperimentController
from genai_opt.optimizer_engine.history import EvaluationContext, RunProgress, _random_source
from genai_opt.optimizer_engine.iteration_metadata import IterationMetadata
from genai_opt.optimizer_engine.operation import Operation
from genai_opt.optimizer_engine.population import Population
from genai_opt.optimizer_engine.replacement_policy import generational_replacement
from genai_opt.optimizer_engine.reproduction_policy.reproduction_policy import (
    ReproductionPolicy,
)
from genai_opt.optimizer_engine.utils.types import Types as T
from genai_opt.optimizer_engine.utils.typevars import Inv, P


class Engine(_EvaluationConfig, Generic[P, Inv]):
    """Runs a population through evolutionary iterations until it converges.

    Each iteration is split into the five phases of
    :class:`~genai_opt.optimizer_engine.engine_state.IterationPhase`, and one
    phase is executed per call to :meth:`step`. That granularity is what makes a
    run resumable: a checkpoint is saved after every completed phase. Work in
    flight during a process crash is not covered by this guarantee.

    Call :meth:`run` for the usual blocking loop, or drive :meth:`step`
    yourself when you want control over scheduling.

    Args:
        population: The starting population.
        convergence_criterion: Called with the population and the iteration
            number at the top of each iteration; returning ``True`` stops the
            run.
        mutation_policy: Decides, per offspring genome, whether to mutate it.
        reproduction_policy: Produces the offspring population from the current
            one.
        checkpointer: Persists state after every phase. Defaults to
            :class:`~genai_opt.optimizer_engine.checkpointer.NullCheckpointer`,
            which keeps nothing.
        experiment_controller: Observes phases and operations, and can pause the
            run. Defaults to
            :class:`~genai_opt.optimizer_engine.experiment_controller.NullExperimentController`.
        reuse_evaluations: Skip invoking and evaluating genomes that already have
            both a stored invocation result and fitness. Defaults to ``False`` to
            preserve fresh-sample evaluation behavior.
        replacement_policy: Chooses survivors from the current and offspring
            populations. Defaults to generational replacement, preserving the
            existing behavior of keeping only offspring.
        evaluation_policy: Plans work in both evaluation phases. Defaults to
            ``FullEvaluation()`` or ``ReuseEvaluation()`` according to the flag.
            Only ``ReuseEvaluation`` is compatible with ``reuse_evaluations=True``.
        evaluation_context: Versioned task, model and scoring configuration.
        budget: Optional limits for calls dispatched through the tracked adapters.
        prices: Versioned input and output prices in USD per million tokens.
    """

    def __init__(
        self,
        population: Population[P, Inv],
        convergence_criterion: T.ConvergenceCriterion,
        mutation_policy: T.MutationPolicy,
        reproduction_policy: ReproductionPolicy,
        checkpointer: Checkpointer[P, Inv] | None = None,
        experiment_controller: ExperimentController | None = None,
        reuse_evaluations: bool = False,
        replacement_policy: T.ReplacementPolicy | None = None,
        evaluation_policy: EvaluationPolicy | None = None,
        evaluation_context: EvaluationContext | None = None,
        budget: ExperimentBudget | None = None,
        prices: PriceBook | None = None,
    ):
        super().__init__(evaluation_policy, reuse_evaluations)
        self._state = EngineState(population=population)
        self._random = random.Random()
        self._random.setstate(random.getstate())
        self.progress.context = evaluation_context or EvaluationContext(task_id="default")
        self.progress.budget = budget
        self.progress.prices = prices
        self.budget_manager = BudgetManager(budget, prices)
        self.budget_manager.restore(self.progress.calls, None)

        self.reproduction_policy = reproduction_policy
        self.convergence_criterion = convergence_criterion
        self.mutation_policy = mutation_policy
        self.checkpointer = checkpointer or NullCheckpointer()
        self.experiment_controller = experiment_controller or NullExperimentController()
        self.replacement_policy = replacement_policy if replacement_policy is not None else generational_replacement()
        self._launch_ui = False

    @property
    def progress(self) -> RunProgress:
        """Return the active run's case, measurements and checkpoint information."""
        return self._state.progress

    @property
    def population(self) -> Population[P, Inv]:
        """The current generation."""
        return self._state.population

    @population.setter
    def population(self, population: Population[P, Inv]) -> None:
        self._state.population = population

    @property
    def offspring_population(self) -> Population[P, Inv]:
        """The candidate next generation.

        Raises:
            RuntimeError: If accessed before the reproduce phase has run, or
                after the offspring have replaced the current population.
        """
        if self._state.offspring_population is None:
            raise RuntimeError("Offspring population is unavailable before reproduction")
        return self._state.offspring_population

    @offspring_population.setter
    def offspring_population(self, population: Population[P, Inv]) -> None:
        self._state.offspring_population = population

    @property
    def iteration(self) -> int:
        """How many complete iterations have finished."""
        return self._state.iteration

    @iteration.setter
    def iteration(self, iteration: int) -> None:
        self._state.iteration = iteration

    async def _mutate(self) -> list[Operation]:
        operations: list[Operation] = []
        for index, genome in enumerate(self.offspring_population.population):
            if self.mutation_policy(genome):
                operation = await genome._mutate()
                if operation.value is not genome:
                    self._identify_child(operation.value, index, "mutation")
                operations.append(operation)
                self.offspring_population.population[index] = operation.value
        return operations

    def _identify_child(self, child: T.Genome, index: int, operator: str) -> None:
        child.generation_created = self.iteration + 1
        child.operator_name = operator
        # Stable across resumes of this run, independent of task completion order.
        key = f"{self.iteration}:{operator}:{index}:{child.parent_ids}"
        child.genome_id = str(uuid5(UUID(self.progress.run_id), key))

    async def _reproduce(self) -> tuple[Population[P, Inv], list[Operation]]:
        offspring, operations = await self.reproduction_policy.get_new_population(self.population)
        parents = {id(g) for g in self.population.population}
        for index, child in enumerate(offspring.population):
            if id(child) not in parents:
                self._identify_child(child, index, "crossover")
        return offspring, operations

    async def _evaluate_and_stream(
        self,
        population: Population[P, Inv],
        phase: IterationPhase,
    ) -> list[Operation]:
        operations: list[Operation] = []
        offspring_phase = phase is IterationPhase.EVALUATE_OFFSPRING
        async for operation in population.evaluate_population_stream(
            evaluation_policy=self.evaluation_policy,
            progress=self.progress,
            iteration=self.iteration,
            phase=phase.value,
            incumbents=self.population.population if offspring_phase else None,
            survivors=self._survivor_count() if offspring_phase else None,
        ):
            operations.append(operation)
            await self.experiment_controller.control_operation(self.iteration, phase, operation)
        return operations

    def _survivor_count(self) -> int | None:
        """How many genomes the replacement keeps, when that is a fixed best-of rule."""
        if getattr(self.replacement_policy, "survivor_rule", None) != "truncation":
            return None
        return getattr(self.replacement_policy, "survivor_count", None) or self.population.get_genome_count()

    async def _stream_operations(self, phase: IterationPhase, operations: list[Operation]) -> None:
        for operation in operations:
            await self.experiment_controller.control_operation(self.iteration, phase, operation)

    def _replace(self) -> None:
        self.population = self.replacement_policy(self.population, self.offspring_population)
        self._state.offspring_population = None

    def _clear_helper_populations(self) -> None:
        self._state.offspring_population = None

    def get_population(self) -> Population[P, Inv]:
        """Return the current generation."""
        return self.population

    def from_checkpoint(self, **context: Any) -> Self:
        """Restore saved state from the configured checkpointer, if any exists.

        Safe to call on a fresh run: when no checkpoint is found the engine
        keeps the population it was built with, so the usual
        ``builder.build().from_checkpoint()`` chain works either way.

        Args:
            **context: Passed through to the checkpointer, which forwards it to
                each genome's deserializer. Genomes that hold non-serializable
                collaborators, such as a chat model or an evaluation function,
                are rebuilt from these values.

        Returns:
            This engine, to allow chaining.
        """
        state = self.checkpointer.load(**context)
        if state is not None:
            expected = self.progress.context
            saved = state.progress.context
            if saved is not None and expected is not None:
                expected.check(saved)
            state.progress.context = expected
            for field in ("budget", "prices"):
                requested = getattr(self.progress, field)
                if requested is not None and requested != getattr(state.progress, field):
                    raise ValueError(f"Incompatible checkpoint {field}")
            self.budget_manager = BudgetManager(state.progress.budget, state.progress.prices)
            self.budget_manager.restore(state.progress.calls, state.progress.stop_reason)
            if state.progress.random_state is not None:
                self._random.setstate(state.progress.random_state)
            policy_types = self._policy_types()
            for name, identifier in state.progress.policy_types.items():
                if policy_types.get(name) != identifier:
                    raise ValueError(f"Incompatible checkpoint policy: {name}")
            for name, values in state.progress.policies.items():
                if name not in self._policy_names:
                    raise ValueError(f"Unknown checkpoint policy: {name}")
                policy = getattr(self, name)
                if not hasattr(policy, "load_state_dict"):
                    raise ValueError(f"Cannot restore {name}")
                policy.load_state_dict(values)
            if state.progress.stop_reason:
                # Budget stops are terminal for this run. Keep any partial samples for audit.
                self._state = state
                return self
            if saved is None or any(
                not g.has_complete_evaluation or g.evaluation_context != expected for g in state.population.population
            ):
                # A legacy score cannot drive selection, even when saved just before REPLACE.
                state.population.reset_evaluations()
                state.progress.has_complete_population = False
                state.phase = IterationPhase.EVALUATE_POPULATION
                state.offspring_population = None
            elif (
                state.phase in (IterationPhase.MUTATE, IterationPhase.EVALUATE_OFFSPRING, IterationPhase.REPLACE)
                and state.offspring_population is None
            ):
                raise ValueError("Missing offspring population for checkpoint phase")
            elif (
                state.phase == IterationPhase.REPLACE
                and state.offspring_population is not None
                and any(
                    not g.is_resolved or (not g.is_pruned and g.evaluation_context != expected)
                    for g in state.offspring_population.population
                )
            ):
                state.phase = IterationPhase.EVALUATE_OFFSPRING
            self._state = state
        return self

    def _clear_operations(self) -> None:
        self._state.iteration_operations = []

    def _collect_metadata(
        self,
        operations: list[Operation],
        population: Population[P, Inv],
        phase: IterationPhase,
    ) -> IterationMetadata[P, Inv]:
        self._state.iteration_operations.extend(operations)
        iteration_metadata = IterationMetadata.from_population(
            iteration=self.iteration,
            population=population,
            operations=operations,
            phase=phase,
        )
        return iteration_metadata

    async def _wait_if_paused(self) -> None:
        while self.experiment_controller.is_paused():
            await asyncio.sleep(0.1)

    _policy_names = (
        "evaluation_policy",
        "reproduction_policy",
        "mutation_policy",
        "replacement_policy",
        "convergence_criterion",
    )

    def _policy_types(self) -> dict[str, str]:
        types = {}
        for name in self._policy_names:
            policy = getattr(self, name)
            source = policy if hasattr(policy, "__qualname__") else type(policy)
            types[name] = f"{source.__module__}.{source.__qualname__}"
        return types

    def _save_checkpoint(self, metadata: IterationMetadata[P, Inv]) -> None:
        self.progress.random_state = self._random.getstate()
        self.progress.policy_types = self._policy_types()
        self.progress.policies = {
            name: policy.state_dict()
            for name in self._policy_names
            if hasattr(policy := getattr(self, name), "state_dict")
        }
        self.checkpointer.save_checkpoint(self._state, metadata)

    def start_dashboard(self) -> Self:
        """Launch the web dashboard when :meth:`run` starts."""
        self._launch_ui = True
        return self

    async def step(self) -> IterationMetadata[P, Inv]:
        """Execute and persist one phase of the current iteration.

        Blocks while the experiment controller reports a paused run, advances
        the stored phase, checkpoints and then notifies the controller. Because the
        stored phase is always the *next* one to execute, a checkpoint written
        here can be resumed without repeating the phase that produced it.

        Returns:
            Metadata for the phase that just ran, including its operations and
            the fitness spread of the population it touched.

        Raises:
            RuntimeError: If the stored phase is not a recognized
                :class:`~genai_opt.optimizer_engine.engine_state.IterationPhase`,
                which normally means a checkpoint from an incompatible version.
        """
        if self.progress.stop_reason:
            raise BudgetExceeded(self.progress.stop_reason)
        await self._wait_if_paused()
        phase = self._state.phase
        progress = self.progress
        split = progress.context.split if progress.context else "train"
        first_call, first_trial = len(progress.calls), len(progress.trials)
        evaluated = self._evaluated_population(phase)
        before = {g.genome_id for g in evaluated.population if g.has_complete_evaluation} if evaluated else set()
        pruned_before = {g.genome_id for g in evaluated.population if g.is_pruned} if evaluated else set()
        previous = None
        if phase == IterationPhase.EVALUATE_POPULATION and progress.has_complete_population:
            previous = Population([copy(g) for g in self.population.population])
        token = _random_source.set(self._random)
        started = time.perf_counter()
        try:
            with self.budget_manager.phase_scope(phase.value, self.iteration, split):
                metadata = await self._execute_phase()
        except (Exception, asyncio.CancelledError) as error:
            if previous is not None:
                self.population = previous
            progress.stop_reason = self.budget_manager.stop_reason
            touched = (
                self._state.offspring_population
                if phase in (IterationPhase.MUTATE, IterationPhase.EVALUATE_OFFSPRING)
                else None
            )
            failed = IterationMetadata.from_population(
                self.iteration, touched or self.population, self.budget_manager.completed_operations, phase
            )
            failed.stop_reason = progress.stop_reason or type(error).__name__
            self._record_phase(failed, started, first_call, first_trial, evaluated, before, pruned_before)
            self._save_checkpoint(failed)
            if isinstance(error, BudgetExceeded):
                await self.experiment_controller.control_iteration(failed)
            raise
        finally:
            _random_source.reset(token)
        if phase in (IterationPhase.EVALUATE_POPULATION, IterationPhase.REPLACE):
            progress.has_complete_population = bool(self.population.population) and all(
                g.has_complete_evaluation for g in self.population.population
            )
        self._record_phase(metadata, started, first_call, first_trial, evaluated, before, pruned_before)
        self._save_checkpoint(metadata)
        await self.experiment_controller.control_iteration(metadata)
        return metadata

    def _evaluated_population(self, phase: IterationPhase) -> Population[P, Inv] | None:
        """The population an evaluation phase works on, or ``None`` for other phases."""
        if phase is IterationPhase.EVALUATE_POPULATION:
            return self.population
        if phase is IterationPhase.EVALUATE_OFFSPRING:
            return self._state.offspring_population
        return None

    def _record_phase(
        self,
        metadata: IterationMetadata,
        started: float,
        first_call: int,
        first_trial: int,
        evaluated: Population[P, Inv] | None,
        before: set[str],
        pruned_before: set[str],
    ) -> None:
        metadata.wall_clock_seconds = time.perf_counter() - started
        metadata.provider_calls = self.progress.calls[first_call:]
        trials = self.progress.trials[first_trial:]
        judged = {c.operation_id for c in metadata.provider_calls if c.role == "judge"}
        metadata.local_count = sum(t.status == "complete" and t.evaluation_id not in judged for t in trials)
        metadata.complete_count = sum(t.status == "complete" for t in trials)
        metadata.interrupted_count = len(trials) - metadata.complete_count
        if evaluated is None:
            return
        # A trial is one stage, so reuse is counted in genomes, not in trials.
        metadata.reused_count = len(before - {t.genome_id for t in trials})
        newly_pruned = [g for g in evaluated.population if g.is_pruned and g.genome_id not in pruned_before]
        metadata.pruned_count = len(newly_pruned)
        metadata.skipped_stages = sum(g.pruned.skipped_stages for g in newly_pruned if g.pruned is not None)

    async def _execute_phase(self) -> IterationMetadata[P, Inv]:
        phase = self._state.phase

        if phase is IterationPhase.EVALUATE_POPULATION:
            self._clear_helper_populations()
            self._clear_operations()
            operations = await self._evaluate_and_stream(self.population, phase)
            self._state.phase = IterationPhase.REPRODUCE
            metadata = self._collect_metadata(operations, self.population, phase)
        elif phase is IterationPhase.REPRODUCE:
            offspring, operations = await self._reproduce()
            await self._stream_operations(phase, operations)
            self.offspring_population = offspring
            self._state.phase = IterationPhase.MUTATE
            metadata = self._collect_metadata(operations, offspring, phase)
        elif phase is IterationPhase.MUTATE:
            operations = await self._mutate()
            await self._stream_operations(phase, operations)
            self._state.phase = IterationPhase.EVALUATE_OFFSPRING
            metadata = self._collect_metadata(operations, self.offspring_population, phase)
        elif phase is IterationPhase.EVALUATE_OFFSPRING:
            operations = await self._evaluate_and_stream(self.offspring_population, phase)
            self._state.phase = IterationPhase.REPLACE
            metadata = self._collect_metadata(operations, self.offspring_population, phase)
        elif phase is IterationPhase.REPLACE:
            self._replace()
            self.iteration += 1
            self._state.phase = IterationPhase.EVALUATE_POPULATION
            metadata = self._collect_metadata([], self.population, phase)
        else:
            raise RuntimeError(f"Unsupported engine phase: {phase}")

        return metadata

    def run(self) -> Population[P, Inv]:
        """Iterate until the convergence criterion is satisfied.

        This is the synchronous entry point and it owns the event loop, so it
        cannot be called from inside one. Await :meth:`step` in a loop instead
        if you already have a running loop.

        Returns:
            The final population, or the last complete population on a budget stop.
            Inspect ``progress.stop_reason`` to tell the two apart.

        Raises:
            BudgetExceeded: If no complete population exists at the budget stop.
        """
        return asyncio.run(self.run_async())

    async def run_async(self) -> Population[P, Inv]:
        """Run like :meth:`run`, but inside a running event loop.

        Use this from async code, for example a study runner that also awaits
        held-out evaluations, instead of a private method.

        Returns:
            The final population, or the last complete population on a budget stop.
        """
        ui_process = None
        if self._launch_ui:
            from genai_opt.optimizer_engine.dashboard import start_dashboard_ui

            ui_process = start_dashboard_ui()

        await self.experiment_controller.setup()
        try:
            while self._state.phase is not IterationPhase.EVALUATE_POPULATION or not self.convergence_criterion(
                self.population, self.iteration
            ):
                try:
                    await self.step()
                except BudgetExceeded:
                    if not self.progress.stop_reason or not self.progress.has_complete_population:
                        raise
                    break
            return self.population
        finally:
            await self.experiment_controller.teardown()
            if ui_process:
                from genai_opt.optimizer_engine.dashboard import stop_dashboard_ui

                stop_dashboard_ui(ui_process)
