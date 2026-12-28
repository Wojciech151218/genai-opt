"""The evolutionary optimization engine and everything needed to configure it.

Build an experiment with :class:`ExperimentBuilder`, which wires an initial
population strategy, a convergence criterion, a mutation policy and a
reproduction policy into an :class:`Engine`, optionally alongside a replacement
policy, :class:`Checkpointer` and :class:`ExperimentController`.
"""

from genai_opt.optimizer_engine.budget import (
    BudgetExceeded,
    BudgetLimits,
    BudgetManager,
    ExperimentBudget,
    ModelPrice,
    PriceBook,
    ProviderCall,
    UsageSummary,
)
from genai_opt.optimizer_engine.checkpointer import (
    Checkpointer,
    FilesystemCheckpointer,
    NullCheckpointer,
    SqliteCheckpointer,
)
from genai_opt.optimizer_engine.convergence_criterion import (
    iteration_limited_convergence,
)
from genai_opt.optimizer_engine.engine import Engine
from genai_opt.optimizer_engine.engine_state import EngineState, IterationPhase
from genai_opt.optimizer_engine.evaluation_policy import (
    AdaptiveEvaluation,
    BoundedEvaluation,
    EvaluationPolicy,
    FullEvaluation,
    ReuseEvaluation,
)
from genai_opt.optimizer_engine.experiment_builder import ExperimentBuilder
from genai_opt.optimizer_engine.experiment_controller import (
    ExperimentController,
    KeyReader,
    NullExperimentController,
    TerminalController,
    WebSocketExperimentController,
    create_key_reader,
)
from genai_opt.optimizer_engine.genome import Genome
from genai_opt.optimizer_engine.history import EvaluationContext, EvaluationStats, RunProgress, Trial, experiment_random
from genai_opt.optimizer_engine.initial_population import (
    cycle_seeds_initial_population,
    cycle_seeds_initial_population_strategy,
)
from genai_opt.optimizer_engine.iteration_metadata import IterationMetadata
from genai_opt.optimizer_engine.metrics_collector.terminal_logger import (
    TerminalLoggerMetricsCollector,
)
from genai_opt.optimizer_engine.mutation_policy import random_mutation
from genai_opt.optimizer_engine.operation import LLMMetadata, Operation
from genai_opt.optimizer_engine.population import Population
from genai_opt.optimizer_engine.replacement_policy import (
    ReplacementPolicy,
    elitist_replacement,
    generational_replacement,
    truncation_replacement,
)
from genai_opt.optimizer_engine.reproduction_policy import (
    ReproductionPolicy,
    generational_reproduction,
    tournament_selection,
)

__all__ = [
    "AdaptiveEvaluation",
    "BoundedEvaluation",
    "BudgetExceeded",
    "BudgetLimits",
    "BudgetManager",
    "Checkpointer",
    "Engine",
    "EngineState",
    "EvaluationContext",
    "EvaluationPolicy",
    "EvaluationStats",
    "ExperimentBudget",
    "ExperimentBuilder",
    "ExperimentController",
    "FilesystemCheckpointer",
    "FullEvaluation",
    "Genome",
    "IterationMetadata",
    "IterationPhase",
    "KeyReader",
    "LLMMetadata",
    "ModelPrice",
    "NullCheckpointer",
    "NullExperimentController",
    "Operation",
    "Population",
    "PriceBook",
    "ProviderCall",
    "ReplacementPolicy",
    "ReproductionPolicy",
    "ReuseEvaluation",
    "RunProgress",
    "SqliteCheckpointer",
    "TerminalController",
    "TerminalLoggerMetricsCollector",
    "Trial",
    "UsageSummary",
    "WebSocketExperimentController",
    "create_key_reader",
    "cycle_seeds_initial_population",
    "cycle_seeds_initial_population_strategy",
    "elitist_replacement",
    "experiment_random",
    "generational_replacement",
    "generational_reproduction",
    "iteration_limited_convergence",
    "random_mutation",
    "tournament_selection",
    "truncation_replacement",
]
