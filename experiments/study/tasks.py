"""Task wiring shared by the runner, the replay and the held-out evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from experiments import haiku_experiment as haiku
from experiments import synthetic_data_experiment as synthetic
from experiments.case_panel import CasePanel, PanelPromptGenome
from experiments.study.config import BudgetSpec, PriceSpec, StudyConfig, VariantSpec
from experiments.study.offline_model import OfflineChatModel
from genai_opt.adapters.simple_system_prompt_genome import SimpleSystemPromptPhenotype
from genai_opt.optimizer_engine import (
    AdaptiveEvaluation,
    BoundedEvaluation,
    ExperimentBudget,
    FullEvaluation,
    PriceBook,
    ReuseEvaluation,
    elitist_replacement,
    generational_replacement,
    truncation_replacement,
)
from genai_opt.optimizer_engine.budget.pricing import ModelPrice


@dataclass(frozen=True)
class Task:
    """What differs between the studied tasks."""

    name: str
    panel: Any
    functions: Any
    build: Any
    judge_max: float


def get_task(name: str) -> Task:
    """The wiring of ``haiku`` or ``synthetic``."""
    if name == "haiku":
        return Task("haiku", haiku.haiku_panel, haiku.haiku_panel_functions, haiku.build_haiku_panel_experiment, 0.0)
    return Task(
        "synthetic",
        synthetic.synthetic_panel,
        synthetic.synthetic_panel_functions,
        synthetic.build_synthetic_panel_experiment,
        synthetic.JUDGE_SCORE_MAX,
    )


def make_llm(config: StudyConfig, seed: int):
    """The chat model of one run: scripted offline, or a real one with hard-limit settings."""
    if config.backend == "fake":
        return OfflineChatModel(seed=str(seed), model=config.model)
    from langchain.chat_models import init_chat_model

    from genai_opt.env import load_openai_api_key

    return init_chat_model(config.model, temperature=0.8, api_key=load_openai_api_key(), max_retries=0, max_tokens=512)


def make_budget(spec: BudgetSpec | None, model: str) -> ExperimentBudget | None:
    """Convert the configuration into an engine budget."""
    if spec is None:
        return None
    return ExperimentBudget(
        max_calls=spec.max_calls,
        max_tokens=spec.max_tokens,
        max_cost_usd=spec.max_cost_usd,
        max_concurrency=spec.max_concurrency,
        input_bounds={model: spec.input_bound} if spec.input_bound else {},
    )


def make_prices(spec: PriceSpec | None, model: str) -> PriceBook | None:
    """Convert the price snapshot into a price book for the studied model."""
    if spec is None:
        return None
    rate = ModelPrice(input_usd=spec.input_usd_per_million, output_usd=spec.output_usd_per_million)
    return PriceBook(version=spec.version, effective_date=spec.effective_date, rates={model: rate})


def make_policy(variant: VariantSpec):
    """The evaluation policy of a variant."""
    params = variant.policy_params
    return {
        "full": FullEvaluation,
        "reuse": ReuseEvaluation,
        "bounded": BoundedEvaluation,
        "adaptive": AdaptiveEvaluation,
    }[variant.policy](**params)


def make_replacement(variant: VariantSpec, population_size: int):
    """The replacement policy of a variant."""
    if variant.replacement == "generational":
        return generational_replacement()
    if variant.replacement == "elitist":
        return elitist_replacement(variant.k or 1)
    return truncation_replacement(variant.k or population_size)


def train_panel(task: Task, config: StudyConfig, variant: VariantSpec) -> CasePanel:
    """The training panel of a variant (first ``train_cases`` cases, ``repeats`` samples each)."""
    panel = task.panel("train", repeats=variant.repeats)
    if config.train_cases is not None:
        panel = panel.model_copy(update={"cases": panel.cases[: config.train_cases]})
    return panel


def new_genome(task: Task, llm, prompt: str, panel: CasePanel) -> PanelPromptGenome:
    """A fresh panel genome for ``prompt``, used for held-out evaluation."""
    return PanelPromptGenome(SimpleSystemPromptPhenotype(system_prompt=prompt, llm=llm), **task.functions(llm, panel))


def decimal_or_none(value: Decimal | None) -> str | None:
    """JSON friendly decimal."""
    return None if value is None else str(value)
