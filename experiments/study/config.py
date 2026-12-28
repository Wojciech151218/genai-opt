"""Study configuration: one JSON file describes tasks, variants, seeds, budgets and prices."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Policy = Literal["full", "reuse", "bounded", "adaptive"]
Replacement = Literal["generational", "elitist", "truncation"]


class BudgetSpec(BaseModel, extra="forbid"):
    """Limits of the optimisation (and, separately, of the final evaluation)."""

    max_calls: int | None = None
    max_tokens: int | None = None
    max_cost_usd: Decimal | None = None
    input_bound: int | None = Field(default=None, description="Guaranteed input ceiling per call, in tokens")
    max_concurrency: int | None = None


class PriceSpec(BaseModel, extra="forbid"):
    """A price snapshot. ``simulated`` marks rates that are not what a provider charges."""

    version: str
    effective_date: date
    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    simulated: bool = True


class VariantSpec(BaseModel, extra="forbid"):
    """One method under comparison."""

    name: str = Field(min_length=1)
    policy: Policy = "full"
    replacement: Replacement = "truncation"
    k: int | None = None
    policy_params: dict[str, Any] = Field(default_factory=dict)
    repeats: int = Field(default=1, ge=1)


class EstimateSpec(BaseModel, extra="forbid"):
    """Average tokens per call, for cost estimates before anything is paid for."""

    generation_in: int = 600
    generation_out: int = 250
    judge_in: int = 700
    judge_out: int = 60
    operator_in: int = 500
    operator_out: int = 150


class StudyConfig(BaseModel, extra="forbid"):
    """Everything that defines a study. Its hash is stored in every run manifest."""

    study_id: str = Field(min_length=1)
    task: Literal["haiku", "synthetic"] = "haiku"
    backend: Literal["fake", "openai"] = "fake"
    model: str = "offline-sim"
    population_size: int = Field(default=6, ge=2)
    iterations: int = Field(default=2, ge=1)
    mutation_rate: float = 0.35
    train_cases: int | None = Field(default=None, description="Use only the first N training cases")
    seeds: list[int] = Field(default_factory=lambda: [0])
    variants: list[VariantSpec]
    freeze_before_test: bool = Field(
        default=False,
        description="Stop after validation; winners are frozen by `finalize` before any test case is scored",
    )
    randomize_order: bool = Field(default=True, description="Shuffle the variants within each seed, reproducibly")
    order_seed: int = 0
    baseline: bool = Field(default=True, description="Also evaluate the best seed prompt on validation and test")
    validation_finalists: int = Field(default=3, ge=1)
    validation_repeats: int = Field(default=1, ge=1)
    test_repeats: int = Field(default=1, ge=1)
    budget: BudgetSpec | None = None
    final_budget: BudgetSpec | None = None
    prices: PriceSpec | None = None
    estimate: EstimateSpec = Field(default_factory=EstimateSpec)

    @model_validator(mode="after")
    def _check(self) -> StudyConfig:
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            raise ValueError("Variant names must be unique")
        if not self.variants or not self.seeds:
            raise ValueError("A study needs variants and seeds")
        for variant in self.variants:
            if variant.policy in {"bounded", "adaptive"} and variant.replacement != "truncation":
                raise ValueError(f"{variant.name}: {variant.policy} needs truncation replacement")
        if self.backend == "openai" and (self.budget is None or self.prices is None):
            raise ValueError("A paid backend requires a budget and a price snapshot")
        return self

    def config_hash(self) -> str:
        """Content hash of the configuration."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_config(path: str | Path) -> StudyConfig:
    """Read and validate a study configuration file."""
    return StudyConfig.model_validate_json(Path(path).read_text())
