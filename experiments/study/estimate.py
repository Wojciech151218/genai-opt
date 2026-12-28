"""Predict the size and cost of a study before anything is run or paid for.

The estimate is deliberately conservative: it assumes every response reaches the
judge and that no evaluation is skipped, so bounded and adaptive variants are
shown at their upper limit. Token counts come from the configuration's averages,
and prices from its price snapshot. Nothing here is a measurement.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from experiments.study.config import StudyConfig, VariantSpec
from experiments.study.tasks import get_task, train_panel


def _cost(config: StudyConfig, calls: dict[str, int]) -> tuple[int, int, Decimal | None]:
    e = config.estimate
    tokens_in = calls["generation"] * e.generation_in + calls["judge"] * e.judge_in + calls["operator"] * e.operator_in
    tokens_out = (
        calls["generation"] * e.generation_out + calls["judge"] * e.judge_out + calls["operator"] * e.operator_out
    )
    if config.prices is None:
        return tokens_in, tokens_out, None
    p = config.prices
    usd = (p.input_usd_per_million * tokens_in + p.output_usd_per_million * tokens_out) / 1_000_000
    return tokens_in, tokens_out, usd


def estimate_variant(config: StudyConfig, variant: VariantSpec) -> dict[str, Any]:
    """Calls, tokens and USD of one run of ``variant`` (upper-limit assumptions)."""
    task = get_task(config.task)
    cases = len(train_panel(task, config, variant).cases)
    repeats = variant.repeats
    size = config.population_size
    per_population = size * cases * repeats
    iterations = config.iterations
    parents = per_population * (iterations if variant.policy == "full" else 1)
    offspring = per_population * iterations
    extra = 0
    if variant.policy == "adaptive":
        params = variant.policy_params
        rounds = params.get("max_rounds", 10)
        cap = params.get("max_extra_samples")
        extra = (min(cap, rounds * size * 2) if cap is not None else rounds * size * 2) * iterations
    samples = parents + offspring + extra
    operators = size * iterations + int(size * config.mutation_rate + 0.999) * iterations
    validation_cases = len(task.panel("validation").cases)
    test_cases = len(task.panel("test").cases)
    finals = (
        config.validation_finalists * validation_cases * config.validation_repeats + test_cases * config.test_repeats
    )
    if config.baseline:
        from experiments.study.runner import task_seed_prompts

        finals += len(task_seed_prompts(config.task)) * validation_cases * config.validation_repeats
        finals += test_cases * config.test_repeats
    optimisation = {"generation": samples, "judge": samples, "operator": operators}
    final = {"generation": finals, "judge": finals, "operator": 0}
    out: dict[str, Any] = {"variant": variant.name, "policy": variant.policy}
    for label, calls in (("optimisation", optimisation), ("final", final)):
        tokens_in, tokens_out, usd = _cost(config, calls)
        out[label] = {
            "calls": sum(calls.values()),
            "by_role": calls,
            "tokens": tokens_in + tokens_out,
            "cost_usd": None if usd is None else str(usd),
        }
    return out


def estimate_study(config: StudyConfig) -> dict[str, Any]:
    """Estimate every variant and seed, and compare the total with the configured limits."""
    variants = [estimate_variant(config, v) for v in config.variants]
    seeds = len(config.seeds)
    total_calls = sum(v["optimisation"]["calls"] + v["final"]["calls"] for v in variants) * seeds
    costs = [v["optimisation"]["cost_usd"] for v in variants] + [v["final"]["cost_usd"] for v in variants]
    total_cost = None if any(c is None for c in costs) else str(sum(Decimal(c) for c in costs) * seeds)
    limit = config.budget.max_cost_usd if config.budget else None
    per_run_limit_total = None if limit is None else limit * len(config.variants) * seeds
    return {
        "study_id": config.study_id,
        "kind": "estimate, not a measurement; assumes every response is judged and nothing is skipped",
        "price_source": ("simulated" if config.prices.simulated else "provider") if config.prices else "none",
        "runs": len(config.variants) * seeds,
        "variants": variants,
        "total_calls": total_calls,
        "total_cost_usd": total_cost,
        "configured_cost_limit_total_usd": None if per_run_limit_total is None else str(per_run_limit_total),
        "within_limit": None
        if total_cost is None or per_run_limit_total is None
        else Decimal(total_cost) <= per_run_limit_total,
    }
