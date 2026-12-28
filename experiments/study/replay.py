"""Replay a finished run under another evaluation policy, without any model call.

A full run leaves a table of every candidate x case x sample it scored. Replay
re-decides each generation on the *same* parents and offspring: the policy is
shown only the samples it asks for, the survivors it would pick are compared with
the ones the full run picked, and the cost it would have caused is added up from
the recorded per-sample costs. It never explores the offspring a different
decision would have produced, and it reads nothing but the run's own files.

A sample the policy asks for but the run never took makes that generation
*incomplete*; it is counted and reported, not guessed.
"""

from __future__ import annotations

import asyncio
import csv
import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from experiments.case_panel import Case, CasePanel, LocalScore, PanelPromptGenome, sample_index
from experiments.study.config import StudyConfig, VariantSpec
from experiments.study.offline_model import OfflineChatModel
from experiments.study.tasks import make_policy
from genai_opt.adapters.simple_system_prompt_genome import SimpleSystemPromptPhenotype
from genai_opt.optimizer_engine import Population, ReuseEvaluation, truncation_replacement
from genai_opt.optimizer_engine.genome import Genome
from genai_opt.optimizer_engine.operation import Operation
from genai_opt.optimizer_engine.utils.timed_operation import AdapterResult

# Replay never calls a model; the phenotype only needs some model object.
_PLACEHOLDER_LLM = OfflineChatModel()


class MissingSampleError(LookupError):
    """The policy asked for a sample the run did not take."""


@dataclass
class SampleRow:
    """Everything recorded about one candidate x case x sample."""

    score: float | None = None
    local_score: float | None = None
    judge_part: float | None = None
    generation_cost: Decimal = Decimal(0)
    judge_cost: Decimal = Decimal(0)
    has_generation: bool = False
    has_judge: bool = False


def _number(value: str) -> float | None:
    return float(value) if value not in ("", None) else None


def load_samples(run_dir: Path) -> dict[tuple[str, str, int, int], SampleRow]:
    """Read ``trials.csv`` into rows keyed by (genome, case, sample, iteration)."""
    rows: dict[tuple[str, str, int, int], SampleRow] = {}
    with (run_dir / "trials.csv").open() as handle:
        for record in csv.DictReader(handle):
            if record["status"] != "complete" or record["phase"] != "evaluate_offspring":
                continue
            key = (record["genome_id"], record["case_id"], int(record["sample"] or 0), int(record["iteration"]))
            row = rows.setdefault(key, SampleRow())
            if record["local_score"] != "":
                row.local_score = float(record["local_score"])
            if record["judge_part"] != "":
                row.judge_part = float(record["judge_part"])
            if record["score"] != "":
                row.score = float(record["score"])
            if int(record["generation_calls"] or 0):
                row.has_generation = True
                row.generation_cost += Decimal(record["generation_cost_usd"] or 0)
            if int(record["judge_calls"] or 0):
                row.has_judge = True
                row.judge_cost += Decimal(record["judge_cost_usd"] or 0)
    return rows


class _Fixed(Genome):
    """A parent with a recorded score. It has no work left to do."""

    def __init__(self, genome_id: str, fitness: float):
        super().__init__(genome_id)
        self.genome_id = genome_id
        self._fitness = fitness

    async def invoke(self) -> Operation:
        return Operation(self.phenotype)

    async def evaluate(self) -> Operation:
        return Operation(self._fitness)

    async def mutate(self) -> Operation:
        raise NotImplementedError("A replayed parent is never changed")

    async def crossover(self, other) -> Operation:
        raise NotImplementedError("A replayed parent is never changed")


@dataclass
class _Source:
    rows: dict[tuple[str, str, int, int], SampleRow]
    iteration: int
    two_part: bool
    judge_max: float
    generations: set[tuple[str, str, int]] = field(default_factory=set)
    judged: set[tuple[str, str, int]] = field(default_factory=set)

    def row(self, genome_id: str, case_id: str) -> tuple[SampleRow, tuple[str, str, int]]:
        index = sample_index.get() or 0
        key = (genome_id, case_id, index)
        row = self.rows.get((*key, self.iteration))
        if row is None or row.score is None:
            raise MissingSampleError(f"{genome_id} / {case_id} / sample {index}")
        return row, key


def _functions(source: _Source) -> dict[str, Any]:
    async def invoke(phenotype: SimpleSystemPromptPhenotype, case: Case):
        _, key = source.row(str(phenotype.system_prompt), case.case_id)
        source.generations.add(key)
        return str(phenotype.system_prompt)

    async def evaluate(genome_id: str, case: Case):
        row, key = source.row(genome_id, case.case_id)
        if not source.two_part:
            if row.has_judge:
                source.judged.add(key)
            return row.score
        local = row.local_score if row.local_score is not None else row.score
        return AdapterResult(LocalScore(local, source.judge_max, skip_judge=not row.has_judge))

    async def judge(genome_id: str, case: Case, local: LocalScore):
        row, key = source.row(genome_id, case.case_id)
        source.judged.add(key)
        return row.judge_part or 0.0

    functions: dict[str, Any] = {
        "case_invoke_function": invoke,
        "case_evaluate_function": evaluate,
        "mutate_function": lambda p: p,
        "crossover_function": lambda a, b: a,
    }
    if source.two_part:
        functions["case_judge_function"] = judge
    return functions


async def _drain(children: Population, policy: Any, incumbents: list[Any], survivors: int) -> None:
    stream = children.evaluate_population_stream(
        evaluation_policy=policy, phase="evaluate_offspring", incumbents=incumbents, survivors=survivors
    )
    async for _ in stream:
        pass


@dataclass
class GenerationReplay:
    """The outcome of one replayed generation."""

    iteration: int
    complete: bool
    recorded_survivors: list[str]
    chosen_survivors: list[str]
    matches: bool
    requested_generations: int
    requested_judge_calls: int
    replay_cost_usd: str
    recorded_cost_usd: str
    pruned: int
    recorded_judge_calls: int = 0
    error: str | None = None


def replay_run(run_dir: Path, config: StudyConfig, variant: VariantSpec, k: int | None = None) -> dict[str, Any]:
    """Re-decide every generation of a finished run under ``variant`` (a policy and its parameters)."""
    from experiments.study.tasks import get_task

    task = get_task(config.task)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Only a complete run can be replayed")
    generations = json.loads((run_dir / "generations.json").read_text())
    rows = load_samples(run_dir)
    source_variant = VariantSpec.model_validate(manifest["variant"])
    survivors = k or source_variant.k or config.population_size
    train = task.panel("train", repeats=source_variant.repeats)
    if config.train_cases is not None:
        train = train.model_copy(update={"cases": train.cases[: config.train_cases]})
    two_part = task.judge_max > 0

    results: list[GenerationReplay] = []
    for generation in generations:
        iteration = generation["iteration"]
        source = _Source(rows, iteration, two_part, task.judge_max)
        panel = CasePanel(name=train.name, split=train.split, cases=train.cases, repeats=train.repeats)
        functions = _functions(source)
        parents = [_Fixed(p["id"], p["fitness"]) for p in generation["parents"] if p["fitness"] is not None]
        offspring = [
            PanelPromptGenome(
                SimpleSystemPromptPhenotype(system_prompt=state["id"], llm=_PLACEHOLDER_LLM), panel=panel, **functions
            )
            for state in generation["offspring"]
        ]
        for genome, state in zip(offspring, generation["offspring"], strict=True):
            genome.genome_id = state["id"]
        for parent in parents:
            asyncio.run(Population([parent]).evaluate_population())
        pool = Population(parents)
        children = Population(offspring)
        policy = make_policy(variant)
        error = None
        try:
            asyncio.run(_drain(children, policy, pool.population, survivors))
        except MissingSampleError as exc:
            error = f"missing sample: {exc}"
        complete = error is None
        chosen: list[str] = []
        if complete:
            chosen = [g.genome_id for g in truncation_replacement(survivors)(pool, children).population]
        recorded_cost = sum(
            (r.generation_cost + r.judge_cost for key, r in rows.items() if key[3] == iteration),
            Decimal(0),
        )
        cost = Decimal(0)
        for gid, case_id, index in source.generations:
            cost += rows[(gid, case_id, index, iteration)].generation_cost
        for gid, case_id, index in source.judged:
            cost += rows[(gid, case_id, index, iteration)].judge_cost
        results.append(
            GenerationReplay(
                iteration=iteration,
                complete=complete,
                recorded_survivors=generation["survivors"],
                chosen_survivors=chosen,
                matches=complete and set(chosen) == set(generation["survivors"]),
                requested_generations=len(source.generations),
                requested_judge_calls=len(source.judged),
                replay_cost_usd=str(cost),
                recorded_cost_usd=str(recorded_cost),
                pruned=sum(g.is_pruned for g in offspring),
                recorded_judge_calls=sum(1 for key, r in rows.items() if key[3] == iteration and r.has_judge),
                error=error,
            )
        )
    done = [r for r in results if r.complete]
    summary = {
        "run_id": manifest["run_id"],
        "policy": variant.policy,
        "policy_params": variant.policy_params,
        "survivors": survivors,
        "generations": len(results),
        "complete_generations": len(done),
        "incomplete_generations": len(results) - len(done),
        "top_k_mismatches": sum(not r.matches for r in done),
        "replay_cost_usd": str(sum((Decimal(r.replay_cost_usd) for r in done), Decimal(0))),
        "recorded_cost_usd": str(sum((Decimal(r.recorded_cost_usd) for r in done), Decimal(0))),
        "requested_judge_calls": sum(r.requested_judge_calls for r in done),
        "recorded_judge_calls": sum(r.recorded_judge_calls for r in done),
        "price_source": manifest["price_source"],
        "detail": [r.__dict__ for r in results],
    }
    (run_dir / f"replay_{variant.policy}.json").write_text(json.dumps(summary, indent=2))
    return summary


def replay_study(
    config: StudyConfig, root: Path, policy: str, params: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Replay every complete run that used full evaluation, under ``policy``."""
    variant = VariantSpec(name=f"replay-{policy}", policy=policy, policy_params=params or {})  # type: ignore[arg-type]
    out = []
    for run_dir in sorted((root / config.study_id).glob("*/manifest.json")):
        manifest = json.loads(run_dir.read_text())
        if manifest["status"] == "complete" and manifest["variant"]["policy"] == "full":
            out.append(replay_run(run_dir.parent, config, variant))
    return out


__all__ = ["MissingSampleError", "ReuseEvaluation", "load_samples", "replay_run", "replay_study"]
