"""Run a study: variants x seeds, each in its own directory with a manifest.

Layout (``<root>/<study_id>/<run_id>/``): ``manifest.json``, ``run.db`` (the engine
checkpoints), ``events.jsonl`` (one line per finished phase), ``trials.csv``,
``generations.json`` and ``summary.json``.

Running the same configuration again *resumes* an unfinished run and *skips* a
finished one. A changed configuration is refused. ``new_trial=True`` starts a fresh
run next to the old one (``<run_id>-t2`` and so on) and never touches it.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import time
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from experiments.case_panel import PanelPromptGenome
from experiments.study.config import StudyConfig, VariantSpec
from experiments.study.tasks import (
    Task,
    get_task,
    make_budget,
    make_llm,
    make_policy,
    make_prices,
    make_replacement,
    new_genome,
    train_panel,
)
from genai_opt.optimizer_engine import (
    BudgetExceeded,
    FullEvaluation,
    Population,
    SqliteCheckpointer,
)
from genai_opt.optimizer_engine.budget import UsageSummary
from genai_opt.optimizer_engine.budget.manager import BudgetManager
from genai_opt.optimizer_engine.engine_state import IterationPhase
from genai_opt.optimizer_engine.experiment_controller.experiment_controller import ExperimentController
from genai_opt.optimizer_engine.iteration_metadata import IterationMetadata

DEFAULT_ROOT = Path(".checkpoints/studies")


class StudyError(RuntimeError):
    """A run cannot be started or resumed as asked."""


class StudyRecorder(ExperimentController):
    """Appends one line per finished phase, so a resumed process keeps the earlier history."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    async def setup(self) -> None:
        """Nothing to prepare."""

    async def control_iteration(self, iteration_metadata: IterationMetadata) -> None:
        """Write the phase summary and the state of every genome it touched."""
        meta = iteration_metadata
        event = {
            "iteration": meta.iteration,
            "phase": meta.phase.value if meta.phase else None,
            "wall_clock_seconds": meta.wall_clock_seconds,
            "pruned_count": meta.pruned_count,
            "skipped_stages": meta.skipped_stages,
            "reused_count": meta.reused_count,
            "calls": meta.usage.calls,
            "states": [
                {
                    "id": s.genome_id,
                    "parents": s.parent_ids,
                    "prompt": str(s.phenotype.system_prompt),
                    "fitness": s.fitness,
                    "status": s.evaluation_status,
                }
                for s in meta.phenotype_states
            ],
        }
        with self.path.open("a") as handle:
            handle.write(json.dumps(event) + "\n")


def run_id_for(variant: VariantSpec, seed: int, trial: int = 1) -> str:
    """Stable identifier of a run: variant, seed and trial number."""
    base = f"{variant.name}-seed{seed}"
    return base if trial == 1 else f"{base}-t{trial}"


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code_version() -> dict[str, Any]:
    """The code and dependency versions a run was produced with."""
    packages = {}
    for name in ("langchain-core", "langchain", "pydantic", "cmudict", "genai-opt"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "packages": packages,
    }


def manifest_for(config: StudyConfig, variant: VariantSpec, seed: int, run_id: str, task: Task) -> dict[str, Any]:
    """Everything needed to say what a run was."""
    panels = {split: task.panel(split, repeats=1).fingerprint() for split in ("train", "validation", "test")}
    return {
        "run_id": run_id,
        "study_id": config.study_id,
        "config_hash": config.config_hash(),
        "status": "running",
        "seed": seed,
        "variant": variant.model_dump(mode="json"),
        "task": config.task,
        "backend": config.backend,
        "model": config.model,
        "population_size": config.population_size,
        "iterations": config.iterations,
        "mutation_rate": config.mutation_rate,
        "panel_fingerprints": panels,
        "budget": config.budget.model_dump(mode="json") if config.budget else None,
        "final_budget": config.final_budget.model_dump(mode="json") if config.final_budget else None,
        "prices": config.prices.model_dump(mode="json") if config.prices else None,
        "price_source": ("simulated" if config.prices.simulated else "provider") if config.prices else "none",
        "code": code_version(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str))


def _usage(calls) -> dict[str, Any]:
    by_role: dict[str, list] = defaultdict(list)
    for call in calls:
        by_role[call.role].append(call)

    def pack(summary: UsageSummary) -> dict[str, Any]:
        return {
            "calls": summary.calls,
            "tokens_in": summary.tokens_in,
            "tokens_out": summary.tokens_out,
            "cost_usd": str(summary.cost_usd) if summary.cost_complete else None,
            "usage_complete": summary.usage_complete,
        }

    return {
        "total": pack(UsageSummary.from_calls(list(calls))),
        "by_role": {role: pack(UsageSummary.from_calls(items)) for role, items in sorted(by_role.items())},
    }


TRIAL_COLUMNS = [
    "run_id", "genome_id", "case_id", "sample", "attempt", "iteration", "phase", "status", "score",
    "local_score", "judge_part", "extra_sample", "reason", "valid_structure",
    "generation_calls", "generation_tokens", "generation_cost_usd", "judge_calls", "judge_tokens", "judge_cost_usd",
]  # fmt: skip


def write_trials(run_id: str, progress, path: Path) -> int:
    """Write one row per sample stage, joined with the provider calls it caused."""
    by_operation: dict[str, list] = defaultdict(list)
    for call in progress.calls:
        by_operation[call.operation_id].append(call)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIAL_COLUMNS)
        writer.writeheader()
        for trial in progress.trials:
            diagnostics = trial.diagnostics or {}
            row = {
                "run_id": run_id,
                "genome_id": trial.genome_id,
                "case_id": trial.case_id,
                "sample": diagnostics.get("repeat", ""),
                "attempt": trial.attempt,
                "iteration": trial.iteration,
                "phase": trial.phase,
                "status": trial.status,
                "score": "" if trial.score is None else trial.score,
                "local_score": diagnostics.get("local_score", ""),
                "judge_part": diagnostics.get("judge_part", ""),
                "extra_sample": diagnostics.get("extra_sample", False),
                "reason": diagnostics.get("reason", ""),
                "valid_structure": diagnostics.get("valid_structure", ""),
            }
            for label, operation_id in (("generation", trial.invocation_id), ("judge", trial.evaluation_id)):
                calls = by_operation.get(operation_id or "", [])
                known = all(c.cost_usd is not None for c in calls)
                row[f"{label}_calls"] = len(calls)
                row[f"{label}_tokens"] = sum((c.tokens_in or 0) + (c.tokens_out or 0) for c in calls)
                row[f"{label}_cost_usd"] = str(sum(c.cost_usd or 0 for c in calls)) if calls and known else ""
            writer.writerow(row)
    return len(progress.trials)


def build_generations(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parents, offspring and survivors of every iteration, as the full run saw them."""
    generations: list[dict[str, Any]] = []
    parents: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for event in events:
        phase = event["phase"]
        if phase == IterationPhase.EVALUATE_POPULATION.value:
            parents = event["states"]
        elif phase == IterationPhase.EVALUATE_OFFSPRING.value:
            current = {"iteration": event["iteration"], "parents": parents, "offspring": event["states"]}
        elif phase == IterationPhase.REPLACE.value and current is not None:
            current["survivors"] = [s["id"] for s in event["states"]]
            generations.append(current)
            parents, current = event["states"], None
    return generations


def _read_events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


async def _evaluate_group(task: Task, llm, prompts: list[str], panel, config: StudyConfig, split: str, phase: str):
    """Score prompts on a held-out panel with the public evaluation API, in an accounted phase."""
    final = BudgetManager(make_budget(config.final_budget, config.model), make_prices(config.prices, config.model))
    genomes = [new_genome(task, llm, prompt, panel) for prompt in prompts]
    error = None
    with final.phase_scope(phase, 0, split):  # type: ignore[arg-type]
        try:
            await Population(genomes).evaluate_population(evaluation_policy=FullEvaluation())
        except BudgetExceeded as exc:
            error = str(exc)
    scores = [g.evaluation if g.has_complete_evaluation else None for g in genomes]
    return scores, genomes, final.calls, error


def _finalists(population, count: int) -> list[str]:
    ranked = sorted(population.population, key=lambda g: g.evaluation, reverse=True)
    finalists: list[str] = []
    for genome in ranked:
        prompt = str(genome.phenotype.system_prompt)
        if prompt not in finalists:
            finalists.append(prompt)
        if len(finalists) == count:
            break
    return finalists


def _evaluate(task, llm, config, prompts, panel, split, phase):
    scores, genomes, used, error = asyncio.run(_evaluate_group(task, llm, prompts, panel, config, split, phase))
    return scores, genomes, used, error


def select_winner(task: Task, llm, config: StudyConfig, prompts: list[str], label: str):
    """Score ``prompts`` on validation and pick the best one. Test data is never touched."""
    panel = task.panel("validation", repeats=config.validation_repeats)
    scores, _, used, error = _evaluate(task, llm, config, prompts, panel, "validation", f"validation_{label}")
    if error or any(s is None for s in scores):
        return {"error": error or "incomplete validation"}, used
    best = max(range(len(prompts)), key=lambda i: scores[i])
    return {
        "candidates": prompts,
        "validation_scores": scores,
        "winner_prompt": prompts[best],
        "validation_score": scores[best],
    }, used


def test_winner(task: Task, llm, config: StudyConfig, prompt: str, label: str):
    """Score one frozen winner on the test panel."""
    test = task.panel("test", repeats=config.test_repeats)
    scores, genomes, used, error = _evaluate(task, llm, config, [prompt], test, "test", f"test_{label}")
    result: dict[str, Any] = {"test_score": scores[0], "error": error}
    if genomes[0].has_complete_evaluation:
        result["test_by_case"] = {case: sum(v) / len(v) for case, v in genomes[0].sample_scores().items()}
    return result, used


test_winner.__test__ = False  # type: ignore[attr-defined]  # not a pytest test


def final_evaluation(task: Task, llm, config: StudyConfig, population) -> dict[str, Any]:
    """Pick finalists on validation, then evaluate the winner (and the best seed prompt) on test.

    With ``freeze_before_test`` the test step is left out; ``finalize_study`` does it after
    every winner of the study has been frozen.
    """
    calls: list[Any] = []

    def one(prompts, label):
        picked, used = select_winner(task, llm, config, prompts, label)
        calls.extend(used)
        if "error" not in picked and not config.freeze_before_test:
            tested, used = test_winner(task, llm, config, picked["winner_prompt"], label)
            calls.extend(used)
            picked.update(tested)
        elif "error" not in picked:
            picked.update(test_score=None, error=None)
        return picked

    evolved = one(_finalists(population, config.validation_finalists), "evolved")
    baseline = one(list(task_seed_prompts(config.task)), "baseline") if config.baseline else None
    return {"evolved": evolved, "baseline": baseline, "usage": _usage(calls)}


def task_seed_prompts(task_name: str) -> tuple[str, ...]:
    """The starting prompts of a task."""
    if task_name == "haiku":
        from experiments.haiku_experiment import SEED_SYSTEM_PROMPTS
    else:
        from experiments.synthetic_data_experiment import SEED_SYSTEM_PROMPTS
    return tuple(str(p) for p in SEED_SYSTEM_PROMPTS)


def run_one(
    config: StudyConfig,
    variant: VariantSpec,
    seed: int,
    root: Path = DEFAULT_ROOT,
    *,
    new_trial: bool = False,
) -> tuple[Path, str]:
    """Run, resume or skip one (variant, seed). Returns the run directory and what was done."""
    study_dir = root / config.study_id
    trial = 1
    run_id = run_id_for(variant, seed, trial)
    if new_trial:
        while (study_dir / run_id).exists():
            trial += 1
            run_id = run_id_for(variant, seed, trial)
    run_dir = study_dir / run_id
    task = get_task(config.task)
    manifest_path = run_dir / "manifest.json"
    action = "started"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["config_hash"] != config.config_hash():
            raise StudyError(
                f"{run_id}: the configuration changed since this run began; use a new study_id or new_trial=True"
            )
        if existing["status"] == "complete":
            return run_dir, "skipped"
        action = "resumed"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = (
        json.loads(manifest_path.read_text())
        if action == "resumed"
        else manifest_for(config, variant, seed, run_id, task)
    )
    manifest["status"] = "running"
    _write(manifest_path, manifest)

    started = time.perf_counter()
    random.seed(seed)
    llm = make_llm(config, seed)
    panel = train_panel(task, config, variant)
    builder = task.build(
        llm,
        panel=panel,
        iterations=config.iterations,
        mutation_rate=config.mutation_rate,
        population_size=config.population_size,
        budget=make_budget(config.budget, config.model),
        prices=make_prices(config.prices, config.model),
        evaluation_policy=make_policy(variant),
        replacement_policy=make_replacement(variant, config.population_size),
    )
    engine = builder.build()
    engine.checkpointer = SqliteCheckpointer(
        run_dir / "run.db",
        run_id,
        restore_context={**task.functions(llm, panel), "llm": llm},
    )
    engine.experiment_controller = StudyRecorder(run_dir / "events.jsonl")
    engine.from_checkpoint()
    try:
        population = engine.run()
        events = _read_events(run_dir / "events.jsonl")
        _write(run_dir / "generations.json", build_generations(events))
        write_trials(run_id, engine.progress, run_dir / "trials.csv")
        final = final_evaluation(task, llm, config, population)
    except BaseException as error:
        manifest.update(status="interrupted", error=f"{type(error).__name__}: {error}")
        _write(manifest_path, manifest)
        raise
    summary = {
        "run_id": run_id,
        "variant": variant.name,
        "policy": variant.policy,
        "seed": seed,
        "price_source": manifest["price_source"],
        "iterations_done": engine.iteration,
        "stop_reason": engine.progress.stop_reason,
        "wall_clock_seconds": time.perf_counter() - started,
        "optimisation_usage": _usage(engine.progress.calls),
        "pruned_total": sum(e["pruned_count"] for e in events),
        "skipped_stages_total": sum(e["skipped_stages"] for e in events),
        "extra_samples": sum(1 for t in engine.progress.trials if (t.diagnostics or {}).get("extra_sample")),
        "final_population": [
            {"id": g.genome_id, "prompt": str(g.phenotype.system_prompt), "fitness": g.evaluation}
            for g in population.population
        ],
        "final": final,
    }
    _write(run_dir / "summary.json", summary)
    manifest.update(status="complete", finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    _write(manifest_path, manifest)
    return run_dir, action


def run_order(config: StudyConfig) -> list[tuple[int, str]]:
    """The (seed, variant) order of a study: paired by seed, shuffled within a seed, reproducibly."""
    order: list[tuple[int, str]] = []
    for seed in config.seeds:
        names = [v.name for v in config.variants]
        if config.randomize_order:
            random.Random(f"{config.order_seed}|{seed}").shuffle(names)
        order.extend((seed, name) for name in names)
    return order


def run_study(config: StudyConfig, root: Path = DEFAULT_ROOT, *, new_trial: bool = False) -> list[tuple[Path, str]]:
    """Run every variant for every seed. The order is recorded in ``run_order.json``."""
    variants = {v.name: v for v in config.variants}
    order = run_order(config)
    study_dir = root / config.study_id
    study_dir.mkdir(parents=True, exist_ok=True)
    _write(study_dir / "run_order.json", [{"seed": seed, "variant": name} for seed, name in order])
    return [run_one(config, variants[name], seed, root, new_trial=new_trial) for seed, name in order]


def finalize_study(config: StudyConfig, root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    """Freeze every winner, then score the frozen winners on the test panel.

    Refuses to start while any planned run is missing or unfinished. The frozen file
    is written once, with a content hash, and is the only source of what is tested:
    nothing is re-selected after test data has been seen.
    """
    study_dir = root / config.study_id
    expected = [run_id_for(v, s) for s in config.seeds for v in config.variants]
    summaries = {}
    for run_id in expected:
        path = study_dir / run_id / "summary.json"
        if not path.exists():
            raise StudyError(f"{run_id} has not finished; every run must finish before the test starts")
        summaries[run_id] = json.loads(path.read_text())
    frozen_path = study_dir / "frozen_winners.json"
    winners = {
        run_id: {
            "evolved": s["final"]["evolved"].get("winner_prompt"),
            "baseline": (s["final"]["baseline"] or {}).get("winner_prompt"),
        }
        for run_id, s in summaries.items()
    }
    digest = hashlib.sha256(json.dumps(winners, sort_keys=True).encode()).hexdigest()
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if frozen["sha256"] != digest:
            raise StudyError("The winners no longer match frozen_winners.json; the selection must not change")
    else:
        frozen = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "config_hash": config.config_hash(),
            "winners": winners,
            "sha256": digest,
        }
        _write(frozen_path, frozen)
    task = get_task(config.task)
    tested = 0
    for run_id, summary in summaries.items():
        final = summary["final"]
        seed = summary["seed"]
        llm = make_llm(config, seed)
        calls: list[Any] = []
        for label, key in (("evolved", "evolved"), ("baseline", "baseline")):
            prompt = frozen["winners"][run_id][key]
            if prompt is None or final[key].get("test_score") is not None:
                continue
            result, used = test_winner(task, llm, config, prompt, label)
            final[key].update(result)
            calls.extend(used)
            tested += 1
        if calls:
            previous = final["usage"]["total"]["calls"]
            final["usage"] = _usage_merge(final["usage"], _usage(calls))
            assert final["usage"]["total"]["calls"] >= previous
            _write(study_dir / run_id / "summary.json", summary)
    return {"frozen": str(frozen_path), "sha256": digest, "tested": tested}


def _usage_merge(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    def add(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        cost = (
            None
            if a["cost_usd"] is None or b["cost_usd"] is None
            else str(Decimal(a["cost_usd"]) + Decimal(b["cost_usd"]))
        )
        return {
            "calls": a["calls"] + b["calls"],
            "tokens_in": a["tokens_in"] + b["tokens_in"],
            "tokens_out": a["tokens_out"] + b["tokens_out"],
            "cost_usd": cost,
            "usage_complete": a["usage_complete"] and b["usage_complete"],
        }

    roles = set(first["by_role"]) | set(second["by_role"])
    empty = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": "0", "usage_complete": True}
    return {
        "total": add(first["total"], second["total"]),
        "by_role": {r: add(first["by_role"].get(r, empty), second["by_role"].get(r, empty)) for r in sorted(roles)},
    }


__all__ = ["PanelPromptGenome", "StudyError", "run_one", "run_study"]
