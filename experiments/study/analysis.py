# ruff: noqa: E501
"""Paired analysis of a finished study: quality, savings, tolerance and TOP-K agreement.

Everything is computed from the stored files. Runs are paired by seed; a seed that lacks
the baseline (or the method) is left out and reported. Intervals are percentile
bootstraps of the mean of the paired differences, so with few seeds they are wide and
the report says so instead of hiding it. Failing to find a difference never proves that
there is none: the tolerance verdict needs the lower bound of the interval above ``-delta``.
"""

from __future__ import annotations

import json
import random
import statistics
from decimal import Decimal
from pathlib import Path
from typing import Any

SMALL_SAMPLE = 5


def bootstrap_ci(
    values: list[float], *, resamples: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean. A single value gives a degenerate interval."""
    if not values:
        raise ValueError("No values to resample")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    low = means[int((alpha / 2) * resamples)]
    high = means[min(int((1 - alpha / 2) * resamples), resamples - 1)]
    return low, high


def _verdict(low: float, high: float, delta: float) -> str:
    if low > -delta:
        return "within tolerance"
    if high < -delta:
        return "quality loss beyond tolerance"
    return "inconclusive"


def _cost(summary: dict[str, Any]) -> Decimal | None:
    value = summary["optimisation_usage"]["total"]["cost_usd"]
    return None if value is None else Decimal(value)


def _score(summary: dict[str, Any], key: str = "test_score") -> float | None:
    return (summary["final"]["evolved"] or {}).get(key)


def _summarise(values: list[float], *, resamples: int, seed: int, delta: float | None = None) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    low, high = bootstrap_ci(values, resamples=resamples, seed=seed)
    out: dict[str, Any] = {
        "n": len(values),
        "mean": sum(values) / len(values),
        "sd": statistics.stdev(values) if len(values) > 1 else None,
        "ci95": [low, high],
        "values": values,
    }
    if len(values) < SMALL_SAMPLE:
        out["precision_warning"] = f"only {len(values)} paired runs; the interval is not precise"
    if delta is not None:
        out["verdict"] = _verdict(low, high, delta)
    return out


def analyse(
    summaries: list[dict[str, Any]],
    *,
    baseline: str = "full",
    delta: float = 3.0,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare every method with ``baseline`` on paired seeds."""
    by_variant: dict[str, dict[int, dict[str, Any]]] = {}
    for s in summaries:
        by_variant.setdefault(s["variant"], {})[s["seed"]] = s
    if baseline not in by_variant:
        raise ValueError(f"No runs of the baseline variant {baseline!r}")
    reference = by_variant[baseline]
    methods: dict[str, Any] = {}
    for variant, runs in sorted(by_variant.items()):
        scores = [_score(s) for s in runs.values() if _score(s) is not None]
        validation = [_score(s, "validation_score") for s in runs.values() if _score(s, "validation_score") is not None]
        gaps = [
            _score(s, "validation_score") - _score(s)
            for s in runs.values()
            if _score(s) is not None and _score(s, "validation_score") is not None
        ]
        entry: dict[str, Any] = {
            "runs": len(runs),
            "test_score": _summarise(scores, resamples=resamples, seed=seed),
            "validation_score": _summarise(validation, resamples=resamples, seed=seed),
            "validation_minus_test": _summarise(gaps, resamples=resamples, seed=seed),
            "calls": {
                "optimisation": [s["optimisation_usage"]["total"]["calls"] for s in runs.values()],
                "judge": [s["optimisation_usage"]["by_role"].get("judge", {}).get("calls", 0) for s in runs.values()],
                "final": [s["final"]["usage"]["total"]["calls"] for s in runs.values()],
            },
            "iterations_done": [s["iterations_done"] for s in runs.values()],
            "stop_reasons": sorted({s["stop_reason"] or "none" for s in runs.values()}),
        }
        if variant != baseline:
            paired = sorted(set(runs) & set(reference))
            entry["paired_seeds"] = paired
            entry["unpaired_seeds"] = sorted(set(runs) ^ set(reference))
            diffs = [
                _score(runs[s]) - _score(reference[s])
                for s in paired
                if _score(runs[s]) is not None and _score(reference[s]) is not None
            ]
            entry["quality_difference"] = _summarise(diffs, resamples=resamples, seed=seed, delta=delta)
            savings = []
            for s in paired:
                base, own = _cost(reference[s]), _cost(runs[s])
                if base and own is not None and base > 0:
                    savings.append(float(100 * (1 - own / base)))
            entry["saving_percent"] = _summarise(savings, resamples=resamples, seed=seed)
            if savings:
                entry["saving_percent"]["verdict"] = (
                    "saving confirmed" if entry["saving_percent"]["ci95"][0] > 0 else "inconclusive"
                )
        methods[variant] = entry
    return {
        "baseline": baseline,
        "delta": delta,
        "resamples": resamples,
        "price_source": sorted({s["price_source"] for s in summaries}),
        "note": "intervals are bootstrap percentile intervals of paired differences; independent runs are the unit",
        "methods": methods,
    }


def top_k_agreement(study_dir: Path) -> list[dict[str, Any]]:
    """For P2: replayed decisions, TOP-K disagreements and the share of judge calls skipped."""
    out = []
    for path in sorted(study_dir.glob("*/replay_*.json")):
        data = json.loads(path.read_text())
        recorded = data.get("recorded_judge_calls", 0)
        requested = data["requested_judge_calls"]
        out.append(
            {
                "run_id": data["run_id"],
                "policy": data["policy"],
                "comparisons": data["complete_generations"],
                "incomplete": data["incomplete_generations"],
                "top_k_mismatches": data["top_k_mismatches"],
                "judge_calls_recorded": recorded,
                "judge_calls_requested": requested,
                "judge_calls_skipped_percent": None if not recorded else 100 * (1 - requested / recorded),
                "cost_saving_percent": None
                if Decimal(data["recorded_cost_usd"]) == 0
                else float(100 * (1 - Decimal(data["replay_cost_usd"]) / Decimal(data["recorded_cost_usd"]))),
                "price_source": data["price_source"],
            }
        )
    return out


def difference_dotplot(analysis: dict[str, Any], path: Path) -> None:
    """Every paired quality difference as a dot, with its mean and interval, no smoothing."""
    methods = {
        k: v for k, v in analysis["methods"].items() if "quality_difference" in v and v["quality_difference"]["n"]
    }
    width, height, left, top = 640, 60 + 70 * max(len(methods), 1), 150, 40
    values = [x for m in methods.values() for x in m["quality_difference"]["values"]] + [
        -analysis["delta"],
        analysis["delta"],
        0.0,
    ]
    low, high = min(values) - 1, max(values) + 1

    def x(v: float) -> float:
        return left + (v - low) / (high - low) * (width - left - 30)

    body = [f'<line x1="{x(0):.1f}" y1="{top}" x2="{x(0):.1f}" y2="{height - 20}" stroke="black"/>']
    for sign in (-1, 1):
        body.append(
            f'<line x1="{x(sign * analysis["delta"]):.1f}" y1="{top}" x2="{x(sign * analysis["delta"]):.1f}" y2="{height - 20}" stroke="#999" stroke-dasharray="4"/>'
        )
    for row, (name, m) in enumerate(methods.items()):
        y = top + 30 + row * 70
        d = m["quality_difference"]
        body.append(f'<text x="10" y="{y + 4}" font-family="sans-serif" font-size="12">{name}</text>')
        body.append(
            f'<line x1="{x(d["ci95"][0]):.1f}" y1="{y}" x2="{x(d["ci95"][1]):.1f}" y2="{y}" stroke="#1b6ca8" stroke-width="3"/>'
        )
        for v in d["values"]:
            body.append(f'<circle cx="{x(v):.1f}" cy="{y - 12}" r="3.5" fill="#555"/>')
        body.append(f'<rect x="{x(d["mean"]) - 4:.1f}" y="{y - 4}" width="8" height="8" fill="#c8553d"/>')
    svg = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect width="{width}" height="{height}" fill="white"/>',
            f'<text x="{width / 2}" y="20" text-anchor="middle" font-family="sans-serif" font-size="14">Paired test-score difference against {analysis["baseline"]} (dashed: +-delta)</text>',
            *body,
            "</svg>",
        ]
    )
    path.write_text(svg)


def write_analysis(study_dir: Path, **options: Any) -> dict[str, Path]:
    """Compute the analysis from ``summary.json`` files and write JSON and a plot."""
    summaries = [json.loads(p.read_text()) for p in sorted(study_dir.glob("*/summary.json"))]
    if not summaries:
        raise FileNotFoundError(f"No finished runs in {study_dir}")
    out = study_dir / "report"
    out.mkdir(exist_ok=True)
    result = analyse(summaries, **options)
    result["top_k_agreement"] = top_k_agreement(study_dir)
    (out / "analysis.json").write_text(json.dumps(result, indent=2))
    difference_dotplot(result, out / "paired_differences.svg")
    return {"analysis.json": out / "analysis.json", "paired_differences.svg": out / "paired_differences.svg"}
