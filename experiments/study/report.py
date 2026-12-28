# ruff: noqa: E501
"""Build tables and plots from the files a study left behind. No optimisation is run."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

REPORT_COLUMNS = [
    "run_id", "variant", "policy", "seed", "price_source", "iterations_done", "stop_reason",
    "calls", "tokens", "cost_usd", "generation_calls", "judge_calls", "operator_calls",
    "pruned", "skipped_stages", "extra_samples", "validation_score", "test_score",
    "baseline_validation_score", "baseline_test_score", "final_calls", "final_cost_usd",
]  # fmt: skip


def load_summaries(study_dir: Path) -> list[dict[str, Any]]:
    """Every ``summary.json`` of a study, in run order."""
    return [json.loads(p.read_text()) for p in sorted(study_dir.glob("*/summary.json"))]


def _row(s: dict[str, Any]) -> dict[str, Any]:
    usage = s["optimisation_usage"]
    roles = usage["by_role"]
    evolved, baseline = s["final"]["evolved"], s["final"]["baseline"] or {}
    return {
        "run_id": s["run_id"],
        "variant": s["variant"],
        "policy": s["policy"],
        "seed": s["seed"],
        "price_source": s["price_source"],
        "iterations_done": s["iterations_done"],
        "stop_reason": s["stop_reason"] or "",
        "calls": usage["total"]["calls"],
        "tokens": usage["total"]["tokens_in"] + usage["total"]["tokens_out"],
        "cost_usd": usage["total"]["cost_usd"] or "",
        "generation_calls": roles.get("generation", {}).get("calls", 0),
        "judge_calls": roles.get("judge", {}).get("calls", 0),
        "operator_calls": roles.get("mutation", {}).get("calls", 0) + roles.get("crossover", {}).get("calls", 0),
        "pruned": s["pruned_total"],
        "skipped_stages": s["skipped_stages_total"],
        "extra_samples": s["extra_samples"],
        "validation_score": evolved.get("validation_score", ""),
        "test_score": evolved.get("test_score", ""),
        "baseline_validation_score": baseline.get("validation_score", ""),
        "baseline_test_score": baseline.get("test_score", ""),
        "final_calls": s["final"]["usage"]["total"]["calls"],
        "final_cost_usd": s["final"]["usage"]["total"]["cost_usd"] or "",
    }


def write_table(summaries: list[dict[str, Any]], path: Path) -> list[dict[str, Any]]:
    """Write one row per run."""
    rows = [_row(s) for s in summaries]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


_PALETTE = ["#1b6ca8", "#c8553d", "#3f8f5f", "#8a5fb5", "#b58a2f", "#555555"]


def _svg(width: int, height: int, body: list[str], title: str) -> str:
    head = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    return "\n".join(
        [
            head,
            f'<rect width="{width}" height="{height}" fill="white"/>',
            f'<text x="{width / 2}" y="20" text-anchor="middle" font-family="sans-serif" font-size="14">{title}</text>',
            *body,
            "</svg>",
        ]
    )


def scatter_quality_cost(rows: list[dict[str, Any]], path: Path) -> None:
    """Test score against optimisation cost, one dot per run, coloured by variant, no smoothing."""
    points = [
        (float(r["cost_usd"]), float(r["test_score"]), r["variant"])
        for r in rows
        if r["cost_usd"] != "" and r["test_score"] != ""
    ]
    width, height, left, bottom = 640, 420, 60, 50
    xs = [p[0] for p in points] or [0.0, 1.0]
    max_x = max(xs) or 1.0
    body = [
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - 20}" y2="{height - bottom}" stroke="black"/>',
        f'<line x1="{left}" y1="40" x2="{left}" y2="{height - bottom}" stroke="black"/>',
        f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle" font-family="sans-serif" font-size="12">optimisation cost (USD)</text>',
        f'<text x="16" y="{height / 2}" font-family="sans-serif" font-size="12" transform="rotate(-90 16 {height / 2})">test score (0-100)</text>',
    ]
    for tick in (0, 25, 50, 75, 100):
        y = (height - bottom) - tick / 100 * (height - bottom - 40)
        body.append(
            f'<text x="{left - 6}" y="{y + 4}" text-anchor="end" font-family="sans-serif" font-size="10">{tick}</text>'
        )
    variants = sorted({p[2] for p in points})
    for cost, score, variant in points:
        x = left + cost / max_x * (width - left - 40)
        y = (height - bottom) - score / 100 * (height - bottom - 40)
        colour = _PALETTE[variants.index(variant) % len(_PALETTE)]
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colour}"/>')
    for n, variant in enumerate(variants):
        body.append(
            f'<rect x="{width - 150}" y="{40 + n * 16}" width="10" height="10" fill="{_PALETTE[n % len(_PALETTE)]}"/>'
        )
        body.append(
            f'<text x="{width - 134}" y="{49 + n * 16}" font-family="sans-serif" font-size="11">{variant}</text>'
        )
    path.write_text(_svg(width, height, body, "Test score against cost"))


def stacked_cost_by_role(rows: list[dict[str, Any]], path: Path) -> None:
    """Calls by role for each variant, averaged over seeds."""
    roles = ["generation_calls", "judge_calls", "operator_calls"]
    variants = sorted({r["variant"] for r in rows})
    means = {
        v: {
            role: sum(r[role] for r in rows if r["variant"] == v) / max(sum(1 for r in rows if r["variant"] == v), 1)
            for role in roles
        }
        for v in variants
    }
    top = max((sum(m.values()) for m in means.values()), default=1) or 1
    width, height, left, bottom = 640, 420, 60, 70
    body = [f'<line x1="{left}" y1="{height - bottom}" x2="{width - 20}" y2="{height - bottom}" stroke="black"/>']
    slot = (width - left - 40) / max(len(variants), 1)
    for i, variant in enumerate(variants):
        y = height - bottom
        for n, role in enumerate(roles):
            h = means[variant][role] / top * (height - bottom - 50)
            y -= h
            body.append(
                f'<rect x="{left + i * slot + slot * 0.2:.1f}" y="{y:.1f}" width="{slot * 0.6:.1f}" height="{h:.1f}" fill="{_PALETTE[n]}"/>'
            )
        body.append(
            f'<text x="{left + i * slot + slot / 2:.1f}" y="{height - bottom + 16}" text-anchor="middle" font-family="sans-serif" font-size="11">{variant}</text>'
        )
    for n, role in enumerate(roles):
        body.append(f'<rect x="{width - 150}" y="{40 + n * 16}" width="10" height="10" fill="{_PALETTE[n]}"/>')
        body.append(
            f'<text x="{width - 134}" y="{49 + n * 16}" font-family="sans-serif" font-size="11">{role.replace("_calls", "")}</text>'
        )
    path.write_text(_svg(width, height, body, f"Provider calls by role (max {top:.0f})"))


def skipped_share(rows: list[dict[str, Any]], path: Path) -> None:
    """Share of evaluation stages skipped by elimination, per run."""
    width, height, left, bottom = 640, 420, 60, 70
    body = [f'<line x1="{left}" y1="{height - bottom}" x2="{width - 20}" y2="{height - bottom}" stroke="black"/>']
    slot = (width - left - 40) / max(len(rows), 1)
    for i, r in enumerate(rows):
        total = r["generation_calls"] + r["skipped_stages"]
        share = r["skipped_stages"] / total if total else 0.0
        h = share * (height - bottom - 50)
        body.append(
            f'<rect x="{left + i * slot + slot * 0.15:.1f}" y="{height - bottom - h:.1f}" width="{slot * 0.7:.1f}" height="{h:.1f}" fill="{_PALETTE[0]}"/>'
        )
        body.append(
            f'<text x="{left + i * slot + slot / 2:.1f}" y="{height - bottom + 14}" text-anchor="end" font-family="sans-serif" font-size="9" transform="rotate(-35 {left + i * slot + slot / 2:.1f} {height - bottom + 14})">{r["run_id"]}</text>'
        )
    path.write_text(_svg(width, height, body, "Share of evaluation stages skipped (0 to 1)"))


def build_report(study_dir: Path) -> dict[str, Path]:
    """Regenerate ``report.csv`` and the SVG plots from the stored summaries."""
    summaries = load_summaries(study_dir)
    if not summaries:
        raise FileNotFoundError(f"No finished runs in {study_dir}")
    out = study_dir / "report"
    out.mkdir(exist_ok=True)
    rows = write_table(summaries, out / "report.csv")
    scatter_quality_cost(rows, out / "quality_vs_cost.svg")
    stacked_cost_by_role(rows, out / "calls_by_role.svg")
    skipped_share(rows, out / "skipped_share.svg")
    replays = []
    for run in sorted(study_dir.glob("*/replay_*.json")):
        data = json.loads(run.read_text())
        replays.append(
            {
                k: data[k]
                for k in (
                    "run_id",
                    "policy",
                    "complete_generations",
                    "incomplete_generations",
                    "top_k_mismatches",
                    "replay_cost_usd",
                    "recorded_cost_usd",
                    "requested_judge_calls",
                    "price_source",
                )
            }
        )
    if replays:
        with (out / "replay.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(replays[0]))
            writer.writeheader()
            writer.writerows(replays)
    return {p.name: p for p in sorted(out.iterdir())}
