"""Sparse-checkout pydantic's docs/ into experiments/docs-helper/data/docs."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from paths import DATA_DIR, DOCS_DIR, PYDANTIC_REPO_URL


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    try:
        subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {detail}") from exc


def fetch_pydantic_docs(*, force: bool = False) -> Path:
    """Clone only ``docs/`` from the pydantic repo into ``data/docs``.

    Uses a temporary sparse-checkout clone, then copies markdown sources into
    ``DOCS_DIR``. When ``force`` is False and ``DOCS_DIR`` already has ``.md``
    files, the existing tree is reused.

    Args:
        force: Re-download even when local docs already exist.

    Returns:
        Path to the local docs directory.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not force and DOCS_DIR.is_dir() and any(DOCS_DIR.rglob("*.md")):
        return DOCS_DIR

    clone_dir = DATA_DIR / ".pydantic-sparse"
    if clone_dir.exists():
        shutil.rmtree(clone_dir)

    _run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            PYDANTIC_REPO_URL,
            str(clone_dir),
        ]
    )
    _run(["git", "sparse-checkout", "set", "docs"], cwd=clone_dir)

    source = clone_dir / "docs"
    if not source.is_dir():
        raise RuntimeError(f"Sparse checkout succeeded but {source} is missing")

    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    shutil.copytree(source, DOCS_DIR)
    shutil.rmtree(clone_dir)
    return DOCS_DIR


if __name__ == "__main__":
    path = fetch_pydantic_docs(force=True)
    count = sum(1 for _ in path.rglob("*.md"))
    print(f"Fetched {count} markdown files into {path}")
