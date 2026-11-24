"""Shared paths for the docs-helper experiment."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
DB_FILE = DATA_DIR / "pydantic_docs.db"
TABLE_NAME = "pydantic_docs"
PYDANTIC_REPO_URL = "https://github.com/pydantic/pydantic.git"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_CONTEXT_WINDOW = 128_000
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_TOP_K = 5
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
HEADERS_TO_SPLIT_ON = (
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
)
