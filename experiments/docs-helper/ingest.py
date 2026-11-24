"""Chunk pydantic markdown docs and embed them into SQLiteVec."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import sqlite_vec
from langchain_community.vectorstores import SQLiteVec
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from paths import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DB_FILE,
    DEFAULT_EMBEDDING_MODEL,
    DOCS_DIR,
    HEADERS_TO_SPLIT_ON,
    TABLE_NAME,
)


def build_embeddings(
    *,
    model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> OpenAIEmbeddings:
    """Create the OpenAI embedding client used for ingest and query.

    ``timeout`` is applied to the socket for each read and write. ``None`` leaves
    the socket blocking, so a silent peer waits out the kernel retransmission
    schedule instead of failing the request.
    """
    kwargs: dict[str, str | float] = {"model": model, "timeout": timeout}
    if api_key:
        kwargs["api_key"] = api_key
    return OpenAIEmbeddings(**kwargs)


def create_connection(db_file: str | Path) -> sqlite3.Connection:
    """Open a sqlite-vec connection safe for LangGraph tool threads."""
    connection = sqlite3.connect(str(db_file), check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    return connection


def _attach_threadsafe_connection(store: SQLiteVec, db_file: Path) -> SQLiteVec:
    """Replace the store connection so tool workers can query it."""
    store._connection.close()
    store._connection = create_connection(db_file)
    return store


def load_markdown_documents(docs_dir: Path = DOCS_DIR) -> list[Document]:
    """Load every ``.md`` file under ``docs_dir`` as a LangChain document."""
    documents: list[Document] = []
    for path in sorted(docs_dir.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            continue
        relative = path.relative_to(docs_dir).as_posix()
        documents.append(Document(page_content=text, metadata={"source": relative}))
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Split markdown by headers, then recursively into overlapping chunks."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=list(HEADERS_TO_SPLIT_ON),
        strip_headers=False,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks: list[Document] = []
    for doc in documents:
        header_docs = header_splitter.split_text(doc.page_content)
        for header_doc in header_docs:
            header_doc.metadata = {**doc.metadata, **header_doc.metadata}
        chunks.extend(recursive_splitter.split_documents(header_docs))
    return chunks


def table_has_rows(db_file: Path = DB_FILE, table: str = TABLE_NAME) -> bool:
    """Return True when the SQLiteVec table exists and contains at least one row."""
    if not db_file.is_file():
        return False
    connection = sqlite3.connect(str(db_file))
    try:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table,),
        ).fetchone()
        if row is None:
            return False
        count = connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
        return bool(count and count[0] > 0)
    finally:
        connection.close()


def embed_documents(
    *,
    docs_dir: Path = DOCS_DIR,
    db_file: Path = DB_FILE,
    table: str = TABLE_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
) -> SQLiteVec:
    """Fetch-ready docs -> chunk -> ``SQLiteVec.from_documents``."""
    db_file.parent.mkdir(parents=True, exist_ok=True)
    for leftover in (db_file, Path(f"{db_file}-wal"), Path(f"{db_file}-shm")):
        leftover.unlink(missing_ok=True)

    raw_docs = load_markdown_documents(docs_dir)
    if not raw_docs:
        raise RuntimeError(f"No markdown files found under {docs_dir}")

    docs = split_documents(raw_docs)
    embeddings = build_embeddings(model=embedding_model, api_key=api_key)
    store = SQLiteVec.from_documents(
        documents=docs,
        embedding=embeddings,
        table=table,
        db_file=str(db_file),
    )
    return _attach_threadsafe_connection(store, db_file)


def open_vectorstore(
    *,
    db_file: Path = DB_FILE,
    table: str = TABLE_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
) -> SQLiteVec:
    """Open an existing SQLiteVec database without re-embedding."""
    if not db_file.is_file():
        raise FileNotFoundError(f"Vector DB not found at {db_file}; run with --embed always or if-empty first")
    embeddings = build_embeddings(model=embedding_model, api_key=api_key)
    store = SQLiteVec(
        table=table,
        connection=create_connection(db_file),
        embedding=embeddings,
        db_file=str(db_file),
    )
    return store


def ensure_vectorstore(
    *,
    mode: str,
    docs_dir: Path = DOCS_DIR,
    db_file: Path = DB_FILE,
    table: str = TABLE_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
) -> SQLiteVec:
    """Resolve embed mode to a ready vector store.

    Modes:
        always: rebuild the DB from local docs
        never: open existing DB only
        if-empty: embed only when the DB/table is missing or empty
    """
    if mode == "always":
        print(f"Embedding docs from {docs_dir} into {db_file} ...")
        store = embed_documents(
            docs_dir=docs_dir,
            db_file=db_file,
            table=table,
            embedding_model=embedding_model,
            api_key=api_key,
        )
        print("Embedding complete.")
        return store

    if mode == "never":
        print(f"Opening existing vector DB at {db_file}")
        return open_vectorstore(
            db_file=db_file,
            table=table,
            embedding_model=embedding_model,
            api_key=api_key,
        )

    if mode == "if-empty":
        if table_has_rows(db_file, table):
            print(f"Vector DB already populated at {db_file}; skipping embed")
            return open_vectorstore(
                db_file=db_file,
                table=table,
                embedding_model=embedding_model,
                api_key=api_key,
            )
        print(f"Vector DB empty or missing; embedding docs from {docs_dir} ...")
        store = embed_documents(
            docs_dir=docs_dir,
            db_file=db_file,
            table=table,
            embedding_model=embedding_model,
            api_key=api_key,
        )
        print("Embedding complete.")
        return store

    raise ValueError(f"Unknown embed mode: {mode!r}")
