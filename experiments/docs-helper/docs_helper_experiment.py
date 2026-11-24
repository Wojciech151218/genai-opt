"""Evolve a LangChain docs agent over local Pydantic markdown (SQLiteVec RAG).

Uses ``LangchainAgentGenome`` with five fixed tasks. Fitness is embedding
proximity multiplied by the unused share of the model context window.
"""

from __future__ import annotations

import sys
import threading
import uuid
from pathlib import Path
from typing import Any

# Allow sibling imports when launched as a script.
_PACKAGE_DIR = Path(__file__).resolve().parent
if str(_PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_DIR))

_REPO_ROOT = _PACKAGE_DIR.parents[1]
_SRC = _REPO_ROOT / "src"
for path in (_REPO_ROOT, _SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fetch_docs import fetch_pydantic_docs
from ingest import build_embeddings, ensure_vectorstore
from langchain.chat_models import init_chat_model
from langchain_community.vectorstores import SQLiteVec
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import StructuredTool
from paths import DEFAULT_CONTEXT_WINDOW, DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL, DEFAULT_TOP_K
from pydantic import BaseModel, Field

from genai_opt.adapters.langchain_agent_genome import (
    LangchainAgentGenome,
    LangchainAgentPhenotype,
    crossover_agent_prompt_function,
    make_agent_builder,
    mutate_agent_prompt_function,
)
from genai_opt.adapters.langchain_agent_genome.functions import (
    evaluate_embedding_proximity_function,
    evaluate_many_function,
    evaluate_token_usage_function,
    invoke_agent_function,
    invoke_many_function,
)
from genai_opt.env import load_openai_api_key
from genai_opt.optimizer_engine import (
    ExperimentBuilder,
    Population,
    ReproductionPolicy,
    SqliteCheckpointer,
    WebSocketExperimentController,
    cycle_seeds_initial_population,
    cycle_seeds_initial_population_strategy,
    generational_reproduction,
    iteration_limited_convergence,
    random_mutation,
    tournament_selection,
)

DEFAULT_ITERATIONS = 5
DEFAULT_MUTATION_RATE = 0.35
DEFAULT_POPULATION_SIZE = 8
CHECKPOINT_DB = ".checkpoints/docs_helper_experiment.db"

EMBED_MODE = "if-empty"
FORCE_FETCH_DOCS = False
EMBEDDING_MODEL = DEFAULT_EMBEDDING_MODEL
TOP_K = DEFAULT_TOP_K


class DocsTask(BaseModel):
    """One evaluation task: a question plus the target answer text."""

    question: str
    target_answer: str


DOC_TASKS: tuple[DocsTask, ...] = (
    DocsTask(
        question="How do I define a Pydantic BaseModel with required typed fields?",
        target_answer=(
            "Subclass pydantic.BaseModel and declare annotated attributes. Required "
            "fields have no default. Example: class User(BaseModel): id: int; name: str. "
            "Pydantic validates types on construction and via model_validate."
        ),
    ),
    DocsTask(
        question="What is the difference between model_validate and model_validate_json?",
        target_answer=(
            "model_validate accepts Python objects (dicts, models) and validates them into "
            "a model instance. model_validate_json parses a JSON string or bytes first, then "
            "validates. Use model_validate for in-memory data and model_validate_json for "
            "raw JSON payloads."
        ),
    ),
    DocsTask(
        question="How do I write a field validator in Pydantic v2?",
        target_answer=(
            "Use the @field_validator decorator on a classmethod, naming the field(s) to "
            "validate. In mode='before' you transform raw input; in mode='after' (default) "
            "you validate the already-coerced value. Example: "
            "@field_validator('name') @classmethod def check_name(cls, v): ..."
        ),
    ),
    DocsTask(
        question="How do nested models and model_config work together?",
        target_answer=(
            "Nested models are fields typed as another BaseModel; Pydantic validates them "
            "recursively. model_config (a ConfigDict) controls behavior such as "
            "extra='forbid', validate_assignment, and ser_json settings for the model and "
            "applies during nested validation and serialization."
        ),
    ),
    DocsTask(
        question="How do I customize JSON serialization for a BaseModel?",
        target_answer=(
            "Use model_dump_json() / model_dump(mode='json') and customize with "
            "Field(serialization_alias=...), computed fields, or @field_serializer / "
            "@model_serializer. model_config can set ser_json_timedelta and similar JSON "
            "serialization options."
        ),
    ),
)

SEED_SYSTEM_PROMPTS: tuple[str, ...] = (
    (
        "You are a Pydantic docs assistant. Always call search_pydantic_docs before "
        "answering. Ground claims in retrieved snippets and cite source paths."
        "Output format: a clear, well-cited answer to the question. following Markdown format."
    ),
    (
        "You explain Pydantic APIs precisely. Use search_pydantic_docs, cite source "
        "paths, and prefer concrete code examples over vague advice."
        "Output format: a clear, well-cited answer to the question. following Markdown format."
    ),
    (
        "You are a senior Python engineer teaching Pydantic v2. Search the docs, "
        "ground every claim in snippets, and admit gaps when coverage is missing."
        "Output format: a clear, well-cited answer to the question. following Markdown format."
    ),
    (
        "You write concise, citation-backed answers about Pydantic. Search first, "
        "then quote or paraphrase only what the retrieved docs support."
        "Output format: a clear, well-cited answer to the question. following Markdown format."
    ),
    (
        "You help developers migrate to and use Pydantic. Keep answers short, "
        "accurate, and tied to retrieved documentation paths from the search tool."
        "Output format: a clear, well-cited answer to the question. following Markdown format."
    ),
    (
        "You are a documentation-grounded tutor. Call search_pydantic_docs, structure "
        "answers clearly, and list source paths in citations."
        "Output format: a clear, well-cited answer to the question. following Markdown format."
    ),
    (
        "You answer Pydantic questions strictly from tool-retrieved context. Never "
        "invent APIs; if unsure, say so and lower confidence."
        "Output format: a clear, well-cited answer to the question. following Markdown format."
    ),
    ("You specialize in Pydantic validation and models. Search the docs, then give actionable, well-cited guidance."
     "Output format: a clear, well-cited answer to the question. following Markdown format."),
)

MUTATE_PROMPT = """\
You evolve system prompts for a documentation RAG agent that must call \
search_pydantic_docs before answering.

when mutating prompt focus:
- on tweaking wording
- removing random sentnences or adding new ones
- changing the order of sentences
- change the output format instructions, including the format type or the format syntax 

never :
- drop the output format instructions entirely

Current system prompt:
{system_prompt}
"""

CROSSOVER_PROMPT = """\
You combine two system prompts for a documentation RAG agent.

Merge two prompts choosing sentneces from each prompt, keeping the best ideas and avoiding duplicates.

Prompt A:
{prompt_a}

Prompt B:
{prompt_b}
"""


class DocsAnswer(BaseModel):
    """Structured final answer from the docs-helper agent for one task."""

    answer: str = Field(description="Clear answer grounded in the retrieved docs")
    citations: list[str] = Field(
        default_factory=list,
        description="Markdown source paths from retrieved chunks, e.g. concepts/models.md",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Self-assessed confidence that the answer is supported by the docs",
    )


class DocsTaskSuiteResult(BaseModel):
    """Answers for every evaluation task, in ``DOC_TASKS`` order."""

    answers: list[DocsAnswer] = Field(description="One DocsAnswer per evaluation task")
    tokens_used: int = Field(default=0, description="Tokens spent answering every task")


def _format_docs(docs: list[Any]) -> str:
    parts: list[str] = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        headers = [f"{key}: {value}" for key, value in doc.metadata.items() if key.startswith("Header")]
        header_line = " | ".join(headers) if headers else ""
        title = f"[{index}] cite_as={source}"
        if header_line:
            title = f"{title} ({header_line})"
        parts.append(f"{title}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts) if parts else "No matching documentation chunks found."


# Every agent reuses one SQLiteVec connection. A per-tool lock does not cover
# that sharing, so queries from the whole population go through this one lock.
_VECTORSTORE_QUERY_LOCK = threading.Lock()


def make_search_tool(vectorstore: SQLiteVec, *, top_k: int = TOP_K) -> StructuredTool:
    def search_pydantic_docs(query: str) -> str:
        """Search the local Pydantic documentation for relevant passages."""
        embedding = vectorstore._embedding.embed_query(query)
        with _VECTORSTORE_QUERY_LOCK:
            docs = vectorstore.similarity_search_by_vector(embedding, k=top_k)
        return _format_docs(docs)

    return StructuredTool.from_function(
        func=search_pydantic_docs,
        name="search_pydantic_docs",
        description=(
            "Semantic search over local Pydantic markdown docs. "
            "Pass a focused natural-language query about Pydantic APIs or concepts."
        ),
    )


def _extract_answer_texts(suite: DocsTaskSuiteResult) -> list[str]:
    return [item.answer for item in suite.answers]


def _fitness_from_proximity_and_tokens(scores: dict[str, float]) -> float:
    return scores["proximity"] * ((DEFAULT_CONTEXT_WINDOW - scores["tokens"]) / DEFAULT_CONTEXT_WINDOW)


def create_docs_helper_genome(
    llm: BaseChatModel,
    system_prompt: str,
    vectorstore: SQLiteVec,
    embeddings: Embeddings,
    *,
    tasks: tuple[DocsTask, ...] = DOC_TASKS,
    top_k: int = TOP_K,
) -> LangchainAgentGenome[DocsTaskSuiteResult]:
    tools = [make_search_tool(vectorstore, top_k=top_k)]
    agent_builder = make_agent_builder(tools=tools, response_schema=DocsAnswer)
    phenotype = agent_builder(system_prompt, llm)
    questions = [task.question for task in tasks]
    target_texts = [task.target_answer for task in tasks]

    return LangchainAgentGenome(
        phenotype=phenotype,
        invocation_schema=DocsTaskSuiteResult,
        invoke_function=invoke_many_function(
            [invoke_agent_function(question, DocsAnswer, recursion_limit=10) for question in questions],
            DocsTaskSuiteResult,
        ),
        evaluate_function=evaluate_many_function(
            {
                "proximity": evaluate_embedding_proximity_function(
                    embeddings,
                    target_texts,
                    source_texts=_extract_answer_texts,
                ),
                "tokens": evaluate_token_usage_function(),
            },
            combiner=_fitness_from_proximity_and_tokens,
        ),
        mutate_function=mutate_agent_prompt_function(MUTATE_PROMPT, llm, agent_builder),
        crossover_function=crossover_agent_prompt_function(CROSSOVER_PROMPT, llm, agent_builder),
        agent_builder=agent_builder,
    )


def create_initial_population(
    llm: BaseChatModel,
    vectorstore: SQLiteVec,
    embeddings: Embeddings,
    population_size: int = DEFAULT_POPULATION_SIZE,
    *,
    top_k: int = TOP_K,
) -> Population[LangchainAgentPhenotype, DocsTaskSuiteResult]:
    return cycle_seeds_initial_population(
        SEED_SYSTEM_PROMPTS,
        lambda seed: create_docs_helper_genome(
            llm,
            seed,
            vectorstore,
            embeddings,
            top_k=top_k,
        ),
        population_size=population_size,
    )


def prepare_vectorstore(
    *,
    api_key: str | None = None,
    embed_mode: str = EMBED_MODE,
    force_fetch: bool = FORCE_FETCH_DOCS,
    embedding_model: str = EMBEDDING_MODEL,
) -> SQLiteVec:
    print("Ensuring local pydantic docs ...")
    docs_dir = fetch_pydantic_docs(force=force_fetch)
    print(f"Docs ready at {docs_dir}")
    return ensure_vectorstore(
        mode=embed_mode,
        embedding_model=embedding_model,
        api_key=api_key,
    )


def run_docs_helper_experiment(
    llm: BaseChatModel | None = None,
    *,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    iterations: int = DEFAULT_ITERATIONS,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    checkpoint_db: str = CHECKPOINT_DB,
    experiment_id: str | None = None,
    websocket_host: str = "localhost",
    websocket_port: int = 8765,
    launch_ui: bool = False,
    vectorstore: SQLiteVec | None = None,
    embeddings: Embeddings | None = None,
    top_k: int = TOP_K,
) -> Population[LangchainAgentPhenotype, DocsTaskSuiteResult]:
    resolved_api_key = load_openai_api_key(api_key=api_key)
    chat_model = llm or init_chat_model(
        model,
        temperature=0.2,
        api_key=resolved_api_key,
    )
    store = vectorstore or prepare_vectorstore(api_key=resolved_api_key)
    embedder = embeddings or build_embeddings(model=EMBEDDING_MODEL, api_key=resolved_api_key)
    resolved_experiment_id = experiment_id or str(uuid.uuid4())
    restore_genome = create_docs_helper_genome(
        chat_model,
        SEED_SYSTEM_PROMPTS[0],
        store,
        embedder,
        top_k=top_k,
    )

    builder = ExperimentBuilder(
        inital_population_strategy=cycle_seeds_initial_population_strategy(
            SEED_SYSTEM_PROMPTS,
            lambda seed: create_docs_helper_genome(
                chat_model,
                seed,
                store,
                embedder,
                top_k=top_k,
            ),
            population_size=population_size,
        ),
        convergence_criterion=iteration_limited_convergence(iterations),
        mutation_policy=random_mutation(mutation_rate),
        reproduction_policy=ReproductionPolicy(
            generational_reproduction(population_size),
            tournament_selection,
        ),
        checkpointer=SqliteCheckpointer(
            db_path=checkpoint_db,
            experiment_id=resolved_experiment_id,
            genome=restore_genome,
        ),
        experiment_controller=WebSocketExperimentController(host=websocket_host, port=websocket_port),
    )
    if launch_ui:
        builder.start_dashboard()

    return builder.build().from_checkpoint().run()

if __name__ == "__main__":
    run_docs_helper_experiment(
        iterations=DEFAULT_ITERATIONS,
        population_size=DEFAULT_POPULATION_SIZE,
        launch_ui=True,
    )
